#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_DEVICE __aicore__
#else
#define LIFETCH_V2_DEVICE
#endif

namespace lifetchv2 {

constexpr uint32_t kMaxBatch = 32;
constexpr uint32_t kScoreTileTokens = 128;
constexpr uint32_t kLifetchTopK = 2048;
constexpr uint32_t kScoreAlignmentTiles = 16;
constexpr uint32_t kVectorsPerCube = 2;
constexpr uint32_t kReadyWords = 16;  // One cache line per scoring AIV.

constexpr uint32_t kBs32W8Batch = 32;
constexpr uint32_t kBs32W8RowsPerWave = 4;
constexpr uint32_t kBs32W8History = 131072;
constexpr uint32_t kBs32W8Cubes = 32;
constexpr uint32_t kBs32W8PostAivs = 28;
constexpr uint32_t kBs32W8PostWidth = 4;

// Fixed plan validated for the dense BS32 standalone launch.
constexpr uint8_t kBs32W8ScoreWidths[]{32, 28, 28, 24, 24, 24, 24, 18};
constexpr uint8_t kBs32W8Owners[]{
    0, 1, 1, 0, 2, 3, 1, 0, 3, 2, 1, 0, 3, 2, 1, 0,
    2, 3, 1, 0, 4, 5, 6, 2, 3, 1, 0, 4, 2, 3, 5, 6,
};

constexpr uint64_t PackBs32W8(const uint8_t* values, uint32_t count, uint32_t width) {
    uint64_t packed = 0;
    for (uint32_t i = 0; i < count; ++i) {
        packed |= uint64_t(values[i]) << (i * width);
    }
    return packed;
}

constexpr uint64_t PackBs32W8Ends(bool last) {
    uint64_t packed = 0;
    for (uint32_t group = 0; group < kBs32W8PostAivs / kBs32W8PostWidth; ++group) {
        for (uint32_t i = 0; i < kBs32W8Batch; ++i) {
            const uint32_t row = last ? kBs32W8Batch - 1 - i : i;
            if (kBs32W8Owners[row] == group) {
                packed |= uint64_t(row) << (5 * group);
                break;
            }
        }
    }
    return packed;
}

// Materialize the tables in scalar constants for the device compiler.
constexpr uint64_t kBs32W8OwnersFirst = PackBs32W8(kBs32W8Owners, 16, 3);
constexpr uint64_t kBs32W8OwnersSecond = PackBs32W8(kBs32W8Owners + 16, 16, 3);
constexpr uint64_t kBs32W8FirstRows = PackBs32W8Ends(false);
constexpr uint64_t kBs32W8LastRows = PackBs32W8Ends(true);
constexpr uint64_t kBs32W8PackedScoreWidths = PackBs32W8(kBs32W8ScoreWidths, 8, 8);

LIFETCH_V2_DEVICE inline bool IsBs32W8Geometry(uint32_t batch, uint32_t batchPerRound,
    uint32_t history, uint32_t cubes, uint32_t postAivs) {
    return batch == kBs32W8Batch && batchPerRound == kBs32W8RowsPerWave &&
        history == kBs32W8History && cubes == kBs32W8Cubes && postAivs == kBs32W8PostAivs;
}

LIFETCH_V2_DEVICE inline uint32_t Bs32W8PostOwner(uint32_t row) {
    const uint64_t owners = row < 16 ? kBs32W8OwnersFirst : kBs32W8OwnersSecond;
    return static_cast<uint32_t>((owners >> (3 * (row % 16))) & 7U);
}

template<bool Last>
LIFETCH_V2_DEVICE inline uint32_t Bs32W8PostEnd(uint32_t group) {
    constexpr uint64_t packed = Last ? kBs32W8LastRows : kBs32W8FirstRows;
    return static_cast<uint32_t>((packed >> (5 * group)) & 31U);
}

LIFETCH_V2_DEVICE inline uint32_t Bs32W8PostLane(uint32_t vector) {
    // The highest four physical vectors leave Score first and own group zero.
    constexpr uint32_t vectors = kBs32W8Cubes * kVectorsPerCube;
    return ((vectors - 1 - vector) / kBs32W8PostWidth) * kBs32W8PostWidth +
        vector % kBs32W8PostWidth;
}

struct RoundSchedule {
    uint32_t batch;
    uint32_t batchPerRound;
    uint32_t scoreCores;
    uint32_t postAivs;

    LIFETCH_V2_DEVICE uint32_t RoundCount() const {
        return 1 + (batch - 1) / batchPerRound;
    }

    LIFETCH_V2_DEVICE uint32_t FirstRow(uint32_t round) const {
        return round * batchPerRound;
    }

    LIFETCH_V2_DEVICE uint32_t RowCount(uint32_t round) const {
        const uint32_t remaining = batch - FirstRow(round);
        return remaining < batchPerRound ? remaining : batchPerRound;
    }

    LIFETCH_V2_DEVICE uint32_t FirstPostVector() const {
        return scoreCores * kVectorsPerCube;
    }

    template<bool Bs32W8 = false>
    LIFETCH_V2_DEVICE uint32_t ScoreCores(uint32_t round) const {
        if constexpr (Bs32W8) {
            return static_cast<uint32_t>((kBs32W8PackedScoreWidths >> (8 * round)) & 255U);
        }
        return round == 0 ? scoreCores + postAivs / kVectorsPerCube : scoreCores;
    }

    LIFETCH_V2_DEVICE uint32_t ReadyWord(uint32_t row, uint32_t scoreVector) const {
        return (row * (ScoreCores(0) * kVectorsPerCube) + scoreVector) * kReadyWords;
    }

};

LIFETCH_V2_DEVICE inline bool MakeRoundSchedule(uint32_t batch, uint32_t requestedBatchPerRound,
    uint32_t cubeCores, uint32_t postAivs, RoundSchedule& schedule) {
    if (!batch || batch > kMaxBatch || !requestedBatchPerRound || postAivs < 4 || postAivs % 4 || postAivs >= 2 * cubeCores) {
        return false;
    }
    const uint32_t rows = requestedBatchPerRound < batch ? requestedBatchPerRound : batch;
    const uint32_t reserved = postAivs / kVectorsPerCube;
    if (cubeCores <= reserved) {
        return false;
    }
    schedule = {batch, rows, cubeCores - reserved, postAivs};
    return true;
}

struct ScoreRow {
    uint32_t row;
    uint32_t tiles;
    uint64_t start;
};

// Stable shortest-first ordering from the balanced LIFetch score launch.
// Keep the input lengths in row order so score and postprocessing use the same row IDs.
LIFETCH_V2_DEVICE inline uint64_t OrderScoreRows(const RoundSchedule& schedule,
    uint32_t round, const uint32_t* lengths, ScoreRow* ordered) {
    const uint32_t count = schedule.RowCount(round);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t length = lengths[i];
        // Every visible token is selected for short rows. Both the score
        // producer and Post use this plan, so Post won't wait for a score.
        const uint32_t tiles = length <= kLifetchTopK ? 0 :
            length / kScoreTileTokens + (length % kScoreTileTokens != 0);
        uint32_t rank = i;
        while (rank && ordered[rank - 1].tiles > tiles) {
            ordered[rank] = ordered[rank - 1];
            --rank;
        }
        ordered[rank] = {schedule.FirstRow(round) + i, tiles, 0};
    }
    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        ordered[i].start = total;
        total += ordered[i].tiles;
    }
    return total;
}

// Adapted from ScoreBoundary in 5b2c10a6. Align cuts within each row;
// adjacent cores share the same cut and the final tile is clipped by scoring.
// Rotate the rounding of shared cuts so repeated shapes distribute the
// alignment remainder without sorting or accumulating per-core load.
LIFETCH_V2_DEVICE inline uint32_t ScoreAlignmentBias(uint32_t round) {
    const uint32_t phase = round % 3;
    return phase == 0 ? kScoreAlignmentTiles / 2 : phase == 1 ? 0 : kScoreAlignmentTiles - 1;
}

LIFETCH_V2_DEVICE inline uint32_t ScoreBoundary(uint64_t total, uint32_t cores, uint32_t cut,
    const ScoreRow& row, uint32_t bias) {
    const uint64_t target = total * cut / cores;
    if (target <= row.start) {
        return 0;
    }
    if (target >= row.start + row.tiles) {
        return row.tiles;
    }
    const uint64_t snapped =
        (target - row.start + bias) / kScoreAlignmentTiles * kScoreAlignmentTiles;
    return snapped < row.tiles ? static_cast<uint32_t>(snapped) : row.tiles;
}

}  // namespace lifetchv2

#undef LIFETCH_V2_DEVICE
