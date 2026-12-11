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
constexpr uint32_t kScoreAlignmentTiles = 1;
constexpr uint32_t kVectorsPerCube = 2;
constexpr uint32_t kReadyWords = 16;  // One cache line per scoring AIV.

struct RoundSchedule {
    uint32_t batch;
    uint32_t batchPerRound;
    uint32_t scoreCores;
    uint32_t postAivs;
    uint32_t fetchAivs;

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

    LIFETCH_V2_DEVICE uint32_t FirstFetchVector() const {
        return FirstPostVector() + postAivs;
    }

    LIFETCH_V2_DEVICE uint32_t ScoreCores(uint32_t round) const {
        const uint32_t fetchCores = (fetchAivs + kVectorsPerCube - 1) / kVectorsPerCube;
        return round == 0 ? FirstFetchVector() / kVectorsPerCube + fetchCores : scoreCores;
    }

    LIFETCH_V2_DEVICE uint32_t ReadyWord(uint32_t row, uint32_t scoreVector) const {
        return (row * (ScoreCores(0) * kVectorsPerCube) + scoreVector) * kReadyWords;
    }

};

LIFETCH_V2_DEVICE inline bool MakeRoundSchedule(uint32_t batch, uint32_t requestedBatchPerRound,
    uint32_t cubeCores, uint32_t postAivs, RoundSchedule& schedule, uint32_t fetchAivs = 0) {
    if (!batch || batch > kMaxBatch || !requestedBatchPerRound || postAivs < 4 || postAivs % 4 || postAivs >= 2 * cubeCores) {
        return false;
    }
    const uint32_t rows = requestedBatchPerRound < batch ? requestedBatchPerRound : batch;
    if (fetchAivs >= cubeCores * kVectorsPerCube) {
        return false;
    }
    const uint32_t fetchCores = (fetchAivs + kVectorsPerCube - 1) / kVectorsPerCube;
    const uint32_t reserved = postAivs / kVectorsPerCube + fetchCores;
    if (cubeCores <= reserved) {
        return false;
    }
    schedule = {batch, rows, cubeCores - reserved, postAivs, fetchAivs};
    return true;
}

// Give every LI core the balanced wave count before assigning the remainder
// to the later-starting Post cores. Insert Post waves after LI waves 2, 3, ...
LIFETCH_V2_DEVICE inline uint32_t SfaAssignedQuery(uint32_t queries, uint32_t liCores,
    uint32_t cores, uint32_t core, uint32_t wave) {
    const uint32_t liWaves = (queries + cores - 1) / cores;
    const uint32_t liCapacity = liCores * liWaves;
    const uint32_t postQueries = queries > liCapacity ? queries - liCapacity : 0;
    const uint32_t postCores = cores - liCores;
    if (core < liCores) {
        if (wave >= liWaves) return queries;
        const uint32_t precedingPost = wave > 1 ? (wave - 1) * postCores : 0;
        return wave * liCores + core + (precedingPost < postQueries ? precedingPost : postQueries);
    }
    const uint32_t offset = wave * postCores + core - liCores;
    if (offset >= postQueries) return queries;
    const uint32_t precedingLiWaves = wave + 2 < liWaves ? wave + 2 : liWaves;
    return precedingLiWaves * liCores + offset;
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

// Rotate the snapped cuts across physical cores. Vary the step so that
// cores at row boundaries do not repeatedly pay for two ScoreRange calls.
LIFETCH_V2_DEVICE inline uint32_t ScoreCoreShift(uint32_t round, uint32_t cores) {
    return round ? (round * (round - 1) / 2) % cores : 0;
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
