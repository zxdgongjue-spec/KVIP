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
// The persistent host entry marks the existing MIX end-round argument. Legal
// round numbers fit in [1, kMaxBatch]. Older callers pass an ordinary end round.
constexpr uint32_t kPerRoundGather = uint32_t{1} << 31;
constexpr uint32_t kMixCcu = uint32_t{1} << 30;
// The hybrid launch reuses the existing MIX kernel signature, but keeps
// fetchBindings as a real AIV binding. Zero preserves all existing launches.
constexpr uint32_t kHybridShift = 27;
constexpr uint32_t kHybridMask = 7U << kHybridShift;
constexpr uint32_t kHybridReset = uint32_t{1} << 31;

LIFETCH_V2_DEVICE inline bool HybridGeometry(uint32_t batch, uint32_t rows,
    uint32_t cubes, uint32_t post, uint32_t fetch, uint32_t tickets) {
    return (batch == 16 || batch == 24 || batch == 32) && rows == 2 &&
        cubes == 32 && post == 16 && fetch == 4 && tickets >= 1 && tickets <= 5;
}

struct HybridBindings {
    uint64_t mixArgs;  // CcuResolveArgs[batch/4]
    uint64_t ready;    // uint64_t[batch/4][32]
    // Optional uint64_t[batch/4][8][48] for policies 4/5. Bit zero of
    // the aligned address enables a second plane for the next direct ticket.
    uint64_t witness;
};

// In the paired full-batch entry each of the four rows has its own live
// group of four Post vectors. The two halves can therefore rendezvous
// without a vector having to finish its first row to start its second.
LIFETCH_V2_DEVICE inline bool PairedPostGeometry(uint32_t batch, uint32_t batchPerRound,
    uint32_t cubeCores, uint32_t postAivs, uint32_t fetchAivs) {
    return (batch == 16 || batch == 24 || batch == 32) && batchPerRound == 2 &&
        cubeCores == 32 && postAivs == 16 && !fetchAivs;
}

struct PostLeaseSchedule {
    bool paired;

    LIFETCH_V2_DEVICE uint32_t Index(uint32_t round) const {
        return paired ? round / 2 : round;
    }

    LIFETCH_V2_DEVICE uint32_t Rows(uint32_t rowsInRound) const {
        return paired ? 4 : rowsInRound;
    }
};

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

    LIFETCH_V2_DEVICE uint32_t PastLastRow(uint32_t endRound) const {
        return endRound == RoundCount() ? batch : FirstRow(endRound);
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

    LIFETCH_V2_DEVICE PostLeaseSchedule PostLeases(bool directPost) const {
        // A legacy four-row launch on BS2 also has two rows after clipping.
        return {directPost && PairedPostGeometry(batch, batchPerRound, ScoreCores(0), postAivs, fetchAivs)};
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

struct ScoreRow {
    uint32_t row;
    uint32_t tiles;
    uint64_t start;
};

// HybridGeometry guarantees two rows and at most 32 cubes. With 128
// tokens per tile, even two UINT32_MAX lengths give total * cut <= 2^31.
// Compute each global cut once and intersect with both sorted rows.
struct ScorePair {
    uint32_t lo, hi;
    LIFETCH_V2_DEVICE void Plan(uint32_t first, uint32_t a, uint32_t b,
        uint32_t cores, uint32_t cut, ScoreRow* rows) {
        static_assert(kScoreAlignmentTiles == 1 && kScoreTileTokens == 128);
        const uint32_t x = a <= kLifetchTopK ? 0 : 1 + (a - 1) / kScoreTileTokens;
        const uint32_t y = b <= kLifetchTopK ? 0 : 1 + (b - 1) / kScoreTileTokens;
        const bool swap = x > y;
        rows[0] = {first + swap, swap ? y : x, 0};
        rows[1] = {first + !swap, swap ? x : y, rows[0].tiles};
        lo = (x + y) * cut / cores;
        hi = (x + y) * (cut + 1) / cores;
    }

    LIFETCH_V2_DEVICE static uint32_t Boundary(uint32_t target, const ScoreRow& row) {
        const uint32_t start = static_cast<uint32_t>(row.start);
        return target <= start ? 0 : (target - start < row.tiles ? target - start : row.tiles);
    }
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

// One Post group consumes only its own row in a four-row lease. Its
// prefix is scoped to the score round, even if the lease spans two of
// them. Earlier rows win ties in OrderScoreRows.
template<uint32_t rows>
LIFETCH_V2_DEVICE inline uint64_t PostRowPrefix(uint32_t first, uint32_t local,
    const uint32_t* lengths, ScoreRow& target) {
    static_assert(rows == 2 || rows == 4);
    const auto tiles = [](uint32_t length) -> uint32_t {
        return length <= kLifetchTopK ? 0U :
            length / kScoreTileTokens + (length % kScoreTileTokens != 0);
    };
    target = {first + local, tiles(lengths[local]), 0};
    uint64_t total = 0;
    for (uint32_t i = 0; i < rows; ++i) {
        const uint32_t n = tiles(lengths[i]);
        total += n;
        if (n < target.tiles || (n == target.tiles && i < local)) target.start += n;
    }
    return total;
}

LIFETCH_V2_DEVICE inline uint64_t PostRowPrefix4(uint32_t first, uint32_t local,
    const uint32_t* lengths, ScoreRow& target) {
    return PostRowPrefix<4>(first, local, lengths, target);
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

// Two adjacent ready bits per physical cube. LaunchModel caps the schedule
// at 32 cubes and ScoreCoreShift returns a shift in [0, cores).
LIFETCH_V2_DEVICE inline uint64_t ScoreActiveMask(uint64_t total, uint32_t cores,
    const ScoreRow& row, uint32_t bias, uint32_t shift) {
    if (!row.tiles) return 0;
    if (kScoreAlignmentTiles == 1 && !bias && total >= cores && total <= UINT32_MAX / 32U) {
        // With no empty cuts, all cores touching this row are contiguous.
        // Invert floor(total * cut / cores) at the first and last tile.
        const uint32_t tiles = static_cast<uint32_t>(total);
        const uint32_t start = static_cast<uint32_t>(row.start);
        const uint32_t lo = ((start + 1) * cores - 1) / tiles;
        const uint32_t hi = ((start + row.tiles) * cores - 1) / tiles;
        const uint32_t first = (lo < shift ? lo + cores : lo) - shift;
        const uint32_t last = (hi < shift ? hi + cores : hi) - shift;
        // Inclusive endpoints keep every shift below 64, even for a full mask.
        const uint64_t fromFirst = UINT64_MAX << (2 * first);
        const uint64_t throughLast = UINT64_MAX >> (2 * (31 - last));
        if (first <= last) return fromFirst & throughLast;
        return (fromFirst | throughLast) & (UINT64_MAX >> (2 * (32 - cores)));
    }
    // A snapped boundary or a zero-width shard can leave holes in the mask.
    uint64_t active = 0;
    uint32_t previous = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        const uint32_t next = ScoreBoundary(total, cores, core + 1, row, bias);
        if (previous != next) {
            const uint32_t physical = (core + cores - shift) % cores;
            active |= uint64_t{3} << (2 * physical);
        }
        previous = next;
    }
    return active;
}

}  // namespace lifetchv2

#undef LIFETCH_V2_DEVICE
