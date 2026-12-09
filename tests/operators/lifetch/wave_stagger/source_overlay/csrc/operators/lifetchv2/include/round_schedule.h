#pragma once

#include <stdint.h>
#include "wave_plan.h"

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_DEVICE __aicore__
#else
#define LIFETCH_V2_DEVICE
#endif

namespace lifetchv2 {

constexpr uint32_t kMaxBatch = 32;
constexpr uint32_t kScoreTileTokens = 128;
constexpr uint32_t kScoreAlignmentTiles = 16;
constexpr uint32_t kVectorsPerCube = 2;
constexpr uint32_t kReadyWords = 16;  // One cache line per scoring AIV.

struct RoundSchedule {
    uint32_t batch;
    uint32_t batchPerRound;
    uint32_t scoreCores;
    uint32_t postAivs;
    WavePlan plan;
    uint64_t postOwners[2];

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
        const uint32_t cubes = plan.Enabled() ? ScoreCores(RoundCount() - 1) : scoreCores;
        return cubes * kVectorsPerCube;
    }

    LIFETCH_V2_DEVICE uint32_t ScoreCores(uint32_t round) const {
        if (plan.Enabled()) return plan.ScoreCores(round);
        return round == 0 ? scoreCores + postAivs / kVectorsPerCube : scoreCores;
    }

    LIFETCH_V2_DEVICE uint32_t PostLane(uint32_t aiv) const {
        return plan.Enabled() ? plan.PostLane(aiv) : aiv - FirstPostVector();
    }

    LIFETCH_V2_DEVICE uint32_t PostGroups(uint32_t round) const {
        return plan.Enabled() ? plan.PostGroups(round) : postAivs / WavePlan::kPostWidth;
    }

    LIFETCH_V2_DEVICE uint32_t ExplicitPostOwner(uint32_t row) const {
        return static_cast<uint32_t>((postOwners[row / 16] >> (3 * (row % 16))) & 7U);
    }

    LIFETCH_V2_DEVICE uint32_t LastPostRow(uint32_t group, bool explicitOwners = false) const {
        if (explicitOwners) {
            for (uint32_t next = batch; next; --next) {
                const uint32_t row = next - 1;
                if (ExplicitPostOwner(row) == group) return row;
            }
            return batch;
        }
        if (!plan.Enabled()) {
            const uint32_t groups = PostGroups(0);
            if (group >= groups || group >= batchPerRound) return batch;
            uint32_t round = RoundCount() - 1;
            if (group >= RowCount(round)) --round;
            return FirstRow(round) + group + (RowCount(round) - 1 - group) / groups * groups;
        }
        for (uint32_t next = RoundCount(); next; --next) {
            const uint32_t round = next - 1;
            const uint32_t groups = PostGroups(round), rows = RowCount(round);
            if (group < groups && group < rows) {
                return FirstRow(round) + group + (rows - 1 - group) / groups * groups;
            }
        }
        return batch;
    }

    LIFETCH_V2_DEVICE uint32_t ReadyWord(uint32_t row, uint32_t scoreVector) const {
        return (row * (ScoreCores(0) * kVectorsPerCube) + scoreVector) * kReadyWords;
    }

};

LIFETCH_V2_DEVICE inline bool MakeRoundSchedule(uint32_t batch, uint32_t requestedBatchPerRound,
    uint32_t cubeCores, uint32_t postAivs, RoundSchedule& schedule, uint64_t packedPlan = 0) {
    if (!batch || batch > kMaxBatch || !requestedBatchPerRound || postAivs < 4 || postAivs % 4 || postAivs >= 2 * cubeCores) {
        return false;
    }
    const uint32_t rows = requestedBatchPerRound < batch ? requestedBatchPerRound : batch;
    const uint32_t reserved = postAivs / kVectorsPerCube;
    if (cubeCores <= reserved) {
        return false;
    }
    if (packedPlan && !IsValidWavePlan(packedPlan, batch, requestedBatchPerRound, cubeCores, postAivs)) {
        return false;
    }
    schedule = {batch, rows, cubeCores - reserved, postAivs, {packedPlan}, {0, 0}};
    return true;
}

LIFETCH_V2_DEVICE inline bool MakeJointRoundSchedule(uint32_t batch, uint32_t requestedBatchPerRound,
    uint32_t cubeCores, uint32_t postAivs, RoundSchedule& schedule,
    uint64_t packedPlan, uint64_t owners0, uint64_t owners1) {
    if (batch != kMaxBatch || requestedBatchPerRound != 4 || cubeCores != WavePlan::kCubes ||
        !HasValidWaveWidths(packedPlan, 16) || (owners0 >> 48) || (owners1 >> 48)) {
        return false;
    }
    const WavePlan plan{packedPlan};
    // An earlier row can wait for a group activated later in the score plan.
    const uint32_t finalGroups = plan.PostGroups(WavePlan::kWaves - 1);
    if (postAivs != finalGroups * WavePlan::kPostWidth) return false;
    schedule = {batch, requestedBatchPerRound, plan.ScoreCores(WavePlan::kWaves - 1),
        postAivs, plan, {owners0, owners1}};
    for (uint32_t row = 0; row < batch; ++row) {
        if (schedule.ExplicitPostOwner(row) >= finalGroups) return false;
    }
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
        const uint32_t tiles = length / kScoreTileTokens + (length % kScoreTileTokens != 0);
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
