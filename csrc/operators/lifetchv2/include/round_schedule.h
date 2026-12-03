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
constexpr uint32_t kScoreAlignmentTiles = 16;
constexpr uint32_t kVectorsPerCube = 2;
constexpr uint32_t kReadyWords = 16;  // One cache line per scoring AIV.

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

    LIFETCH_V2_DEVICE uint32_t ScoreCores(uint32_t round) const {
        return round == 0 ? scoreCores + postAivs / kVectorsPerCube : scoreCores;
    }

    LIFETCH_V2_DEVICE uint32_t ReadyWord(uint32_t row, uint32_t scoreVector) const {
        return (row * (ScoreCores(0) * kVectorsPerCube) + scoreVector) * kReadyWords;
    }

    LIFETCH_V2_DEVICE uint32_t ReadyStorageWords() const {
        return ReadyWord(batch, 0);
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
LIFETCH_V2_DEVICE inline uint32_t ScoreBoundary(uint64_t total, uint32_t cores, uint32_t cut,
    const ScoreRow& row) {
    const uint64_t target = total * cut / cores;
    if (target <= row.start) {
        return 0;
    }
    if (target >= row.start + row.tiles) {
        return row.tiles;
    }
    const uint64_t snapped =
        (target - row.start + kScoreAlignmentTiles / 2) / kScoreAlignmentTiles * kScoreAlignmentTiles;
    return snapped < row.tiles ? static_cast<uint32_t>(snapped) : row.tiles;
}

// Keep each aligned shard intact. Pair this round's longest remaining shard
// with the least-loaded eligible physical core, breaking ties by index.
LIFETCH_V2_DEVICE inline void AssignScoreShards(uint64_t total, uint32_t count,
    const ScoreRow* rows, uint32_t cores, uint32_t round, uint32_t* assignedTiles,
    uint32_t* coreToShard) {
    uint32_t tiles[kMaxBatch]{};
    uint32_t row = 0;
    uint32_t previous = 0;
    for (uint32_t shard = 0; shard < cores; ++shard) {
        const uint64_t target = total * (shard + 1) / cores;
        while (row + 1 < count && target >= rows[row].start + rows[row].tiles) ++row;
        const uint32_t end = rows[row].start + ScoreBoundary(total, cores, shard + 1, rows[row]);
        tiles[shard] = end - previous;
        previous = end;
        coreToShard[shard] = shard;
    }
    if (round) {
        uint32_t byLoad[kMaxBatch], bySize[kMaxBatch];
        for (uint32_t i = 0; i < cores; ++i) {
            uint32_t rank = i;
            while (rank && assignedTiles[byLoad[rank - 1]] > assignedTiles[i]) {
                byLoad[rank] = byLoad[rank - 1];
                --rank;
            }
            byLoad[rank] = i;
            rank = i;
            while (rank && tiles[bySize[rank - 1]] < tiles[i]) {
                bySize[rank] = bySize[rank - 1];
                --rank;
            }
            bySize[rank] = i;
        }
        for (uint32_t i = 0; i < cores; ++i) coreToShard[byLoad[i]] = bySize[i];
    }
    for (uint32_t core = 0; core < cores; ++core) assignedTiles[core] += tiles[coreToShard[core]];
}

}  // namespace lifetchv2

#undef LIFETCH_V2_DEVICE
