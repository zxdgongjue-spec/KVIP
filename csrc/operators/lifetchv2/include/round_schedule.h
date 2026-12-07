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
constexpr uint32_t kScoreMaxQueries = 4;

struct RoundSchedule {
    uint32_t batch;
    uint32_t batchPerRound;
    uint32_t scoreCores;
    uint32_t postAivs;  // Effective Post AIV lanes after round-width capping.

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

};

LIFETCH_V2_DEVICE inline bool MakeRoundSchedule(uint32_t batch, uint32_t requestedBatchPerRound,
    uint32_t cubeCores, uint32_t postAivs, RoundSchedule& schedule) {
    if (!batch || batch > kMaxBatch || !requestedBatchPerRound ||
        cubeCores > kMaxBatch || postAivs < 4 || postAivs % 4) {
        return false;
    }
    const uint32_t rows = requestedBatchPerRound < batch ? requestedBatchPerRound : batch;

    // A Post group owns one request and its four Q lanes. Groups beyond the
    // maximum rows in a round can never receive work, but would still reserve
    // their paired AICs in every later Score round. Treat the caller value as
    // an upper bound and reserve only groups that can be used.
    const uint32_t maxUsefulPostAivs = rows * kScoreMaxQueries;
    const uint32_t effectivePostAivs =
        postAivs < maxUsefulPostAivs ? postAivs : maxUsefulPostAivs;
    const uint32_t reserved = effectivePostAivs / kVectorsPerCube;
    if (effectivePostAivs >= 2 * cubeCores || cubeCores <= reserved) {
        return false;
    }
    schedule = {batch, rows, cubeCores - reserved, effectivePostAivs};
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



// Q-weighted Score scheduling. ActiveQ is the actual S1 length per request.
struct WeightedScoreRow {
    uint32_t row;
    uint32_t tiles;
    uint32_t activeQ;
    uint64_t startWork;
    uint64_t work;
};

// Arch35 ScoreRange is executed by one AIC and its paired AIV-0/AIV-1.
// These are resource-demand features, not independent core counts or time
// coefficients. AIC M is aligned to 64 rows; the two AIVs split active S1
// rows with ceil/floor semantics. Score output is uint16 per S2 token.
struct ScoreResourceWork {
    uint64_t aicM64Units;
    uint64_t aiv0Rows;
    uint64_t aiv1Rows;
    uint64_t scoreOutputBytes;
};

constexpr uint32_t kScoreOutputElementBytes = sizeof(uint16_t);

LIFETCH_V2_DEVICE inline ScoreResourceWork ScoreResourceWorkForTiles(
    uint32_t tiles, uint32_t activeQ)
{
    const uint32_t q = activeQ < kScoreMaxQueries ? activeQ : kScoreMaxQueries;
    const uint32_t aiv0Rows = (q + 1) / 2;
    const uint32_t aiv1Rows = q / 2;
    return {
        uint64_t(tiles) * aiv0Rows,
        uint64_t(tiles) * aiv0Rows,
        uint64_t(tiles) * aiv1Rows,
        uint64_t(tiles) * q * kScoreTileTokens * kScoreOutputElementBytes
    };
}

// Stable shortest-first ordering by actual Q-weighted tile work.
LIFETCH_V2_DEVICE inline uint64_t OrderWeightedScoreRows(
    const RoundSchedule& schedule, uint32_t round,
    const uint32_t* lengths, const uint32_t* activeQ,
    uint32_t history, WeightedScoreRow* ordered)
{
    const uint32_t count = schedule.RowCount(round);

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t length =
            lengths[i] < history ? lengths[i] : history;
        const uint32_t tiles =
            length / kScoreTileTokens + (length % kScoreTileTokens != 0);
        const uint32_t q =
            activeQ[i] < kScoreMaxQueries ? activeQ[i] : kScoreMaxQueries;
        const uint64_t work = uint64_t(tiles) * q;

        uint32_t rank = i;
        while (rank && ordered[rank - 1].work > work) {
            ordered[rank] = ordered[rank - 1];
            --rank;
        }

        ordered[rank] = {
            schedule.FirstRow(round) + i, tiles, q, 0, work
        };
    }

    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        ordered[i].startWork = total;
        total += ordered[i].work;
    }
    return total;
}

// Map a precomputed global Q-weighted work target to a legal S2 tile boundary.
LIFETCH_V2_DEVICE inline uint32_t WeightedScoreBoundaryAtTarget(
    uint64_t target, const WeightedScoreRow& row, uint32_t bias)
{
    if (!row.activeQ || !row.tiles) {
        return 0;
    }
    if (target <= row.startWork) {
        return 0;
    }
    if (target >= row.startWork + row.work) {
        return row.tiles;
    }

    const uint64_t delta = target - row.startWork;
    uint64_t tileOffset = delta;
    if (row.activeQ == 2) {
        tileOffset = delta >> 1;
    } else if (row.activeQ == 3) {
        tileOffset = delta / 3;
    } else if (row.activeQ >= 4) {
        tileOffset = delta >> 2;
    }
    const uint64_t snapped =
        (tileOffset + bias) / kScoreAlignmentTiles * kScoreAlignmentTiles;
    return static_cast<uint32_t>(
        snapped < row.tiles ? snapped : row.tiles);
}

LIFETCH_V2_DEVICE inline uint32_t WeightedScoreBoundary(
    uint64_t totalWork, uint32_t cores, uint32_t cut,
    const WeightedScoreRow& row, uint32_t bias)
{
    if (!cores) {
        return 0;
    }
    const uint64_t target = totalWork * cut / cores;
    return WeightedScoreBoundaryAtTarget(target, row, bias);
}

// Evaluate the three legal alignment phases against the actual row/core
// partition. Minimize maximum modeled core work first, then total squared
// load, then the number of nonempty ScoreRange calls. The round phase remains
// the deterministic tie-breaker, preserving the legacy rotation when it is
// equally good.
LIFETCH_V2_DEVICE inline uint32_t SelectWeightedScoreBias(
    uint64_t totalWork, uint32_t cores, const WeightedScoreRow* ordered,
    uint32_t count, uint32_t preferredBias, uint64_t* cutTargets)
{
    if (!cores || cores > kMaxBatch || !cutTargets) {
        return preferredBias;
    }
    for (uint32_t core = 0; core < cores; ++core) {
        cutTargets[core] = totalWork * (core + 1) / cores;
    }
    if (!totalWork || !count || count > kMaxBatch) {
        return preferredBias;
    }

    const uint32_t candidates[3] = {
        0, kScoreAlignmentTiles / 2, kScoreAlignmentTiles - 1
    };
    uint32_t bestBias = preferredBias;
    uint64_t bestMaxLoad = UINT64_MAX;
    uint64_t bestSquaredLoad = UINT64_MAX;
    uint32_t bestShardCount = UINT32_MAX;

    for (uint32_t candidateIndex = 0; candidateIndex < 3; ++candidateIndex) {
        const uint32_t bias = candidates[candidateIndex];
        uint64_t coreLoads[kMaxBatch]{};
        uint32_t shardCount = 0;

        for (uint32_t i = 0; i < count; ++i) {
            uint32_t previous = 0;
            for (uint32_t core = 0; core < cores; ++core) {
                const uint32_t next = WeightedScoreBoundaryAtTarget(
                    cutTargets[core], ordered[i], bias);
                if (next > previous) {
                    coreLoads[core] +=
                        uint64_t(next - previous) * ordered[i].activeQ;
                    ++shardCount;
                }
                previous = next;
            }
        }

        uint64_t maxLoad = 0;
        uint64_t squaredLoad = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint64_t load = coreLoads[core];
            if (load > maxLoad) maxLoad = load;
            squaredLoad += load * load;
        }

        const bool better =
            maxLoad < bestMaxLoad ||
            (maxLoad == bestMaxLoad && squaredLoad < bestSquaredLoad) ||
            (maxLoad == bestMaxLoad && squaredLoad == bestSquaredLoad &&
                shardCount < bestShardCount) ||
            (maxLoad == bestMaxLoad && squaredLoad == bestSquaredLoad &&
                shardCount == bestShardCount && bias == preferredBias &&
                bestBias != preferredBias);
        if (better) {
            bestBias = bias;
            bestMaxLoad = maxLoad;
            bestSquaredLoad = squaredLoad;
            bestShardCount = shardCount;
        }
    }
    return bestBias;
}

}  // namespace lifetchv2

#undef LIFETCH_V2_DEVICE
