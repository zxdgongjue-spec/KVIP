// SPDX-License-Identifier: Apache-2.0
// CPU-only oracle for the LIFetchV2 Q-weighted Score scheduling candidate.
//
// This deliberately does not change the production kernel. The baseline uses
// the exact helpers in round_schedule.h. The candidate is isolated here until
// its workload model and boundary invariants have been reviewed.
//
// Build/run: see docs/nextgen/milestones/NEXTGEN_LIFETCHV2_P1_SCORE_WORKLOAD_AUDIT_20261204.md

#include "round_schedule.h"
#include "score_bindings.h"

#include <algorithm>
#include <cstddef>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using lifetchv2::RoundSchedule;
using lifetchv2::ScoreRow;

constexpr uint32_t kQueries = 4;
constexpr uint32_t kTileTokens = lifetchv2::kScoreTileTokens;
constexpr uint32_t kAlignmentTiles = lifetchv2::kScoreAlignmentTiles;

struct Request {
    uint32_t row;
    uint32_t keyLength;
    uint32_t activeQ;
};

struct WeightedScoreRow {
    uint32_t row;
    uint32_t tiles;
    uint32_t activeQ;
    uint64_t startWork;
    uint64_t work;
};

struct TileRange {
    uint32_t begin = 0;
    uint32_t end = 0;
};

struct Partition {
    std::array<uint64_t, lifetchv2::kMaxBatch> coreWork{};
    std::array<uint64_t, lifetchv2::kMaxBatch> coreTiles{};
    std::array<uint32_t, lifetchv2::kMaxBatch> scoreCalls{};
    std::array<std::array<TileRange, lifetchv2::kMaxBatch>,
               lifetchv2::kMaxBatch> rowRanges{};
    uint64_t totalWork = 0;
};

struct RoundStats {
    uint32_t round = 0;
    uint32_t firstRow = 0;
    uint32_t rows = 0;
    uint32_t scoreCores = 0;
    uint64_t totalWork = 0;
    uint64_t maxCoreWork = 0;
    uint32_t totalScoreCalls = 0;
    uint32_t maxScoreCallsPerCore = 0;
};

struct Plan {
    std::array<uint64_t, lifetchv2::kMaxBatch> cumulativeCoreWork{};
    std::vector<RoundStats> rounds;
    uint64_t totalWork = 0;
    uint64_t maxCoreWork = 0;
};

void Require(bool condition, const std::string& message)
{
    if (!condition) {
        throw std::runtime_error(message);
    }
}

uint32_t CeilDiv(uint32_t value, uint32_t divisor)
{
    return value / divisor + (value % divisor != 0);
}

uint32_t ClipLength(uint32_t length, uint32_t history)
{
    return std::min(length, history);
}

uint32_t TileCount(uint32_t length, uint32_t history)
{
    return CeilDiv(ClipLength(length, history), kTileTokens);
}

uint32_t ActiveQueries(uint32_t value)
{
    return std::min(value, kQueries);
}

uint32_t AlignmentBias(uint32_t round)
{
    return lifetchv2::ScoreAlignmentBias(round);
}

// Candidate row ordering: stable shortest-first by Q-weighted tile work.
// Equal-work rows retain their original request order.
uint64_t OrderWeightedRows(const RoundSchedule& schedule, uint32_t round,
                           const uint32_t* lengths, const uint32_t* activeQ,
                           uint32_t history, WeightedScoreRow* ordered)
{
    const uint32_t count = schedule.RowCount(round);
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t tiles = TileCount(lengths[i], history);
        const uint32_t q = ActiveQueries(activeQ[i]);
        const uint64_t work = uint64_t(tiles) * q;
        uint32_t rank = i;
        while (rank && ordered[rank - 1].work > work) {
            ordered[rank] = ordered[rank - 1];
            --rank;
        }
        ordered[rank] = {schedule.FirstRow(round) + i, tiles, q, 0, work};
    }

    uint64_t total = 0;
    for (uint32_t i = 0; i < count; ++i) {
        ordered[i].startWork = total;
        total += ordered[i].work;
    }
    return total;
}

// Convert a cut in Q-weighted tile units back to a legal S2 tile boundary.
// Q=0 rows intentionally have no Score range; QLI returns before doing work
// when actual_seq_lengths_query[row] is zero.
uint32_t WeightedScoreBoundary(uint64_t totalWork, uint32_t cores,
                               uint32_t cut, const WeightedScoreRow& row,
                               uint32_t bias)
{
    if (!row.activeQ || !row.tiles) {
        return 0;
    }
    const uint64_t target = totalWork * cut / cores;
    if (target <= row.startWork) {
        return 0;
    }
    if (target >= row.startWork + row.work) {
        return row.tiles;
    }
    const uint64_t tileOffset = (target - row.startWork) / row.activeQ;
    const uint64_t snapped = (tileOffset + bias) / kAlignmentTiles * kAlignmentTiles;
    return static_cast<uint32_t>(std::min<uint64_t>(snapped, row.tiles));
}

Partition PartitionBaseline(const RoundSchedule& schedule, uint32_t round,
                            const uint32_t* lengths, const uint32_t* activeQ,
                            uint32_t history)
{
    Partition result;
    const uint32_t count = schedule.RowCount(round);
    const uint32_t first = schedule.FirstRow(round);
    const uint32_t cores = schedule.ScoreCores(round);
    const uint32_t bias = AlignmentBias(round);
    uint32_t clipped[lifetchv2::kMaxBatch]{};
    ScoreRow ordered[lifetchv2::kMaxBatch]{};

    for (uint32_t i = 0; i < count; ++i) {
        clipped[i] = ClipLength(lengths[i], history);
        result.totalWork += uint64_t(TileCount(clipped[i], history)) *
                            ActiveQueries(activeQ[i]);
    }
    const uint64_t totalTiles =
        lifetchv2::OrderScoreRows(schedule, round, clipped, ordered);

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t local = ordered[i].row - first;
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t begin = lifetchv2::ScoreBoundary(
                totalTiles, cores, core, ordered[i], bias);
            const uint32_t end = lifetchv2::ScoreBoundary(
                totalTiles, cores, core + 1, ordered[i], bias);
            Require(begin == previous && end >= begin,
                    "baseline boundary is not monotonic/contiguous");
            result.rowRanges[local][core] = {begin, end};
            if (end > begin) {
                result.coreTiles[core] += end - begin;
                result.coreWork[core] +=
                    uint64_t(ActiveQueries(activeQ[local])) * (end - begin);
                ++result.scoreCalls[core];
            }
            previous = end;
        }
        Require(previous == ordered[i].tiles,
                "baseline row coverage does not reach final tile");
    }
    return result;
}

Partition PartitionWeighted(const RoundSchedule& schedule, uint32_t round,
                            const uint32_t* lengths, const uint32_t* activeQ,
                            uint32_t history)
{
    Partition result;
    const uint32_t count = schedule.RowCount(round);
    const uint32_t first = schedule.FirstRow(round);
    const uint32_t cores = schedule.ScoreCores(round);
    const uint32_t bias = AlignmentBias(round);
    WeightedScoreRow ordered[lifetchv2::kMaxBatch]{};

    const uint64_t totalWork =
        OrderWeightedRows(schedule, round, lengths, activeQ, history, ordered);
    result.totalWork = totalWork;

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t local = ordered[i].row - first;
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t begin = WeightedScoreBoundary(
                totalWork, cores, core, ordered[i], bias);
            const uint32_t end = WeightedScoreBoundary(
                totalWork, cores, core + 1, ordered[i], bias);
            Require(begin == previous && end >= begin,
                    "weighted boundary is not monotonic/contiguous");
            result.rowRanges[local][core] = {begin, end};
            if (end > begin) {
                result.coreTiles[core] += end - begin;
                result.coreWork[core] +=
                    uint64_t(ordered[i].activeQ) * (end - begin);
                ++result.scoreCalls[core];
            }
            previous = end;
        }

        if (ordered[i].activeQ == 0) {
            Require(previous == 0, "Q=0 row must not schedule Score tiles");
        } else {
            Require(previous == ordered[i].tiles,
                    "weighted row coverage does not reach final tile");
        }
    }

    uint64_t assignedWork = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        assignedWork += result.coreWork[core];
    }
    Require(assignedWork == totalWork,
            "weighted partition changed total Q-weighted work");
    return result;
}

void ValidateBaselineCoverage(const Partition& partition,
                              const std::vector<Request>& requests,
                              uint32_t first, uint32_t count,
                              uint32_t cores, uint32_t history)
{
    for (uint32_t local = 0; local < count; ++local) {
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const auto range = partition.rowRanges[local][core];
            Require(range.begin == previous && range.end >= range.begin,
                    "baseline coverage has gap or overlap");
            previous = range.end;
        }
        Require(previous == TileCount(requests[first + local].keyLength, history),
                "baseline coverage incomplete");
    }
}

void ValidateWeightedCoverage(const Partition& partition,
                               const std::vector<Request>& requests,
                               uint32_t first, uint32_t count,
                               uint32_t cores, uint32_t history)
{
    for (uint32_t local = 0; local < count; ++local) {
        const uint32_t tiles = TileCount(requests[first + local].keyLength, history);
        const uint32_t q = ActiveQueries(requests[first + local].activeQ);
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const auto range = partition.rowRanges[local][core];
            Require(range.begin == previous && range.end >= range.begin,
                    "weighted coverage has gap or overlap");
            previous = range.end;
        }
        Require(previous == (q ? tiles : 0),
                "weighted coverage does not match active-Q semantics");
    }
}

Plan Simulate(const std::vector<Request>& requests, uint32_t history,
              uint32_t batchPerRound, uint32_t cubeCores, uint32_t postAivs,
              bool weighted)
{
    RoundSchedule schedule{};
    Require(lifetchv2::MakeRoundSchedule(
                static_cast<uint32_t>(requests.size()), batchPerRound,
                cubeCores, postAivs, schedule),
            "invalid RoundSchedule configuration");

    Plan plan;
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round);
        const uint32_t count = schedule.RowCount(round);
        const uint32_t cores = schedule.ScoreCores(round);
        uint32_t lengths[lifetchv2::kMaxBatch]{};
        uint32_t activeQ[lifetchv2::kMaxBatch]{};

        for (uint32_t i = 0; i < count; ++i) {
            lengths[i] = requests[first + i].keyLength;
            activeQ[i] = requests[first + i].activeQ;
        }

        const Partition part = weighted
            ? PartitionWeighted(schedule, round, lengths, activeQ, history)
            : PartitionBaseline(schedule, round, lengths, activeQ, history);

        if (weighted) {
            ValidateWeightedCoverage(part, requests, first, count, cores, history);
        } else {
            ValidateBaselineCoverage(part, requests, first, count, cores, history);
        }

        RoundStats stats;
        stats.round = round;
        stats.firstRow = first;
        stats.rows = count;
        stats.scoreCores = cores;
        stats.totalWork = part.totalWork;
        for (uint32_t core = 0; core < cores; ++core) {
            plan.cumulativeCoreWork[core] += part.coreWork[core];
            stats.maxCoreWork = std::max(stats.maxCoreWork, part.coreWork[core]);
            stats.totalScoreCalls += part.scoreCalls[core];
            stats.maxScoreCallsPerCore =
                std::max(stats.maxScoreCallsPerCore, part.scoreCalls[core]);
        }
        plan.totalWork += part.totalWork;
        plan.rounds.push_back(stats);
    }

    for (uint32_t core = 0; core < cubeCores; ++core) {
        plan.maxCoreWork =
            std::max(plan.maxCoreWork, plan.cumulativeCoreWork[core]);
    }
    return plan;
}

void TestScheduleContract()
{
    RoundSchedule schedule{};
    Require(lifetchv2::MakeRoundSchedule(16, 8, 32, 16, schedule),
            "valid schedule rejected");
    Require(schedule.RoundCount() == 2, "round count mismatch");
    Require(schedule.ScoreCores(0) == 32, "round 0 must use all Score AICs");
    Require(schedule.ScoreCores(1) == 24, "later rounds must reserve Post AICs");
    Require(schedule.FirstPostVector() == 48, "Post vector start mismatch");
}

void TestReadyAndTraceLayout()
{
    RoundSchedule schedule{};
    Require(lifetchv2::MakeRoundSchedule(16, 16, 32, 16, schedule),
            "ready/trace layout schedule rejected");
    Require(lifetchv2::kReadyWords == 16,
            "native Ready records must remain 16 uint64 words");
    Require(schedule.ReadyWord(0, 1) - schedule.ReadyWord(0, 0) == 16,
            "AIV Ready record stride must remain 16 uint64 words");
    Require(schedule.ReadyWord(1, 0) - schedule.ReadyWord(0, 0) ==
                schedule.ScoreCores(0) * lifetchv2::kVectorsPerCube * 16,
            "per-request native Ready stride mismatch");
    Require(5 <= lifetchv2::kReadyWords,
            "AIV diagnostic fields exceed the native Ready record");
    Require(sizeof(lifetchv2::ScoreBindings) == 29 * sizeof(uint64_t),
            "optional AIC trace binding size mismatch");
    Require(offsetof(lifetchv2::ScoreBindings, postTrace) == 23 * sizeof(uint64_t),
            "existing PostTrace binding offset changed");
    Require(offsetof(lifetchv2::ScoreBindings, scoreTrace) == 28 * sizeof(uint64_t),
            "optional AIC trace pointer must be appended after existing bindings");
}

void TestUniformQParity()
{
    const uint32_t history = 524288;
    std::mt19937 rng(0x51c0ffee);

    // A uniform Q factor must cancel from the weighted partition. This is
    // stronger than checking Q4 alone and covers Q1/Q2/Q3/Q4 geometries.
    for (uint32_t q = 1; q <= kQueries; ++q) {
        for (uint32_t test = 0; test < 128; ++test) {
            const uint32_t batch = 1 + (rng() % lifetchv2::kMaxBatch);
            const uint32_t batchPerRound = 1 + (rng() % lifetchv2::kMaxBatch);
            const uint32_t cubeCores = 4 + (rng() % 29);
            const uint32_t maxPostGroups = (2 * cubeCores - 1) / 4;
            const uint32_t postAivs = 4 * (1 + (rng() % maxPostGroups));

            std::vector<Request> requests;
            requests.reserve(batch);
            for (uint32_t row = 0; row < batch; ++row) {
                requests.push_back({row, static_cast<uint32_t>(rng() % (history + 1U)), q});
            }

            RoundSchedule schedule{};
            Require(lifetchv2::MakeRoundSchedule(
                        batch, batchPerRound, cubeCores, postAivs, schedule),
                    "uniform-Q schedule rejected");

            for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
                const uint32_t first = schedule.FirstRow(round);
                const uint32_t count = schedule.RowCount(round);
                uint32_t lengths[lifetchv2::kMaxBatch]{};
                uint32_t activeQ[lifetchv2::kMaxBatch]{};
                for (uint32_t i = 0; i < count; ++i) {
                    lengths[i] = requests[first + i].keyLength;
                    activeQ[i] = q;
                }

                const auto baseline =
                    PartitionBaseline(schedule, round, lengths, activeQ, history);
                const auto weighted =
                    PartitionWeighted(schedule, round, lengths, activeQ, history);
                const uint32_t cores = schedule.ScoreCores(round);

                Require(baseline.totalWork == weighted.totalWork,
                        "uniform-Q total work mismatch");
                for (uint32_t row = 0; row < count; ++row) {
                    for (uint32_t core = 0; core < cores; ++core) {
                        const auto a = baseline.rowRanges[row][core];
                        const auto b = weighted.rowRanges[row][core];
                        Require(a.begin == b.begin && a.end == b.end,
                                "uniform Q1/Q2/Q3/Q4 must preserve baseline ranges");
                    }
                }
                for (uint32_t core = 0; core < cores; ++core) {
                    Require(baseline.coreWork[core] == weighted.coreWork[core],
                            "uniform-Q per-core work mismatch");
                }
            }
        }
    }
}

void TestZeroQFastSkip()
{
    const uint32_t history = 131072;
    std::vector<Request> requests;
    for (uint32_t i = 0; i < 8; ++i) {
        requests.push_back({i, history, 0});
    }
    const auto baseline = Simulate(requests, history, 8, 32, 16, false);
    const auto weighted = Simulate(requests, history, 8, 32, 16, true);
    Require(baseline.totalWork == 0 && weighted.totalWork == 0,
            "Q=0 must contribute zero arithmetic work");
    Require(weighted.rounds[0].totalScoreCalls == 0,
            "weighted Q=0 rows must not create ScoreRange calls");
    Require(baseline.rounds[0].totalScoreCalls > 0,
            "baseline fixture must expose no-op ScoreRange calls");
}

uint64_t ProducerMaskFromPartition(const Partition& partition,
                                     uint32_t local, uint32_t cores)
{
    uint64_t mask = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        const auto range = partition.rowRanges[local][core];
        if (range.begin != range.end) {
            mask |= uint64_t{3} << (2 * core);
        }
    }
    return mask;
}

uint64_t WeightedConsumerMask(const RoundSchedule& schedule, uint32_t round,
                              const uint32_t* lengths, const uint32_t* activeQ,
                              uint32_t history, uint32_t local)
{
    WeightedScoreRow ordered[lifetchv2::kMaxBatch]{};
    const uint32_t count = schedule.RowCount(round);
    const uint32_t cores = schedule.ScoreCores(round);
    const uint32_t row = schedule.FirstRow(round) + local;
    const uint32_t bias = AlignmentBias(round);
    const uint64_t total =
        OrderWeightedRows(schedule, round, lengths, activeQ, history, ordered);

    uint32_t rank = 0;
    while (rank < count && ordered[rank].row != row) ++rank;
    Require(rank < count, "weighted consumer could not find row");

    uint64_t active = 0;
    uint32_t previous = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        const uint32_t next = WeightedScoreBoundary(
            total, cores, core + 1, ordered[rank], bias);
        if (previous != next) active |= uint64_t{3} << (2 * core);
        previous = next;
    }
    return active;
}

// Model the currently deployed Tile-only consumer to catch an asymmetric
// Producer-only integration before it can become a device-side deadlock.
uint64_t LegacyConsumerMask(const RoundSchedule& schedule, uint32_t round,
                            const uint32_t* lengths, uint32_t history,
                            uint32_t local)
{
    ScoreRow ordered[lifetchv2::kMaxBatch]{};
    uint32_t clipped[lifetchv2::kMaxBatch]{};
    const uint32_t count = schedule.RowCount(round);
    const uint32_t cores = schedule.ScoreCores(round);
    const uint32_t row = schedule.FirstRow(round) + local;
    const uint32_t bias = AlignmentBias(round);

    for (uint32_t i = 0; i < count; ++i) {
        clipped[i] = ClipLength(lengths[i], history);
    }
    const uint64_t total =
        lifetchv2::OrderScoreRows(schedule, round, clipped, ordered);

    uint32_t rank = 0;
    while (rank < count && ordered[rank].row != row) ++rank;
    Require(rank < count, "legacy consumer could not find row");

    uint64_t active = 0;
    uint32_t previous = 0;
    for (uint32_t core = 0; core < cores; ++core) {
        const uint32_t next = lifetchv2::ScoreBoundary(
            total, cores, core + 1, ordered[rank], bias);
        if (previous != next) active |= uint64_t{3} << (2 * core);
        previous = next;
    }
    return active;
}

void TestMixedQReadyMaskParity()
{
    const uint32_t history = 524288;

    // Deterministic Q0 regression: the weighted Producer has no shard, while
    // the legacy Tile-only Consumer still waits for the old producer mask.
    {
        const std::vector<uint32_t> lengths{32768, 65536, 8192, 262144};
        const std::vector<uint32_t> activeQ{0, 2, 1, 0};
        RoundSchedule schedule{};
        Require(lifetchv2::MakeRoundSchedule(4, 4, 8, 4, schedule),
                "ready-mask regression schedule rejected");

        const auto partition = PartitionWeighted(
            schedule, 0, lengths.data(), activeQ.data(), history);
        const uint64_t producer =
            ProducerMaskFromPartition(partition, 0, schedule.ScoreCores(0));
        const uint64_t weightedConsumer = WeightedConsumerMask(
            schedule, 0, lengths.data(), activeQ.data(), history, 0);
        const uint64_t legacyConsumer = LegacyConsumerMask(
            schedule, 0, lengths.data(), history, 0);

        Require(producer == 0, "Q0 weighted Producer must publish no Score-ready bits");
        Require(weightedConsumer == producer,
                "weighted Producer/Consumer mask mismatch for Q0 row");
        Require(legacyConsumer != producer,
                "fixture failed to expose the stale legacy Consumer mask");
    }

    std::mt19937 rng(0x7ead1234);
    const std::array<uint32_t, 3> histories{2048, 131072, 524288};
    for (uint32_t test = 0; test < 2000; ++test) {
        const uint32_t batch = 1 + (rng() % lifetchv2::kMaxBatch);
        const uint32_t batchPerRound = 1 + (rng() % lifetchv2::kMaxBatch);
        const uint32_t cubeCores = 4 + (rng() % 29);
        const uint32_t maxPostGroups = (2 * cubeCores - 1) / 4;
        const uint32_t postAivs = 4 * (1 + (rng() % maxPostGroups));
        const uint32_t selectedHistory = histories[rng() % histories.size()];

        std::vector<uint32_t> lengths(batch);
        std::vector<uint32_t> activeQ(batch);
        for (uint32_t row = 0; row < batch; ++row) {
            lengths[row] = rng() % (selectedHistory + 1);
            activeQ[row] = rng() % (kQueries + 1);
        }

        RoundSchedule schedule{};
        Require(lifetchv2::MakeRoundSchedule(
                    batch, batchPerRound, cubeCores, postAivs, schedule),
                "mixed-Q ready-mask schedule rejected");

        for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
            const uint32_t first = schedule.FirstRow(round);
            const uint32_t count = schedule.RowCount(round);
            const uint32_t cores = schedule.ScoreCores(round);
            const auto partition = PartitionWeighted(
                schedule, round, lengths.data() + first,
                activeQ.data() + first, selectedHistory);

            for (uint32_t local = 0; local < count; ++local) {
                const uint64_t producer =
                    ProducerMaskFromPartition(partition, local, cores);
                const uint64_t consumer = WeightedConsumerMask(
                    schedule, round, lengths.data() + first,
                    activeQ.data() + first, selectedHistory, local);
                Require(producer == consumer,
                        "mixed-Q weighted Producer/Consumer mask mismatch");

                if (activeQ[first + local] == 0 ||
                    TileCount(lengths[first + local], selectedHistory) == 0) {
                    Require(producer == 0,
                            "empty-work row must not wait on Score producers");
                }
            }
        }
    }
}

void TestRandomCoverage()
{
    std::mt19937 rng(0x5eed1234);
    const std::array<uint32_t, 3> histories{2048, 131072, 524288};

    for (uint32_t test = 0; test < 2000; ++test) {
        const uint32_t batch = 1 + (rng() % lifetchv2::kMaxBatch);
        const uint32_t batchPerRound = 1 + (rng() % lifetchv2::kMaxBatch);
        const uint32_t cubeCores = 4 + (rng() % 29);
        const uint32_t maxPostGroups = (2 * cubeCores - 1) / 4;
        const uint32_t postAivs = 4 * (1 + (rng() % maxPostGroups));
        const uint32_t history = histories[rng() % histories.size()];

        std::vector<Request> requests;
        requests.reserve(batch);
        for (uint32_t row = 0; row < batch; ++row) {
            const uint32_t length = rng() % (history + 1);
            const uint32_t q = rng() % (kQueries + 1);
            requests.push_back({row, length, q});
        }

        (void)Simulate(requests, history, batchPerRound,
                       cubeCores, postAivs, false);
        (void)Simulate(requests, history, batchPerRound,
                       cubeCores, postAivs, true);
    }
}

std::vector<Request> ExampleWorkload()
{
    return {
        {0, 524288, 4}, {1, 262144, 3}, {2, 131072, 2}, {3, 131072, 1},
        {4,  65536, 4}, {5,  65536, 2}, {6,  32768, 4}, {7,  16384, 1},
        {8,   8192, 4}, {9,   4096, 2}, {10, 2048, 1}, {11, 262144, 0},
        {12, 131072, 3}, {13, 65536, 2}, {14, 32768, 1}, {15, 16384, 4},
    };
}

void PrintPlan(const char* label, const Plan& plan, uint32_t cubeCores)
{
    const double mean = cubeCores
        ? static_cast<double>(plan.totalWork) / cubeCores : 0.0;
    const double imbalance = mean > 0
        ? static_cast<double>(plan.maxCoreWork) / mean : 0.0;

    std::cout << std::left << std::setw(22) << label
              << " total_q_tiles=" << plan.totalWork
              << " max_cumulative_core_work=" << plan.maxCoreWork
              << " mean_per_cube=" << std::fixed << std::setprecision(1) << mean
              << " max/mean=" << std::setprecision(3) << imbalance
              << '\n';

    for (const auto& round : plan.rounds) {
        std::cout << "  round=" << round.round
                  << " rows=" << round.firstRow << ".."
                  << (round.firstRow + round.rows - 1)
                  << " score_aics=" << round.scoreCores
                  << " total_work=" << round.totalWork
                  << " max_core_work=" << round.maxCoreWork
                  << " score_range_calls=" << round.totalScoreCalls
                  << " max_calls_per_core=" << round.maxScoreCallsPerCore
                  << '\n';
    }
}

}  // namespace

int main()
{
    try {
        TestScheduleContract();
        TestReadyAndTraceLayout();
        TestUniformQParity();
        TestMixedQReadyMaskParity();
        TestZeroQFastSkip();
        TestRandomCoverage();

        constexpr uint32_t history = 524288;
        constexpr uint32_t batchPerRound = 16;
        constexpr uint32_t cubeCores = 32;
        constexpr uint32_t postAivs = 16;
        const auto requests = ExampleWorkload();

        const auto baseline = Simulate(
            requests, history, batchPerRound, cubeCores, postAivs, false);
        const auto weighted = Simulate(
            requests, history, batchPerRound, cubeCores, postAivs, true);

        Require(baseline.totalWork == weighted.totalWork,
                "candidate changed total arithmetic work");
        Require(weighted.maxCoreWork < baseline.maxCoreWork,
                "mixed-Q example should improve modeled max core work");

        std::cout << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS\n";
        std::cout << "Model: activeQ * ceil(min(keyLength, history) / 128)\n";
        std::cout << "Alignment: 16 S2 tiles; bias phase: 8, 0, 15\n";
        std::cout << "Geometry: B=16, batchPerRound=16, cubeCores=32, postAivs=16\n";
        PrintPlan("current_tile_only", baseline, cubeCores);
        PrintPlan("candidate_q_weighted", weighted, cubeCores);

        const double reduction =
            100.0 * (baseline.maxCoreWork - weighted.maxCoreWork) /
            baseline.maxCoreWork;
        std::cout << "modeled_max_core_work_reduction_pct="
                  << std::fixed << std::setprecision(2) << reduction << '\n';
        std::cout << "NOTE: This is an integer scheduling oracle, not measured NPU latency.\n";
        std::cout << "PASS tests=6 random_cases=2000 uniform_q_cases=512 ready_mask_cases=2000\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_FAIL: "
                  << error.what() << '\n';
        return 1;
    }
}
