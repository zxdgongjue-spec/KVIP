// SPDX-License-Identifier: Apache-2.0
// CPU-only oracle for deterministic LIFetchV2 PostGroup row scheduling.
// This model is intentionally isolated from device code: it compares mappings
// before any change to RunPost, URMA queues, or Score resource allocation.
//
// CSV timing extraction contract (Prefetch-OFF PostTrace, same test iteration):
//   score_ready = max_q(ready_q) - min(scoreBegin), relative to launch origin;
//   topk_q      = topkDone_q - start_q;
//   lidu_q      = liduDone_q - topkDone_q;
//   wqe_q       = postDone_q - max_q(liduDone_q), so Validated wait is not
//                 counted twice by the per-Q WQE phase;
//   commit      = max_q(commitDone_row_q) - commitStart, where commitStart is
//                 max_q(cqDone_q) for the first group row, then the previous
//                 group's row max(commitDone_q);
//   cqDrain     = cqDone - max_q(postDone_last_group_row_q). Supply the
//                 baseline median group CQ drain with --cq-drain-ticks.
// All values are device system ticks. This is a deterministic approximation;
// Score-ready times and per-stage costs are held fixed while mappings change.

#include <algorithm>
#include <array>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr uint32_t kQ = 4;

struct RowCost {
    uint32_t row = 0;
    uint64_t scoreReady = 0;
    std::array<uint64_t, kQ> dispatch{};
    std::array<uint64_t, kQ> topk{};
    std::array<uint64_t, kQ> lidu{};
    std::array<uint64_t, kQ> wqe{};
    uint64_t commit = 0;
};

using GroupRows = std::vector<std::vector<uint32_t>>;

struct PlanResult {
    std::string name;
    GroupRows groups;
    std::vector<uint64_t> postFinish;
    std::vector<uint64_t> finish;
    uint64_t postMakespan = 0;
    uint64_t makespan = 0;
};

void Check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

uint64_t Max4(const std::array<uint64_t, kQ>& values) {
    return *std::max_element(values.begin(), values.end());
}

// A row's scalar priority is only used to order the greedy planner.
// The simulator below retains per-Q timing and the group barriers.
uint64_t PostWork(const RowCost& row) {
    std::array<uint64_t, kQ> preWqe{};
    for (uint32_t q = 0; q < kQ; ++q) {
        preWqe[q] = row.topk[q] + row.lidu[q];
    }
    return Max4(row.dispatch) + Max4(preWqe) + Max4(row.wqe);
}

// Model the current Prefetch-OFF group pipeline:
//   * each Q lane performs TopK and LIDU independently;
//   * all four lanes rendezvous at Validated before WQE submission;
//   * WQE submission is per-Q and lanes may enter the next row independently;
//   * after the final row, the group drains CQ once;
//   * Mapping Commit is row-ordered and has a four-Q rendezvous per row.
struct GroupSimulation {
    uint64_t postFinish = 0;
    uint64_t finalFinish = 0;
};

// Dispatch is a per-Q residual measured after max(previous Q-lane PostDone,
// this row's ScoreReady). Keeping it separate prevents the oracle from
// silently dropping the observed scheduler/launch gap between readiness and
// TopK start.
GroupSimulation SimulateGroupDetailed(
    const std::vector<uint32_t>& rowIds,
    const std::vector<RowCost>& rows,
    bool useScoreRelease,
    uint64_t cqDrainTicks) {
    std::array<uint64_t, kQ> laneReady{};

    for (uint32_t rowId : rowIds) {
        const RowCost& row = rows.at(rowId);
        std::array<uint64_t, kQ> validatedAt{};

        for (uint32_t q = 0; q < kQ; ++q) {
            const uint64_t release = useScoreRelease ? row.scoreReady : 0;
            const uint64_t topkStart =
                std::max(laneReady[q], release) + row.dispatch[q];
            validatedAt[q] = topkStart + row.topk[q] + row.lidu[q];
        }

        const uint64_t validatedBarrier =
            *std::max_element(validatedAt.begin(), validatedAt.end());

        for (uint32_t q = 0; q < kQ; ++q) {
            laneReady[q] = validatedBarrier + row.wqe[q];
        }
    }

    const uint64_t lastPosted =
        *std::max_element(laneReady.begin(), laneReady.end());
    const uint64_t cqDone = lastPosted + cqDrainTicks;
    laneReady.fill(cqDone);

    for (uint32_t rowId : rowIds) {
        const RowCost& row = rows.at(rowId);
        const uint64_t commitBarrier =
            *std::max_element(laneReady.begin(), laneReady.end());
        for (uint32_t q = 0; q < kQ; ++q) {
            laneReady[q] = commitBarrier + row.commit;
        }
    }

    return {lastPosted, *std::max_element(laneReady.begin(), laneReady.end())};
}

uint64_t SimulateGroup(const std::vector<uint32_t>& rowIds,
                       const std::vector<RowCost>& rows,
                       bool useScoreRelease,
                       uint64_t cqDrainTicks) {
    return SimulateGroupDetailed(
        rowIds, rows, useScoreRelease, cqDrainTicks).finalFinish;
}

PlanResult Finalize(const std::string& name, GroupRows groups,
                    const std::vector<RowCost>& rows,
                    bool useScoreRelease, uint64_t cqDrainTicks) {
    PlanResult result;
    result.name = name;
    result.groups = std::move(groups);
    result.postFinish.resize(result.groups.size(), 0);
    result.finish.resize(result.groups.size(), 0);

    std::vector<uint32_t> seen(rows.size(), 0);
    for (size_t g = 0; g < result.groups.size(); ++g) {
        for (uint32_t rowId : result.groups[g]) {
            Check(rowId < rows.size(), "planner emitted an invalid row id");
            ++seen[rowId];
        }
        const auto simulated = SimulateGroupDetailed(
            result.groups[g], rows, useScoreRelease, cqDrainTicks);
        result.postFinish[g] = simulated.postFinish;
        result.finish[g] = simulated.finalFinish;
        result.postMakespan = std::max(
            result.postMakespan, result.postFinish[g]);
        result.makespan = std::max(result.makespan, result.finish[g]);
    }
    for (uint32_t count : seen) {
        Check(count == 1, "row coverage is not exactly once");
    }
    return result;
}

PlanResult RoundRobin(const std::vector<RowCost>& rows,
                      uint32_t groupCount, uint32_t batchPerRound,
                      uint64_t cqDrainTicks) {
    GroupRows groups(groupCount);
    for (uint32_t first = 0; first < rows.size(); first += batchPerRound) {
        const uint32_t count = std::min<uint32_t>(
            batchPerRound, static_cast<uint32_t>(rows.size()) - first);
        for (uint32_t local = 0; local < count; ++local) {
            groups[local % groupCount].push_back(first + local);
        }
    }
    return Finalize("RR", std::move(groups), rows, true, cqDrainTicks);
}

PlanResult GreedyLpt(const std::vector<RowCost>& rows,
                     uint32_t groupCount, uint32_t batchPerRound,
                     uint64_t cqDrainTicks, bool useScoreRelease) {
    GroupRows groups(groupCount);

    // RunPost restarts its local row walk at every RoundSchedule round.
    // Keep that boundary: each round is independently mapped to the same
    // fixed Post Groups, while each Group's queue/pipeline state carries on.
    for (uint32_t first = 0; first < rows.size(); first += batchPerRound) {
        const uint32_t count = std::min<uint32_t>(
            batchPerRound, static_cast<uint32_t>(rows.size()) - first);
        std::vector<uint32_t> order(count);
        std::iota(order.begin(), order.end(), first);
        std::stable_sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) {
                const uint64_t wa = PostWork(rows[a]);
                const uint64_t wb = PostWork(rows[b]);
                if (wa != wb) return wa > wb;
                return rows[a].row < rows[b].row;
            });

        const uint32_t activeGroups = std::min(groupCount, count);
        for (uint32_t rowId : order) {
            uint32_t bestGroup = 0;
            uint64_t bestFinish = std::numeric_limits<uint64_t>::max();

            for (uint32_t g = 0; g < activeGroups; ++g) {
                groups[g].push_back(rowId);
                const uint64_t finish = SimulateGroupDetailed(
                    groups[g], rows, useScoreRelease, cqDrainTicks).postFinish;
                groups[g].pop_back();

                if (finish < bestFinish) {
                    bestFinish = finish;
                    bestGroup = g;
                }
            }
            groups[bestGroup].push_back(rowId);
        }
    }

    return Finalize(useScoreRelease ? "RELEASE_LPT" : "LPT",
                    std::move(groups), rows, true, cqDrainTicks);
}

enum class ScheduleObjective {
    kPostFirst,
    kFinalFirst,
    kLexicographic,
};

const char* ObjectiveName(ScheduleObjective objective) {
    switch (objective) {
        case ScheduleObjective::kPostFirst: return "POST_FIRST";
        case ScheduleObjective::kFinalFirst: return "FINAL_FIRST";
        case ScheduleObjective::kLexicographic: return "LEXICOGRAPHIC";
    }
    return "UNKNOWN";
}

// All variants use identical row priority (descending PostWork) and actual
// Score release timing. Only the Group-selection objective changes.
// Strict comparisons retain the lower Group id on an exact objective tie.
PlanResult GreedyObjective(const std::vector<RowCost>& rows,
                           uint32_t groupCount, uint32_t batchPerRound,
                           uint64_t cqDrainTicks,
                           ScheduleObjective objective) {
    GroupRows groups(groupCount);

    for (uint32_t first = 0; first < rows.size(); first += batchPerRound) {
        const uint32_t count = std::min<uint32_t>(
            batchPerRound, static_cast<uint32_t>(rows.size()) - first);
        std::vector<uint32_t> order(count);
        std::iota(order.begin(), order.end(), first);
        std::stable_sort(order.begin(), order.end(),
            [&](uint32_t a, uint32_t b) {
                const uint64_t wa = PostWork(rows[a]);
                const uint64_t wb = PostWork(rows[b]);
                if (wa != wb) return wa > wb;
                return rows[a].row < rows[b].row;
            });

        const uint32_t activeGroups = std::min(groupCount, count);
        for (uint32_t rowId : order) {
            uint32_t bestGroup = 0;
            GroupSimulation best{};
            bool haveBest = false;

            for (uint32_t g = 0; g < activeGroups; ++g) {
                groups[g].push_back(rowId);
                const auto candidate = SimulateGroupDetailed(
                    groups[g], rows, true, cqDrainTicks);
                groups[g].pop_back();

                bool better = !haveBest;
                if (haveBest) {
                    switch (objective) {
                        case ScheduleObjective::kPostFirst:
                            better = candidate.postFinish < best.postFinish;
                            break;
                        case ScheduleObjective::kFinalFirst:
                            better = candidate.finalFinish < best.finalFinish;
                            break;
                        case ScheduleObjective::kLexicographic:
                            better =
                                candidate.postFinish < best.postFinish ||
                                (candidate.postFinish == best.postFinish &&
                                 candidate.finalFinish < best.finalFinish);
                            break;
                    }
                }
                if (better) {
                    best = candidate;
                    bestGroup = g;
                    haveBest = true;
                }
            }
            groups[bestGroup].push_back(rowId);
        }
    }

    return Finalize(ObjectiveName(objective), std::move(groups),
                    rows, true, cqDrainTicks);
}

// Exact 4! (or up to 8!) search for the second request slot while preserving
// the first row assigned to each Group by the current row%groups mapping.
// This is the conservative BS8/Groups4 experiment described by the R3/R4
// offline analysis; it avoids remapping the first service wave.
PlanResult EnumerateSecondSlot(
    const std::vector<RowCost>& rows,
    uint32_t groupCount,
    uint32_t batchPerRound,
    uint64_t cqDrainTicks) {
    Check(groupCount > 0 && groupCount <= 8,
          "second-slot enumeration supports 1..8 Groups");
    Check(rows.size() == 2 * groupCount,
          "second-slot enumeration requires exactly two rows per Group");
    Check(batchPerRound >= rows.size(),
          "second-slot enumeration requires one RoundSchedule round");

    std::vector<uint32_t> secondRows(groupCount);
    std::iota(secondRows.begin(), secondRows.end(), groupCount);

    PlanResult best;
    bool haveBest = false;
    do {
        GroupRows groups(groupCount);
        for (uint32_t group = 0; group < groupCount; ++group) {
            groups[group].push_back(group);
            groups[group].push_back(secondRows[group]);
        }
        auto candidate = Finalize(
            "EXACT_SECOND_SLOT", std::move(groups), rows, true, cqDrainTicks);
        if (!haveBest ||
            candidate.postMakespan < best.postMakespan ||
            (candidate.postMakespan == best.postMakespan &&
             candidate.makespan < best.makespan)) {
            best = std::move(candidate);
            haveBest = true;
        }
    } while (std::next_permutation(secondRows.begin(), secondRows.end()));

    Check(haveBest, "second-slot enumeration produced no candidate");
    return best;
}

std::string Trim(std::string value) {
    const auto first = value.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = value.find_last_not_of(" \t\r\n");
    return value.substr(first, last - first + 1);
}

std::vector<std::string> SplitCsv(const std::string& line) {
    std::vector<std::string> fields;
    std::stringstream stream(line);
    std::string field;
    while (std::getline(stream, field, ',')) fields.push_back(Trim(field));
    return fields;
}

uint64_t ParseU64(const std::string& value, const std::string& field) {
    size_t used = 0;
    uint64_t parsed = 0;
    try {
        parsed = std::stoull(value, &used, 10);
    } catch (const std::exception&) {
        throw std::runtime_error(
            "invalid integer in field " + field + ": [" + value + "]");
    }
    Check(used == value.size(), "invalid integer in field " + field +
          ": [" + value + "]");
    return parsed;
}

std::vector<RowCost> LoadCsv(const std::string& path) {
    std::ifstream input(path);
    Check(input.good(), "cannot open input CSV: " + path);

    std::vector<RowCost> rows;
    std::string line;
    uint32_t lineNumber = 0;
    while (std::getline(input, line)) {
        ++lineNumber;
        if (line.empty() || line[0] == '#') continue;
        const auto f = SplitCsv(line);
        if (!f.empty() && f[0] == "row") continue;

        Check(f.size() == 15 || f.size() == 19,
              "CSV line " + std::to_string(lineNumber) +
              " must have 15 legacy columns or 19 columns including dispatch_q");

        RowCost row;
        row.row = static_cast<uint32_t>(ParseU64(f[0], "row"));
        row.scoreReady = ParseU64(f[1], "score_ready");
        size_t offset = 2;
        if (f.size() == 19) {
            for (uint32_t q = 0; q < kQ; ++q) {
                row.dispatch[q] = ParseU64(
                    f[offset + q], "dispatch_q" + std::to_string(q));
            }
            offset += kQ;
        }
        for (uint32_t q = 0; q < kQ; ++q) {
            row.topk[q] = ParseU64(f[offset + q], "topk_q" + std::to_string(q));
            row.lidu[q] = ParseU64(f[offset + 4 + q], "lidu_q" + std::to_string(q));
            row.wqe[q] = ParseU64(f[offset + 8 + q], "wqe_q" + std::to_string(q));
        }
        row.commit = ParseU64(f[offset + 12], "commit");
        rows.push_back(row);
    }

    Check(!rows.empty(), "input CSV contains no rows");
    std::stable_sort(rows.begin(), rows.end(),
        [](const RowCost& a, const RowCost& b) { return a.row < b.row; });
    for (size_t i = 1; i < rows.size(); ++i) {
        Check(rows[i - 1].row != rows[i].row, "duplicate row id in CSV");
    }

    // scoreReady is already relative to the earliest ScoreBegin timestamp.
    // Preserve this launch-origin offset so reported percentage gains are
    // comparable to v2_timeline's published_at / Last Post values.
    return rows;
}

RowCost MakeWorkRow(uint32_t rowId, uint64_t ready, uint64_t work) {
    RowCost row;
    row.row = rowId;
    row.scoreReady = ready;
    row.topk.fill(work);
    return row;
}

void CheckDeterministic(const PlanResult& a, const PlanResult& b) {
    Check(a.groups == b.groups, "planner mapping is not deterministic");
}

void TestUniformNoRegression() {
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 8; ++i) rows.push_back(MakeWorkRow(i, 0, 10));

    const auto rr = RoundRobin(rows, 4, 8, 5);
    const auto lpt = GreedyLpt(rows, 4, 8, 5, false);
    const auto release = GreedyLpt(rows, 4, 8, 5, true);

    Check(rr.makespan == lpt.makespan,
          "uniform workload: LPT changed makespan");
    Check(rr.makespan == release.makespan,
          "uniform workload: Release-LPT changed makespan");
    CheckDeterministic(release, GreedyLpt(rows, 4, 8, 5, true));
}

void TestSkewedWorkloadLptImproves() {
    const uint64_t costs[] = {100, 90, 80, 70, 60, 50, 40, 30};
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 8; ++i) {
        rows.push_back(MakeWorkRow(i, 0, costs[i]));
    }

    const auto rr = RoundRobin(rows, 4, 8, 0);
    const auto lpt = GreedyLpt(rows, 4, 8, 0, false);
    Check(lpt.makespan < rr.makespan,
          "skewed workload: LPT did not improve over RR");
}

void TestScoreReleaseAwareness() {
    std::vector<RowCost> rows;
    rows.push_back(MakeWorkRow(0, 0, 100));
    rows.push_back(MakeWorkRow(1, 1000, 90));
    rows.push_back(MakeWorkRow(2, 0, 80));
    rows.push_back(MakeWorkRow(3, 0, 70));

    const auto rr = RoundRobin(rows, 2, 4, 0);
    const auto lpt = GreedyLpt(rows, 2, 4, 0, false);
    const auto release = GreedyLpt(rows, 2, 4, 0, true);
    const auto lptActual = Finalize(
        "LPT_ACTUAL_RELEASE", lpt.groups, rows, true, 0);

    // GreedyLpt(false) may ignore Score release while choosing a Group,
    // but its reported result must still be finalized against actual release
    // timing. Keep this equality as a regression guard for that contract.
    Check(lpt.postFinish == lptActual.postFinish &&
          lpt.finish == lptActual.finish &&
          lpt.postMakespan == lptActual.postMakespan &&
          lpt.makespan == lptActual.makespan,
          "LPT result must use actual Score release timing");

    Check(release.makespan < lptActual.makespan,
          "Score release awareness did not improve predicted makespan");
    Check(release.makespan < rr.makespan,
          "Score release-aware planner did not beat RR in release fixture");
}

void TestPostAndFinalObjectiveTradeoff() {
    // Heterogeneous Commit costs create a real trade-off: Post-first gives
    // the shortest Post makespan, while Final-first accepts a longer Post
    // makespan to reduce the end-to-end makespan.
    const uint64_t work[] = {15, 83, 83, 36};
    const uint64_t commit[] = {74, 192, 23, 9};
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 4; ++i) {
        auto row = MakeWorkRow(i, 0, work[i]);
        row.commit = commit[i];
        rows.push_back(row);
    }

    const auto post = GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kPostFirst);
    const auto final = GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kFinalFirst);
    const auto lex = GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kLexicographic);
    const auto legacyPost = GreedyLpt(rows, 2, 4, 0, true);

    Check(post.groups == legacyPost.groups &&
          post.postFinish == legacyPost.postFinish &&
          post.finish == legacyPost.finish,
          "POST_FIRST must preserve the existing Release-LPT behavior");
    Check(post.postMakespan < final.postMakespan,
          "objective fixture: Final-first should expose Post regression");
    Check(final.makespan < post.makespan,
          "objective fixture: Final-first should improve final makespan");
    Check(lex.postMakespan == post.postMakespan,
          "objective fixture: lexicographic must preserve best Post makespan");
    Check(lex.groups != post.groups,
          "objective fixture: lexicographic tie-break was not exercised");
    CheckDeterministic(post, GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kPostFirst));
    CheckDeterministic(final, GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kFinalFirst));
    CheckDeterministic(lex, GreedyObjective(
        rows, 2, 4, 0, ScheduleObjective::kLexicographic));
}

void TestSmallAndLargeGroupCounts() {
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 3; ++i) {
        rows.push_back(MakeWorkRow(i, i * 10, 10 + i));
    }
    const auto one = GreedyLpt(rows, 1, 3, 0, true);
    const auto many = GreedyLpt(rows, 3, 3, 0, true);
    Check(one.groups.size() == 1 && one.groups[0].size() == 3,
          "single-group mapping failed");
    Check(many.groups.size() == 3 && many.makespan > 0,
          "three-group mapping failed");
    Check(many.groups[2].size() == 1 &&
          many.groups[2][0] < 3,
          "partial final round assigned work to an inactive Group");
}

void TestPerQLaneBarrierModel() {
    RowCost row;
    row.row = 0;
    row.topk = {100, 10, 10, 10};
    row.lidu = {5, 5, 5, 5};
    row.wqe = {20, 5, 5, 5};
    row.commit = 7;
    const std::vector<RowCost> rows{row};
    const uint64_t finish = SimulateGroup({0}, rows, true, 11);
    Check(finish == 143,
          "per-Q Validated/WQE/CQ/Commit barrier model changed");
}

void TestDispatchResidualAffectsPostFinish() {
    RowCost row;
    row.row = 0;
    row.dispatch = {1, 2, 3, 4};
    row.topk.fill(10);
    const auto simulated = SimulateGroupDetailed(
        {0}, std::vector<RowCost>{row}, true, 0);
    Check(simulated.postFinish == 14,
          "per-Q dispatch residual was not included in Post finish");
}

void TestSecondSlotEnumerationPreservesFirstSlot() {
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 8; ++i) {
        rows.push_back(MakeWorkRow(i, 0, 10 + i));
    }
    const auto exact = EnumerateSecondSlot(rows, 4, 8, 0);
    Check(exact.groups.size() == 4,
          "second-slot enumeration returned wrong Group count");
    for (uint32_t group = 0; group < 4; ++group) {
        Check(exact.groups[group].size() == 2 &&
              exact.groups[group][0] == group,
              "second-slot enumeration changed the first Group row");
    }
}

void TestRoundBoundaryMatchesRunPost() {
    std::vector<RowCost> rows;
    for (uint32_t i = 0; i < 10; ++i) {
        rows.push_back(MakeWorkRow(i, 0, 10));
    }
    const auto rr = RoundRobin(rows, 4, 8, 0);
    Check(rr.groups[0] == std::vector<uint32_t>({0, 4, 8}),
          "RR did not restart local assignment at each round");
    Check(rr.groups[1] == std::vector<uint32_t>({1, 5, 9}),
          "RR round-2 row mapping mismatch");
    Check(rr.groups[2] == std::vector<uint32_t>({2, 6}),
          "RR partial final round mapping mismatch");
    Check(rr.groups[3] == std::vector<uint32_t>({3, 7}),
          "RR partial final round mapping mismatch");

    const auto release = GreedyLpt(rows, 4, 8, 0, true);
    for (uint32_t g : {2U, 3U}) {
        for (uint32_t rowId : release.groups[g]) {
            Check(rowId < 8,
                  "LPT assigned a partial-round row to an inactive Group");
        }
    }
}

void RunBuiltInTests() {
    TestUniformNoRegression();
    TestSkewedWorkloadLptImproves();
    TestScoreReleaseAwareness();
    TestPostAndFinalObjectiveTradeoff();
    TestSmallAndLargeGroupCounts();
    TestPerQLaneBarrierModel();
    TestDispatchResidualAffectsPostFinish();
    TestSecondSlotEnumerationPreservesFirstSlot();
    TestRoundBoundaryMatchesRunPost();
    std::cout << "POSTGROUP_SCHEDULER_ORACLE_TESTS_PASS "
                 "uniform=1 skewed=1 release=1 geometry=1 qlane=1 "
                 "dispatch=1 post_objective=1 finalize=1 objectives=1 second_slot=1 rounds=1\n";
}

void PrintPlan(const PlanResult& result, const std::vector<RowCost>& rows) {
    const uint64_t minFinish = result.finish.empty()
        ? 0 : *std::min_element(result.finish.begin(), result.finish.end());
    const uint64_t sum = std::accumulate(
        result.finish.begin(), result.finish.end(), uint64_t{0});
    const double average = result.finish.empty()
        ? 0.0 : static_cast<double>(sum) / result.finish.size();

    std::cout << result.name
              << " post_makespan=" << result.postMakespan
              << " final_makespan=" << result.makespan
              << " min_group_finish=" << minFinish
              << " avg_group_finish=" << std::fixed << std::setprecision(2)
              << average
              << " imbalance="
              << (average > 0.0 ? result.makespan / average : 0.0)
              << '\n';

    for (size_t g = 0; g < result.groups.size(); ++g) {
        std::cout << "  G" << g
                  << " post_finish=" << result.postFinish[g]
                  << " final_finish=" << result.finish[g] << " rows=";
        for (size_t i = 0; i < result.groups[g].size(); ++i) {
            if (i) std::cout << ',';
            std::cout << rows.at(result.groups[g][i]).row;
        }
        std::cout << '\n';
    }
}

void PrintUsage(const char* argv0) {
    std::cout << "Usage: " << argv0
              << " [--input trace.csv] [--groups 4] [--batch-per-round 8] [--cq-drain-ticks N]\n"
              << "CSV columns:\n"
              << "row,score_ready,dispatch_q0,dispatch_q1,dispatch_q2,dispatch_q3,"
                 "topk_q0,topk_q1,topk_q2,topk_q3,"
                 "lidu_q0,lidu_q1,lidu_q2,lidu_q3,"
                 "wqe_q0,wqe_q1,wqe_q2,wqe_q3,commit\n"
              << "All timing values are integer device ticks. score_ready is "
                 "relative to the earliest ScoreBegin launch timestamp.\n"
              << "Legacy 15-column CSV is accepted with dispatch_q=0.\n"
              << "For 19 columns derive dispatch_q from start_q - "
                 "max(previous_post_q, ready_q), topk_q from topkDone_q - start_q, "
                 "lidu_q from liduDone_q - topkDone_q, and wqe_q from "
                 "postDone_q - max_q(liduDone_q).\n"
              << "Greedy mapping minimizes Post makespan; final_makespan adds "
                 "commit and a uniform CQ-drain approximation.\n"
              << "For exactly 2 rows per Group, also enumerate all second-slot "
                 "permutations while preserving each Group's first row.\n";
}

}  // namespace

int main(int argc, char** argv) {
    try {
        std::string inputPath;
        uint32_t groups = 4;
        uint32_t batchPerRound = 8;
        uint64_t cqDrainTicks = 0;

        for (int i = 1; i < argc; ++i) {
            const std::string arg = argv[i];
            if (arg == "--help" || arg == "-h") {
                PrintUsage(argv[0]);
                return 0;
            }
            if (arg == "--input" && i + 1 < argc) {
                inputPath = argv[++i];
            } else if (arg == "--groups" && i + 1 < argc) {
                groups = static_cast<uint32_t>(ParseU64(argv[++i], "groups"));
            } else if (arg == "--batch-per-round" && i + 1 < argc) {
                batchPerRound = static_cast<uint32_t>(
                    ParseU64(argv[++i], "batch-per-round"));
            } else if (arg == "--cq-drain-ticks" && i + 1 < argc) {
                cqDrainTicks = ParseU64(argv[++i], "cq-drain-ticks");
            } else {
                PrintUsage(argv[0]);
                throw std::runtime_error("unknown or incomplete argument: " + arg);
            }
        }

        Check(groups > 0 && groups <= 32, "groups must be in [1,32]");
        Check(batchPerRound > 0 && batchPerRound <= 32,
              "batch-per-round must be in [1,32]");
        Check(groups <= batchPerRound,
              "groups must not exceed batch-per-round (RoundSchedule contract)");

        RunBuiltInTests();

        if (!inputPath.empty()) {
            auto rows = LoadCsv(inputPath);
            Check(rows.size() <= 32, "batch rows must be <= 32");
            Check(groups <= rows.size(),
                  "groups must not exceed batch rows (RoundSchedule contract)");
            const auto rr = RoundRobin(rows, groups, batchPerRound, cqDrainTicks);
            const auto lpt = GreedyLpt(
                rows, groups, batchPerRound, cqDrainTicks, false);
            const auto release = GreedyLpt(
                rows, groups, batchPerRound, cqDrainTicks, true);
            const auto postFirst = GreedyObjective(
                rows, groups, batchPerRound, cqDrainTicks,
                ScheduleObjective::kPostFirst);
            const auto finalFirst = GreedyObjective(
                rows, groups, batchPerRound, cqDrainTicks,
                ScheduleObjective::kFinalFirst);
            const auto lexicographic = GreedyObjective(
                rows, groups, batchPerRound, cqDrainTicks,
                ScheduleObjective::kLexicographic);
            const bool canEnumerateSecondSlot =
                groups <= 8 && rows.size() == 2 * groups &&
                batchPerRound >= rows.size();

            std::cout << "INPUT rows=" << rows.size()
                      << " groups=" << groups
                      << " batch_per_round=" << batchPerRound
                      << " cq_drain_ticks=" << cqDrainTicks << '\n';
            PrintPlan(rr, rows);
            PrintPlan(lpt, rows);
            PrintPlan(release, rows);
            PrintPlan(postFirst, rows);
            PrintPlan(finalFirst, rows);
            PrintPlan(lexicographic, rows);
            if (canEnumerateSecondSlot) {
                const auto exact = EnumerateSecondSlot(
                    rows, groups, batchPerRound, cqDrainTicks);
                PrintPlan(exact, rows);
            }

            const auto gain = [&](uint64_t baseline, uint64_t candidate) {
                return baseline
                    ? (static_cast<double>(baseline) -
                       static_cast<double>(candidate)) * 100.0 /
                          static_cast<double>(baseline)
                    : 0.0;
            };
            std::cout << "MODEL_GAIN_PERCENT"
                      << " POST_LPT_vs_RR="
                      << gain(rr.postMakespan, lpt.postMakespan)
                      << " POST_RELEASE_LPT_vs_RR="
                      << gain(rr.postMakespan, release.postMakespan)
                      << " FINAL_LPT_vs_RR="
                      << gain(rr.makespan, lpt.makespan)
                      << " FINAL_RELEASE_LPT_vs_RR="
                      << gain(rr.makespan, release.makespan)
                      << " POST_FIRST_POST_vs_RR="
                      << gain(rr.postMakespan, postFirst.postMakespan)
                      << " POST_FIRST_FINAL_vs_RR="
                      << gain(rr.makespan, postFirst.makespan)
                      << " FINAL_FIRST_POST_vs_RR="
                      << gain(rr.postMakespan, finalFirst.postMakespan)
                      << " FINAL_FIRST_FINAL_vs_RR="
                      << gain(rr.makespan, finalFirst.makespan)
                      << " LEX_POST_vs_RR="
                      << gain(rr.postMakespan, lexicographic.postMakespan)
                      << " LEX_FINAL_vs_RR="
                      << gain(rr.makespan, lexicographic.makespan);
            if (canEnumerateSecondSlot) {
                const auto exact = EnumerateSecondSlot(
                    rows, groups, batchPerRound, cqDrainTicks);
                std::cout << " POST_EXACT_SECOND_SLOT_vs_RR="
                          << gain(rr.postMakespan, exact.postMakespan)
                          << " FINAL_EXACT_SECOND_SLOT_vs_RR="
                          << gain(rr.makespan, exact.makespan);
            }
            std::cout << '\n';
            std::cout << "NOTE: CPU scheduling model only; not NPU latency.\n";
        }

        return 0;
    } catch (const std::exception& e) {
        std::cerr << "POSTGROUP_SCHEDULER_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 1;
    }
}
