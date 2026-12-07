// SPDX-License-Identifier: Apache-2.0
// CPU-only contract test for the LIFetchV2 Q-weighted Score planner.

#include "round_schedule.h"
#include "score_bindings.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace lifetchv2;

static_assert(sizeof(ScoreBindings) == 28 * sizeof(uint64_t),
              "Main ABI size changed");
static_assert(offsetof(ScoreBindings, postTrace) == 23 * sizeof(uint64_t),
              "postTrace offset changed");

namespace {

constexpr uint32_t B = 32;
constexpr uint32_t Q = 4;

struct Range {
    uint32_t begin = 0;
    uint32_t end = 0;
};

struct Part {
    std::array<uint64_t, B> work{};
    std::array<std::array<Range, B>, B> ranges{};
    uint64_t total = 0;
};

struct ResourcePart {
    std::array<uint64_t, B> aicM64{};
    std::array<uint64_t, B> aiv0Rows{};
    std::array<uint64_t, B> aiv1Rows{};
    std::array<uint64_t, B> scoreOutputBytes{};
    std::array<uint32_t, B> nonemptyRanges{};
};

void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}

uint32_t clipq(uint32_t q) {
    return std::min(q, Q);
}

uint32_t tiles(uint32_t len, uint32_t history) {
    len = std::min(len, history);
    return len / 128 + (len % 128 != 0);
}

Part partition(const RoundSchedule& s, uint32_t r,
               const uint32_t* l, const uint32_t* q,
               uint32_t h, bool weighted) {
    Part p;
    const uint32_t n = s.RowCount(r);
    const uint32_t first = s.FirstRow(r);
    const uint32_t cores = s.ScoreCores(r);
    const uint32_t preferredBias = ScoreAlignmentBias(r);

    auto assign = [&](uint32_t local, uint32_t rowTiles,
                      uint32_t activeQ, auto boundary) {
        uint32_t prev = 0;

        for (uint32_t c = 0; c < cores; ++c) {
            const uint32_t b = boundary(c);
            const uint32_t e = boundary(c + 1);

            check(b == prev && e >= b, "range gap/overlap");

            p.ranges[local][c] = {b, e};

            if (e > b) {
                p.work[c] += uint64_t(activeQ) * (e - b);
            }
            prev = e;
        }

        check(prev == (weighted && activeQ == 0 ? 0 : rowTiles),
              "row coverage mismatch");
    };

    if (weighted) {
        WeightedScoreRow o[B]{};
        uint64_t cutTargets[B]{};
        p.total = OrderWeightedScoreRows(s, r, l, q, h, o);
        const uint32_t bias = SelectWeightedScoreBias(
            p.total, cores, o, n, preferredBias, cutTargets);

        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t local = o[i].row - first;
            assign(local, o[i].tiles, o[i].activeQ,
                [&](uint32_t cut) {
                    const uint64_t target = cut == 0 ? 0 : cutTargets[cut - 1];
                    return WeightedScoreBoundaryAtTarget(target, o[i], bias);
                });
        }
    } else {
        uint32_t clipped[B]{};
        ScoreRow o[B]{};

        for (uint32_t i = 0; i < n; ++i) {
            clipped[i] = std::min(l[i], h);
            p.total += uint64_t(tiles(l[i], h)) * clipq(q[i]);
        }

        const uint64_t totalTiles =
            OrderScoreRows(s, r, clipped, o);

        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t local = o[i].row - first;
            assign(local, o[i].tiles, clipq(q[local]),
                [&](uint32_t cut) {
                    return ScoreBoundary(
                        totalTiles, cores, cut, o[i], preferredBias);
                });
        }
    }

    if (weighted) {
        uint64_t sum = 0;
        for (uint32_t c = 0; c < cores; ++c) sum += p.work[c];
        check(sum == p.total, "weighted work conservation");
    }

    return p;
}

// Experimental candidate: balance the paired AIC/AIV critical compute
// geometry (M/64 == AIV-0 rows == ceil(activeQ/2)). Keep the real activeQ
// separately for the three-dimensional resource accounting below.
Part partitionPairGeometry(const RoundSchedule& s, uint32_t r,
                           const uint32_t* l, const uint32_t* q,
                           uint32_t h) {
    Part p;
    const uint32_t n = s.RowCount(r);
    const uint32_t first = s.FirstRow(r);
    const uint32_t cores = s.ScoreCores(r);
    const uint32_t preferredBias = ScoreAlignmentBias(r);
    uint32_t pairQ[B]{};
    for (uint32_t i = 0; i < n; ++i) {
        pairQ[i] = (clipq(q[i]) + 1) / 2;
    }

    WeightedScoreRow ordered[B]{};
    p.total = OrderWeightedScoreRows(s, r, l, pairQ, h, ordered);
    uint64_t cutTargets[B]{};
    const uint32_t bias = SelectWeightedScoreBias(
        p.total, cores, ordered, n, preferredBias, cutTargets);

    for (uint32_t i = 0; i < n; ++i) {
        const uint32_t local = ordered[i].row - first;
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t next = WeightedScoreBoundaryAtTarget(
                cutTargets[core], ordered[i], bias);
            check(next >= previous, "pair-geometry range regressed");
            p.ranges[local][core] = {previous, next};
            if (next > previous) {
                p.work[core] += uint64_t(next - previous) * pairQ[local];
            }
            previous = next;
        }
        check(previous == (pairQ[local] == 0 ? 0 : ordered[i].tiles),
              "pair-geometry row coverage mismatch");
    }

    uint64_t sum = 0;
    for (uint32_t core = 0; core < cores; ++core) sum += p.work[core];
    check(sum == p.total, "pair-geometry work conservation");
    return p;
}

ResourcePart measureResources(const Part& part, const uint32_t* activeQ,
                              uint32_t rows, uint32_t cores) {
    ResourcePart result{};
    for (uint32_t row = 0; row < rows; ++row) {
        const uint32_t q = clipq(activeQ[row]);
        for (uint32_t core = 0; core < cores; ++core) {
            const Range range = part.ranges[row][core];
            const uint32_t rangeTiles = range.end - range.begin;
            if (!rangeTiles) continue;
            const ScoreResourceWork work =
                ScoreResourceWorkForTiles(rangeTiles, q);
            result.aicM64[core] += work.aicM64Units;
            result.aiv0Rows[core] += work.aiv0Rows;
            result.aiv1Rows[core] += work.aiv1Rows;
            result.scoreOutputBytes[core] += work.scoreOutputBytes;
            ++result.nonemptyRanges[core];
        }
    }
    return result;
}

uint64_t producerMask(const Part& p, uint32_t local, uint32_t cores) {
    uint64_t mask = 0;
    for (uint32_t c = 0; c < cores; ++c) {
        const auto range = p.ranges[local][c];
        if (range.begin != range.end) {
            mask |= uint64_t{3} << (2 * c);
        }
    }
    return mask;
}

uint64_t consumerMask(const RoundSchedule& s, uint32_t r,
                      const uint32_t* l, const uint32_t* q,
                      uint32_t h, uint32_t local) {
    WeightedScoreRow o[B]{};

    const uint32_t n = s.RowCount(r);
    const uint32_t cores = s.ScoreCores(r);
    const uint32_t preferredBias = ScoreAlignmentBias(r);
    const uint32_t row = s.FirstRow(r) + local;

    const uint64_t total =
        OrderWeightedScoreRows(s, r, l, q, h, o);
    uint64_t cutTargets[B]{};
    const uint32_t bias = SelectWeightedScoreBias(
        total, cores, o, n, preferredBias, cutTargets);

    uint32_t rank = 0;
    while (rank < n && o[rank].row != row) ++rank;
    check(rank < n, "consumer row missing");

    uint64_t mask = 0;
    uint32_t prev = 0;

    for (uint32_t c = 0; c < cores; ++c) {
        const uint32_t next =
            WeightedScoreBoundaryAtTarget(cutTargets[c], o[rank], bias);

        if (prev != next) mask |= uint64_t{3} << (2 * c);
        prev = next;
    }

    return mask;
}

void testAbi() {
    RoundSchedule s{};
    check(MakeRoundSchedule(16, 16, 32, 16, s), "schedule rejected");
    check(s.ScoreCores(0) == 32 && s.FirstPostVector() == 48,
          "resource geometry changed");
    check(kReadyWords == 16 &&
          s.ReadyWord(1, 0) - s.ReadyWord(0, 0) == 1024,
          "Ready ABI changed");

    RoundSchedule narrow{};
    check(MakeRoundSchedule(1, 8, 32, 60, narrow),
          "narrow schedule rejected");
    check(narrow.postAivs == 4 && narrow.scoreCores == 30 &&
          narrow.FirstPostVector() == 60 && narrow.ScoreCores(0) == 32,
          "unused Post groups still reserve Score AICs");

    RoundSchedule wide{};
    check(MakeRoundSchedule(16, 8, 32, 60, wide),
          "wide schedule rejected");
    check(wide.postAivs == 32 && wide.scoreCores == 16,
          "Post groups were not capped to round width");
}

void testUniform() {
    std::mt19937 g(0x51c0ffee);
    const uint32_t hs[] = {2048, 131072, 524288};

    for (uint32_t q = 1; q <= Q; ++q) {
        for (int t = 0; t < 512; ++t) {
            const uint32_t b = 1 + g() % 32;
            const uint32_t bpr = 1 + g() % 32;
            const uint32_t cc = 4 + g() % 29;
            const uint32_t mp = (2 * cc - 1) / 4;
            const uint32_t pa = 4 * (1 + g() % mp);
            const uint32_t h = hs[g() % 3];

            RoundSchedule s{};
            check(MakeRoundSchedule(b, bpr, cc, pa, s),
                  "uniform schedule invalid");

            std::vector<uint32_t> l(b), a(b, q);
            for (auto& x : l) x = g() % (h + 1);

            for (uint32_t r = 0; r < s.RoundCount(); ++r) {
                const uint32_t f = s.FirstRow(r);

                const auto x = partition(s, r, l.data()+f, a.data()+f, h, false);
                const auto y = partition(s, r, l.data()+f, a.data()+f, h, true);

                check(x.total == y.total, "uniform work mismatch");

                uint64_t weightedSum = 0;
                for (uint32_t c = 0; c < s.ScoreCores(r); ++c) {
                    weightedSum += y.work[c];
                }
                check(weightedSum == y.total,
                      "uniform-Q selected plan lost work");
            }
        }
    }
}

void testMixed() {
    std::mt19937 g(0x7ead1234);
    const uint32_t hs[] = {2048, 131072, 524288};

    for (int t = 0; t < 2000; ++t) {
        const uint32_t b = 1 + g() % 32;
        const uint32_t bpr = 1 + g() % 32;
        const uint32_t cc = 4 + g() % 29;
        const uint32_t mp = (2 * cc - 1) / 4;
        const uint32_t pa = 4 * (1 + g() % mp);
        const uint32_t h = hs[g() % 3];

        RoundSchedule s{};
        check(MakeRoundSchedule(b, bpr, cc, pa, s),
              "mixed schedule invalid");

        std::vector<uint32_t> l(b), a(b);
        for (uint32_t i = 0; i < b; ++i) {
            l[i] = g() % (h + 1);
            a[i] = g() % 5;
        }

        for (uint32_t r = 0; r < s.RoundCount(); ++r) {
            const uint32_t f = s.FirstRow(r);
            const uint32_t n = s.RowCount(r);
            const auto p = partition(s, r, l.data()+f, a.data()+f, h, true);

            for (uint32_t i = 0; i < n; ++i) {
                const uint64_t prod = producerMask(p, i, s.ScoreCores(r));
                const uint64_t cons = consumerMask(
                    s, r, l.data()+f, a.data()+f, h, i);

                check(prod == cons, "Producer/Consumer Ready mask mismatch");

                if (!clipq(a[f+i]) || !tiles(l[f+i], h)) {
                    check(prod == 0, "empty row has Ready producer");
                }
            }
        }
    }
}

uint64_t maxWeightedWorkWithBias(
    const RoundSchedule& s, uint32_t r, const uint32_t* lengths,
    const uint32_t* activeQ, uint32_t history, uint32_t bias) {
    WeightedScoreRow ordered[B]{};
    const uint32_t n = s.RowCount(r);
    const uint32_t cores = s.ScoreCores(r);
    const uint64_t total =
        OrderWeightedScoreRows(s, r, lengths, activeQ, history, ordered);
    uint64_t loads[B]{};

    for (uint32_t i = 0; i < n; ++i) {
        uint32_t previous = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t next = WeightedScoreBoundary(
                total, cores, core + 1, ordered[i], bias);
            loads[core] += uint64_t(next - previous) * ordered[i].activeQ;
            previous = next;
        }
    }

    return *std::max_element(loads, loads + cores);
}

void testAlignmentBiasSelection() {
    // This aligned BS8/BPR4 case reproduces the round-2 Bias=15 imbalance.
    RoundSchedule s{};
    check(MakeRoundSchedule(12, 4, 32, 8, s),
          "bias-selection schedule invalid");

    const uint32_t lengths[4] = {8576, 38400, 80384, 82816};
    const uint32_t activeQ[4] = {4, 1, 1, 1};
    constexpr uint32_t round = 2;
    const uint32_t preferred = ScoreAlignmentBias(round);
    check(preferred == 15, "round-2 preferred bias changed");

    WeightedScoreRow ordered[B]{};
    const uint64_t total = OrderWeightedScoreRows(
        s, round, lengths, activeQ, 131072, ordered);
    uint64_t cutTargets[B]{};
    const uint32_t selected = SelectWeightedScoreBias(
        total, s.ScoreCores(round), ordered, 4, preferred, cutTargets);

    const uint64_t legacyMax = maxWeightedWorkWithBias(
        s, round, lengths, activeQ, 131072, preferred);
    const uint64_t selectedMax = maxWeightedWorkWithBias(
        s, round, lengths, activeQ, 131072, selected);
    const uint64_t bestCandidate = std::min({
        maxWeightedWorkWithBias(s, round, lengths, activeQ, 131072, 0),
        maxWeightedWorkWithBias(s, round, lengths, activeQ, 131072, 8),
        maxWeightedWorkWithBias(s, round, lengths, activeQ, 131072, 15)
    });

    check(legacyMax == 128, "adversarial legacy model changed");
    check(bestCandidate == 80 && selectedMax == bestCandidate && selected != preferred,
          "alignment planner did not select the best modeled phase");

    std::cout << "MODEL alignment_bias legacy_max=" << legacyMax
              << " selected_bias=" << selected
              << " selected_max=" << selectedMax << '\n';
}

void testResourceGeometry() {
    const uint64_t expectedAic[] = {0, 1, 1, 2, 2};
    const uint64_t expectedAiv0[] = {0, 1, 1, 2, 2};
    const uint64_t expectedAiv1[] = {0, 0, 1, 1, 2};
    const uint64_t expectedBytes[] = {0, 256, 512, 768, 1024};

    for (uint32_t q = 0; q <= Q; ++q) {
        const auto one = ScoreResourceWorkForTiles(1, q);
        check(one.aicM64Units == expectedAic[q], "AIC M/64 geometry mismatch");
        check(one.aiv0Rows == expectedAiv0[q], "AIV-0 row geometry mismatch");
        check(one.aiv1Rows == expectedAiv1[q], "AIV-1 row geometry mismatch");
        check(one.scoreOutputBytes == expectedBytes[q], "Score output byte geometry mismatch");

        const auto thirtyTwo = ScoreResourceWorkForTiles(32, q);
        check(thirtyTwo.aicM64Units == 32 * expectedAic[q],
              "AIC geometry did not scale with Tile count");
        check(thirtyTwo.aiv0Rows == 32 * expectedAiv0[q],
              "AIV-0 geometry did not scale with Tile count");
        check(thirtyTwo.aiv1Rows == 32 * expectedAiv1[q],
              "AIV-1 geometry did not scale with Tile count");
        check(thirtyTwo.scoreOutputBytes == 32 * expectedBytes[q],
              "output bytes did not scale with Tile count");
    }

    const auto clipped = ScoreResourceWorkForTiles(1, 99);
    const auto q4 = ScoreResourceWorkForTiles(1, 4);
    check(clipped.aicM64Units == q4.aicM64Units &&
          clipped.aiv0Rows == q4.aiv0Rows &&
          clipped.aiv1Rows == q4.aiv1Rows &&
          clipped.scoreOutputBytes == q4.scoreOutputBytes,
          "resource geometry did not clip activeQ to Q4");

    std::cout << "MODEL score_resource_geometry Q1..Q4=PASS\n";
}

void testThreeDimensionalModelTradeoff() {
    RoundSchedule s{};
    check(MakeRoundSchedule(16, 16, 32, 16, s),
          "resource-model schedule invalid");

    const uint32_t lengths[16] = {
        524288,262144,131072,131072,65536,65536,32768,16384,
        8192,4096,2048,262144,131072,65536,32768,16384
    };
    const uint32_t activeQ[16] = {
        4,3,2,1,4,2,4,1,4,2,1,0,3,2,1,4
    };

    const Part weighted = partition(s, 0, lengths, activeQ, 524288, true);
    const Part pair = partitionPairGeometry(s, 0, lengths, activeQ, 524288);
    const ResourcePart weightedResources =
        measureResources(weighted, activeQ, 16, s.ScoreCores(0));
    const ResourcePart pairResources =
        measureResources(pair, activeQ, 16, s.ScoreCores(0));

    const auto maxAic = [&](const ResourcePart& p) {
        return *std::max_element(p.aicM64.begin(),
                                 p.aicM64.begin() + s.ScoreCores(0));
    };
    const auto maxAiv0 = [&](const ResourcePart& p) {
        return *std::max_element(p.aiv0Rows.begin(),
                                 p.aiv0Rows.begin() + s.ScoreCores(0));
    };
    const auto maxAiv1 = [&](const ResourcePart& p) {
        return *std::max_element(p.aiv1Rows.begin(),
                                 p.aiv1Rows.begin() + s.ScoreCores(0));
    };
    const auto maxBytes = [&](const ResourcePart& p) {
        return *std::max_element(p.scoreOutputBytes.begin(),
                                 p.scoreOutputBytes.begin() + s.ScoreCores(0));
    };
    const auto maxRanges = [&](const ResourcePart& p) {
        return *std::max_element(p.nonemptyRanges.begin(),
                                 p.nonemptyRanges.begin() + s.ScoreCores(0));
    };

    uint64_t weightedTotalAic = 0, pairTotalAic = 0;
    uint64_t weightedTotalAiv1 = 0, pairTotalAiv1 = 0;
    uint64_t weightedTotalBytes = 0, pairTotalBytes = 0;
    for (uint32_t core = 0; core < s.ScoreCores(0); ++core) {
        weightedTotalAic += weightedResources.aicM64[core];
        pairTotalAic += pairResources.aicM64[core];
        weightedTotalAiv1 += weightedResources.aiv1Rows[core];
        pairTotalAiv1 += pairResources.aiv1Rows[core];
        weightedTotalBytes += weightedResources.scoreOutputBytes[core];
        pairTotalBytes += pairResources.scoreOutputBytes[core];
    }
    check(weightedTotalAic == 19760 && pairTotalAic == weightedTotalAic,
          "AIC resource work was not conserved across candidate partitions");
    check(weightedTotalAiv1 == 15264 && pairTotalAiv1 == weightedTotalAiv1,
          "AIV-1 resource work was not conserved across candidate partitions");
    check(weightedTotalBytes == 8966144 && pairTotalBytes == weightedTotalBytes,
          "Score output bytes were not conserved across candidate partitions");

    check(maxAic(weightedResources) == 1024 && maxAic(pairResources) == 640,
          "resource-model AIC tradeoff fixture changed");
    check(maxAiv0(weightedResources) == 1024 && maxAiv0(pairResources) == 640,
          "resource-model AIV-0 tradeoff fixture changed");
    check(maxAiv1(weightedResources) == 576 && maxAiv1(pairResources) == 640,
          "resource-model AIV-1 tradeoff fixture changed");
    check(maxBytes(weightedResources) == 294912 &&
          maxBytes(pairResources) == 327680,
          "resource-model output-byte tradeoff fixture changed");
    check(maxRanges(weightedResources) == 6 && maxRanges(pairResources) == 6,
          "resource-model Range-count fixture changed");

    std::cout << "MODEL score_resource_tradeoff"
              << " weighted_max_aic=" << maxAic(weightedResources)
              << " pair_max_aic=" << maxAic(pairResources)
              << " weighted_max_aiv1=" << maxAiv1(weightedResources)
              << " pair_max_aiv1=" << maxAiv1(pairResources)
              << " weighted_max_output_bytes=" << maxBytes(weightedResources)
              << " pair_max_output_bytes=" << maxBytes(pairResources)
              << " weighted_max_ranges=" << maxRanges(weightedResources)
              << " pair_max_ranges=" << maxRanges(pairResources)
              << '\n';
    std::cout << "NOTE: resource geometry is a CPU model, not an A5 latency result.\n";
}

void testExample() {
    RoundSchedule s{};
    check(MakeRoundSchedule(16, 16, 32, 16, s),
          "example schedule invalid");

    const uint32_t l[16] = {
        524288,262144,131072,131072,65536,65536,32768,16384,
        8192,4096,2048,262144,131072,65536,32768,16384
    };
    const uint32_t q[16] = {
        4,3,2,1,4,2,4,1,4,2,1,0,3,2,1,4
    };

    const auto x = partition(s, 0, l, q, 524288, false);
    const auto y = partition(s, 0, l, q, 524288, true);

    const uint64_t baseMax =
        *std::max_element(x.work.begin(), x.work.begin()+32);
    const uint64_t weightedMax =
        *std::max_element(y.work.begin(), y.work.begin()+32);

    check(weightedMax < baseMax,
          "mixed-Q example did not improve modeled max-core work");

    std::cout << "MODEL max_core_work baseline=" << baseMax
              << " weighted=" << weightedMax << '\n';
}

} // namespace

int main() {
    try {
        testAbi();
        testUniform();
        testMixed();
        testAlignmentBiasSelection();
        testResourceGeometry();
        testThreeDimensionalModelTradeoff();
        testExample();

        std::cout << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS "
                     "uniform_cases=2048 mixed_cases=2000 alignment_cases=1 resource_geometry=5 resource_tradeoff=1\n";
        std::cout << "NOTE: CPU model only; not NPU latency.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 1;
    }
}
