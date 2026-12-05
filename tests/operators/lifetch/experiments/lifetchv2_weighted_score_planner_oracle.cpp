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
        testExample();

        std::cout << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS "
                     "uniform_cases=2048 mixed_cases=2000 alignment_cases=1\n";
        std::cout << "NOTE: CPU model only; not NPU latency.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "LIFETCHV2_WEIGHTED_SCORE_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 1;
    }
}
