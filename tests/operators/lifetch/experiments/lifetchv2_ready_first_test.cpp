// SPDX-License-Identifier: Apache-2.0
#include "post_group_ready.h"
#include <algorithm>
#include <cassert>
#include <cstdio>
#include <vector>

using namespace lifetchv2;

int main() {
    unsigned geometries = 0, promotions = 0;
    for (uint32_t batch = 1; batch <= 32; ++batch) {
        for (uint32_t bpr = 1; bpr <= 32; ++bpr) {
            for (uint32_t requested = 4; requested <= 60; requested += 4) {
                RoundSchedule s{};
                assert(MakeRoundSchedule(batch, bpr, 32, requested, s));
                ++geometries;
                const uint32_t groups = s.postAivs / 4;
                std::vector<std::vector<uint32_t>> rows(groups);
                for (uint32_t r = 0; r < s.RoundCount(); ++r) {
                    const uint32_t n = s.RowCount(r);
                    const uint32_t cores = s.ScoreCores(r);
                    uint32_t lengths[32]{}, queries[32]{};
                    WeightedScoreRow ordered[32]{};
                    uint64_t cuts[32]{};
                    for (uint32_t i = 0; i < n; ++i) {
                        lengths[i] = 128 * (1 + (i * 137 + r * 17 + batch) % 1024);
                        queries[i] = (i + batch) % 5;
                        rows[i % groups].push_back(s.FirstRow(r) + i);
                    }
                    const auto work = OrderWeightedScoreRows(s, r, lengths, queries, 131072, ordered);
                    const auto bias = SelectWeightedScoreBias(work, cores, ordered, n, ScoreAlignmentBias(r), cuts);
                    for (uint32_t i = 0; i < n; ++i) {
                        uint64_t expected = 0;
                        for (uint32_t c = 0; c < cores; ++c) {
                            if (WeightedScoreBoundary(work, cores, c, ordered[i], bias) !=
                                WeightedScoreBoundary(work, cores, c + 1, ordered[i], bias))
                                expected |= uint64_t{3} << (2 * c);
                        }
                        assert(PostScoreProducerMask(ordered[i].row, ordered, cuts, cores, bias) == expected);
                    }
                    for (uint32_t g = 0; g < groups; ++g) {
                        const auto begin = ReadyFirstSlot(r, s.batchPerRound, g, groups);
                        const auto width = ReadyFirstWidth(n, g, groups);
                        assert(begin <= rows[g].size());
                        assert(width == std::min<size_t>(4, rows[g].size() - begin));
                        for (uint32_t choice = 0; choice < width; ++choice) {
                            auto actual = rows[g], expected = rows[g];
                            assert(actual[begin] == s.FirstRow(r) + g);
                            PromoteReadyRow(actual.data() + begin, choice);
                            std::rotate(expected.begin() + begin, expected.begin() + begin + choice,
                                        expected.begin() + begin + choice + 1);
                            assert(actual == expected);
                            ++promotions;
                        }
                    }
                }
            }
        }
    }
    std::printf("READY_FIRST_PASS geometries=%u choices=%u\n", geometries, promotions);
}
