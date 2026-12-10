// SPDX-License-Identifier: Apache-2.0
// CPU-only contract test for the frozen Second Slot LPT estimator.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <iostream>

#include "post_group_lpt.h"

namespace {
void Check(bool ok, const char* message) {
    if (!ok) {
        std::fprintf(stderr, "POST_GROUP_LPT_TEST_FAIL: %s\n", message);
        std::exit(1);
    }
}
}  // namespace

int main() {
    lifetchv2::RoundSchedule bpr4{};
    Check(lifetchv2::MakeRoundSchedule(8, 4, 32, 16, bpr4),
          "B8/BPR4 schedule must be accepted");
    Check(lifetchv2::IsSecondSlotLptGeometry(bpr4),
          "B8/BPR4 must enable Second Slot LPT");
    Check(bpr4.RoundCount() == 2,
          "BPR4 must execute two rounds");
    Check(bpr4.ScoreCores(0) == 32 &&
          bpr4.ScoreCores(1) == 24,
          "BPR4 Score AIC allocation mismatch");

    lifetchv2::RoundSchedule bpr8{};
    Check(lifetchv2::MakeRoundSchedule(8, 8, 32, 16, bpr8),
          "B8/BPR8 schedule must be accepted");
    Check(lifetchv2::IsSecondSlotLptGeometry(bpr8),
          "B8/BPR8 must preserve original LPT geometry");

    lifetchv2::RoundSchedule bpr2{};
    Check(lifetchv2::MakeRoundSchedule(8, 2, 32, 16, bpr2),
          "BPR2 base schedule must remain legal");
    Check(!lifetchv2::IsSecondSlotLptGeometry(bpr2),
          "BPR2 must not enable Second Slot LPT");

    const uint32_t visible[8][4] = {
        {131072, 131072, 131072, 131072},
        {65536, 65536, 65536, 65536},
        {32768, 32768, 32768, 32768},
        {16384, 16384, 16384, 16384},
        {131072, 131072, 131072, 131072},
        {65536, 65536, 65536, 65536},
        {32768, 32768, 32768, 32768},
        {16384, 16384, 16384, 16384},
    };

    uint64_t costs[8]{};
    for (uint32_t row = 0; row < 8; ++row) {
        Check(lifetchv2::EstimatePostWorkMilliTicks(visible[row], &costs[row]),
              "H16-R5 row must be accepted by frozen estimator");
    }
    Check(costs[0] == 40640063, "128K frozen Model A cost mismatch");
    Check(costs[1] == 29566179, "64K frozen Model A cost mismatch");
    Check(costs[2] == 24029237, "32K frozen Model A cost mismatch");
    Check(costs[3] == 21260766, "16K frozen Model A cost mismatch");

    uint32_t secondRows[4]{};
    Check(lifetchv2::BuildSecondSlotLptMap(costs, secondRows),
          "H16-R5 Second Slot LPT map must be produced");
    Check(secondRows[0] == 7 && secondRows[1] == 6 &&
          secondRows[2] == 5 && secondRows[3] == 4,
          "H16-R5 map must be G0:R8, G1:R7, G2:R6, G3:R5");

    const uint32_t uniformVisible[4] = {65536, 65536, 65536, 65536};
    uint64_t uniformCosts[8]{};
    for (uint32_t row = 0; row < 8; ++row) {
        Check(lifetchv2::EstimatePostWorkMilliTicks(
                  uniformVisible, &uniformCosts[row]),
              "uniform row must be accepted");
    }
    uint32_t uniformSecond[4]{};
    Check(lifetchv2::BuildSecondSlotLptMap(uniformCosts, uniformSecond),
          "uniform map must be produced");
    Check(uniformSecond[0] == 4 && uniformSecond[1] == 5 &&
          uniformSecond[2] == 6 && uniformSecond[3] == 7,
          "uniform costs must deterministically reduce to RR");

    const uint32_t outOfRange[4] = {8192, 8192, 8192, 8192};
    uint64_t rejectedCost = 0;
    Check(!lifetchv2::EstimatePostWorkMilliTicks(outOfRange, &rejectedCost),
          "out-of-range visibility must trigger RR fallback");

    std::cout << "POST_GROUP_LPT_TESTS_PASS h16_second_slot=1 "
                 "bpr4_geometry=1 bpr8_geometry=1 bpr2_rejected=1 "
                 "uniform_rr_fallback=1 range_guard=1\n";
    return 0;
}
