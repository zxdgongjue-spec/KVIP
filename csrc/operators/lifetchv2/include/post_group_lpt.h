#pragma once

#include "round_schedule.h"

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_POST_DEVICE __aicore__
#else
#define LIFETCH_V2_POST_DEVICE
#endif

namespace lifetchv2 {

enum class PostGroupPolicy : uint32_t {
    RoundRobin = 0,
    SecondSlotLpt = 1,
    ReadyFirst = 2,
};

constexpr uint32_t kPostGroupLptGroupCount = 4;
constexpr uint32_t kPostGroupLptRowCount = 8;
constexpr uint32_t kPostGroupLptFirstSlotRows = 4;
constexpr uint32_t kPostGroupLptChunkTokens = 16384;
constexpr uint32_t kPostGroupLptMinVisible = 16384;
constexpr uint32_t kPostGroupLptMaxVisible = 131072;

// Frozen R3/R4 Model A, expressed in milli-ticks to avoid device floating point.
// PostWork = max_q(TopK(visible_q) + LIDU_median) + WQE_median.
constexpr uint64_t kPostGroupLptTopKInterceptMilliTicks = 677795;
constexpr uint64_t kPostGroupLptTopKSlopeMilliTicks = 2768471;
constexpr uint64_t kPostGroupLptLiduMilliTicks = 10999000;
constexpr uint64_t kPostGroupLptWqeMilliTicks = 6815500;

LIFETCH_V2_POST_DEVICE inline bool EstimatePostWorkMilliTicks(
    const uint32_t* visibleQ, uint64_t* cost) {
    if (!visibleQ || !cost) {
        return false;
    }

    uint64_t maxLaneCost = 0;
    for (uint32_t q = 0; q < kScoreMaxQueries; ++q) {
        const uint32_t visible = visibleQ[q];
        if (visible < kPostGroupLptMinVisible ||
            visible > kPostGroupLptMaxVisible) {
            return false;
        }
        const uint64_t chunks =
            (uint64_t(visible) + kPostGroupLptChunkTokens - 1) /
            kPostGroupLptChunkTokens;
        const uint64_t topk =
            kPostGroupLptTopKInterceptMilliTicks +
            kPostGroupLptTopKSlopeMilliTicks * chunks;
        const uint64_t laneCost = topk + kPostGroupLptLiduMilliTicks;
        if (laneCost > maxLaneCost) {
            maxLaneCost = laneCost;
        }
    }

    *cost = maxLaneCost + kPostGroupLptWqeMilliTicks;
    return true;
}

// Four-group, two-slot LPT. Rows [0,4) are immutable First Slots;
// rows [4,8) are greedily assigned to the least-loaded Group.
LIFETCH_V2_POST_DEVICE inline bool BuildSecondSlotLptMap(
    const uint64_t* rowCosts, uint32_t* secondRows) {
    if (!rowCosts || !secondRows) {
        return false;
    }

    uint64_t groupLoads[kPostGroupLptGroupCount]{};
    bool assigned[kPostGroupLptGroupCount]{};
    for (uint32_t group = 0; group < kPostGroupLptGroupCount; ++group) {
        if (!rowCosts[group] || !rowCosts[group + kPostGroupLptFirstSlotRows]) {
            return false;
        }
        groupLoads[group] = rowCosts[group];
    }

    for (uint32_t slot = 0; slot < kPostGroupLptGroupCount; ++slot) {
        uint32_t selectedRow = UINT32_MAX;
        for (uint32_t offset = 0; offset < kPostGroupLptGroupCount; ++offset) {
            if (assigned[offset]) {
                continue;
            }
            const uint32_t row = kPostGroupLptFirstSlotRows + offset;
            if (selectedRow == UINT32_MAX ||
                rowCosts[row] > rowCosts[selectedRow] ||
                (rowCosts[row] == rowCosts[selectedRow] && row < selectedRow)) {
                selectedRow = row;
            }
        }
        if (selectedRow == UINT32_MAX) {
            return false;
        }

        uint32_t selectedGroup = 0;
        for (uint32_t group = 1; group < kPostGroupLptGroupCount; ++group) {
            if (groupLoads[group] < groupLoads[selectedGroup]) {
                selectedGroup = group;
            }
        }

        secondRows[selectedGroup] = selectedRow;
        groupLoads[selectedGroup] += rowCosts[selectedRow];
        assigned[selectedRow - kPostGroupLptFirstSlotRows] = true;
    }
    return true;
}

LIFETCH_V2_POST_DEVICE inline bool IsSecondSlotLptGeometry(
    const RoundSchedule& schedule) {
    const bool bpr4 =
        schedule.batchPerRound == kPostGroupLptGroupCount &&
        schedule.RoundCount() == 2;
    const bool bpr8 =
        schedule.batchPerRound == kPostGroupLptRowCount &&
        schedule.RoundCount() == 1;

    return schedule.batch == kPostGroupLptRowCount &&
        (bpr4 || bpr8) &&
        schedule.postAivs == kPostGroupLptGroupCount * kScoreMaxQueries;
}

}  // namespace lifetchv2

#undef LIFETCH_V2_POST_DEVICE
