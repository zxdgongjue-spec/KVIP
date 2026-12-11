// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "round_schedule.h"

#if defined(__CCE_AICORE__)
#define LIFETCH_READY_DEVICE __aicore__
#else
#define LIFETCH_READY_DEVICE
#endif

namespace lifetchv2 {

// One decision per group per round. Bound the number of row masks on the
// leader, even for B32 with a single four-lane group.
constexpr uint32_t kReadyFirstWindow = 4;

// All preceding rounds are full. The last may contain a partial RR tail.
LIFETCH_READY_DEVICE inline uint32_t ReadyFirstSlot(
    uint32_t round, uint32_t batchPerRound, uint32_t group, uint32_t groups) {
    return round * (1 + (batchPerRound - 1 - group) / groups);
}

LIFETCH_READY_DEVICE inline uint32_t ReadyFirstWidth(
    uint32_t n, uint32_t group, uint32_t groups) {
    if (group >= n) return 0;
    const uint32_t count = 1 + (n - 1 - group) / groups;
    return count < kReadyFirstWindow ? count : kReadyFirstWindow;
}

LIFETCH_READY_DEVICE inline uint64_t PostScoreProducerMask(
    uint32_t row, const WeightedScoreRow* ordered, const uint64_t* cutTargets,
    uint32_t scoreCores, uint32_t bias) {
    uint32_t rank = 0;
    while (ordered[rank].row != row) ++rank;
    uint64_t active = 0;
    uint32_t previous = 0;
    for (uint32_t core = 0; core < scoreCores; ++core) {
        const uint32_t next = WeightedScoreBoundaryAtTarget(
            cutTargets[core], ordered[rank], bias);
        if (previous != next) active |= uint64_t{3} << (2 * core);
        previous = next;
    }
    return active;
}

// The unchosen rows keep their RR order. The same array subsequently drives
// the last-row join, CQ completion and commit.
LIFETCH_READY_DEVICE inline void PromoteReadyRow(
    uint32_t* rows, uint32_t offset) {
    const uint32_t chosen = rows[offset];
    for (uint32_t i = offset; i > 0; --i) rows[i] = rows[i - 1];
    rows[0] = chosen;
}

}  // namespace lifetchv2

#undef LIFETCH_READY_DEVICE
