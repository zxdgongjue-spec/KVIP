#pragma once

#include <stdint.h>

#include "prefetch_contract.h"

#if defined(__CCE_AICORE__)
#define LIFETCH_PREFETCH_POLICY_DEVICE __aicore__
#else
#define LIFETCH_PREFETCH_POLICY_DEVICE
#endif

namespace lifetchv2 {
namespace prefetch_policy {

struct BudgetInput {
    uint32_t candidateCount;
    uint32_t slotsReserved;
    uint32_t requestIssued;
    uint32_t transportIssued;

    uint32_t candidateCapacity;
    uint32_t slotCapacity;
    uint32_t requestLimit;
    uint32_t transportLimit;
    uint32_t windowLimit;

    uint32_t sqDepth;
    uint32_t outstandingSq;
    uint32_t finalFetchSqReserve;

    uint32_t cqDepth;
    uint32_t requestWindow;
    uint32_t pendingPrefetchBatches;
    uint32_t pendingFinalMissBatches;
    uint32_t finalFetchCqReserve;

    bool queuePoisoned;
};

struct BudgetResult {
    bool valid;
    uint32_t tokenAllowance;
    uint32_t prefetchBatchAllowance;
};

LIFETCH_PREFETCH_POLICY_DEVICE inline bool IsPowerOfTwo(uint32_t value) {
    return value >= 2 && (value & (value - 1)) == 0;
}

LIFETCH_PREFETCH_POLICY_DEVICE inline uint32_t Min(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

LIFETCH_PREFETCH_POLICY_DEVICE inline uint32_t Remaining(uint32_t limit, uint32_t used) {
    return used < limit ? limit - used : 0;
}

// Shared by the Host Oracle and Device Runtime. One admitted token produces
// one WQE; one submitted request consumes one CQE. FinalMiss reserves are
// never spendable by Prefetch.
LIFETCH_PREFETCH_POLICY_DEVICE inline BudgetResult ComputeBudget(const BudgetInput& input) {
    BudgetResult result{false, 0, 0};

    if (!IsPowerOfTwo(input.sqDepth) ||
        input.outstandingSq > input.sqDepth ||
        input.finalFetchSqReserve > input.sqDepth ||
        !input.requestWindow ||
        input.cqDepth <= input.requestWindow ||
        input.pendingPrefetchBatches > input.requestWindow ||
        input.pendingFinalMissBatches > input.requestWindow - input.pendingPrefetchBatches ||
        input.finalFetchCqReserve > input.requestWindow) {
        return result;
    }

    result.valid = true;
    if (input.queuePoisoned) {
        return result;
    }

    const uint32_t usedCq = input.pendingPrefetchBatches + input.pendingFinalMissBatches;
    const uint32_t cqBudget = input.requestWindow - input.finalFetchCqReserve;
    const uint32_t allowedBatches = usedCq < cqBudget ? cqBudget - usedCq : 0;
    result.prefetchBatchAllowance = allowedBatches;
    if (!allowedBatches) {
        return result;
    }

    const uint32_t sqFree = input.sqDepth - input.outstandingSq;
    const uint32_t sqRoom = sqFree > input.finalFetchSqReserve
        ? sqFree - input.finalFetchSqReserve
        : 0;

    uint32_t allowance = input.candidateCount;
    allowance = Min(allowance, input.candidateCapacity);
    allowance = Min(allowance, Remaining(input.slotCapacity, input.slotsReserved));
    allowance = Min(allowance, Remaining(input.requestLimit, input.requestIssued));
    allowance = Min(allowance, Remaining(input.transportLimit, input.transportIssued));
    allowance = Min(allowance, input.windowLimit);
    allowance = Min(allowance, sqRoom);

    result.tokenAllowance = allowance;
    return result;
}

}  // namespace prefetch_policy
}  // namespace lifetchv2

#undef LIFETCH_PREFETCH_POLICY_DEVICE
