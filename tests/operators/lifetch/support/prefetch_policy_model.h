#pragma once

// Host-only policy oracle for the LIFetchV2 Prefetch integration.
// Device code must implement the same contract with bounded GM/UB storage;
// this file deliberately contains no CANN or runtime dependencies.

#include <stdint.h>

#include "prefetch_contract.h"

namespace lifetchv2 {
namespace prefetch_model {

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

inline bool IsPowerOfTwo(uint32_t value) {
    return value >= 2 && (value & (value - 1)) == 0;
}

inline uint32_t Min(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

inline uint32_t Remaining(uint32_t limit, uint32_t used) {
    return used < limit ? limit - used : 0;
}

// Mirrors Generic LI's PrefetchAllowance caps, then applies V2's shared
// Queue Ledger constraints. One admitted token produces one WQE; one submitted
// batch consumes one CQE. Final Miss reserves are never spendable by Prefetch.
inline BudgetResult ComputeBudget(const BudgetInput& input) {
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

    // The total in-flight window is shared. Existing FinalMiss batches and
    // the still-unused FinalMiss reserve both reduce Prefetch admission.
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

struct CandidateUnionResult {
    bool valid;
    uint32_t count;
    uint32_t invalidCount;
    uint32_t duplicateCount;
    uint32_t residentHitCount;
    uint32_t mappedSlotHitCount;
    uint32_t reservedCount;
    uint32_t truncatedCount;
};

// Stable Q-major candidate union. The caller supplies the existing token map,
// a bitmap of already-reserved tokens, and a scratch bitmap for deduplication.
// Only cold, unreserved, in-range tokens are emitted. Query order and TopK rank
// order are preserved; capacity truncation is deterministic.
inline CandidateUnionResult BuildColdCandidateUnion(
    const uint32_t* queryCandidates,
    const uint32_t* queryCounts,
    uint32_t queryCount,
    uint32_t queryStride,
    uint32_t history,
    uint32_t resident,
    uint32_t slotCapacity,
    const uint32_t* tokenToSlot,
    const uint32_t* reservedBitmap,
    uint32_t* seenBitmap,
    uint32_t bitmapWords,
    uint32_t capacity,
    uint32_t* output) {
    CandidateUnionResult result{false, 0, 0, 0, 0, 0, 0, 0};
    const uint32_t requiredWords = (history + 31U) / 32U;
    if (!queryCandidates || !queryCounts || !tokenToSlot || !seenBitmap ||
        (!output && capacity) || queryCount > 4 || resident > slotCapacity ||
        bitmapWords < requiredWords) {
        return result;
    }
    for (uint32_t word = 0; word < bitmapWords; ++word) {
        seenBitmap[word] = 0;
    }
    for (uint32_t q = 0; q < queryCount; ++q) {
        if (queryCounts[q] > queryStride) {
            return result;
        }
    }

    result.valid = true;
    for (uint32_t q = 0; q < queryCount; ++q) {
        for (uint32_t rank = 0; rank < queryCounts[q]; ++rank) {
            const uint32_t token = queryCandidates[q * queryStride + rank];
            if (token >= history) {
                ++result.invalidCount;
                result.valid = false;
                continue;
            }
            const uint32_t mappedSlot = tokenToSlot[token];
            if (mappedSlot != UINT32_MAX) {
                if (mappedSlot >= slotCapacity) {
                    result.valid = false;
                    ++result.invalidCount;
                    continue;
                }
                if (mappedSlot < resident) {
                    ++result.residentHitCount;
                } else {
                    ++result.mappedSlotHitCount;
                }
                continue;
            }
            const uint32_t word = token >> 5;
            const uint32_t bit = uint32_t{1} << (token & 31U);
            if (reservedBitmap && (reservedBitmap[word] & bit)) {
                ++result.reservedCount;
                continue;
            }
            if (seenBitmap[word] & bit) {
                ++result.duplicateCount;
                continue;
            }
            seenBitmap[word] |= bit;
            if (result.count < capacity) {
                output[result.count++] = token;
            } else {
                ++result.truncatedCount;
            }
        }
    }

    // Invalid IDs indicate a broken producer contract. Do not expose a partial
    // candidate list to the transport layer.
    if (!result.valid) {
        result.count = 0;
    }
    return result;
}

inline bool IsLegalTransition(PrefetchSlotState from, PrefetchSlotState to) {
    if (to == PrefetchSlotState::Failed) {
        return from == PrefetchSlotState::Reserved ||
            from == PrefetchSlotState::Submitted ||
            from == PrefetchSlotState::CqCompleted ||
            from == PrefetchSlotState::MappingCommitted;
    }
    switch (from) {
        case PrefetchSlotState::Empty:
            return to == PrefetchSlotState::Reserved;
        case PrefetchSlotState::Reserved:
            return to == PrefetchSlotState::Submitted;
        case PrefetchSlotState::Submitted:
            return to == PrefetchSlotState::CqCompleted;
        case PrefetchSlotState::CqCompleted:
            return to == PrefetchSlotState::MappingCommitted;
        case PrefetchSlotState::MappingCommitted:
            return to == PrefetchSlotState::Consumable;
        case PrefetchSlotState::Consumable:
        case PrefetchSlotState::Failed:
            return false;
    }
    return false;
}

// A completion can mutate a slot only when both generation and epoch match.
// This rejects CQEs observed after replay/reset or after a newer epoch reused
// the same slot record.
inline bool TransitionSlot(
    PrefetchSlotRecord& slot,
    uint32_t generation,
    uint32_t epoch,
    PrefetchSlotState expected,
    PrefetchSlotState next) {
    if (slot.generation != generation || slot.epoch != epoch ||
        slot.state != static_cast<uint32_t>(expected) ||
        !IsLegalTransition(expected, next)) {
        return false;
    }
    slot.state = static_cast<uint32_t>(next);
    return true;
}

// Queue poison invalidates all not-yet-consumable slots in this generation.
// Already-consumable cache entries remain valid; stale generations are ignored.
inline uint32_t FailInFlightSlots(
    PrefetchSlotRecord* slots,
    uint32_t count,
    uint32_t generation) {
    if (!slots) {
        return 0;
    }
    uint32_t failed = 0;
    for (uint32_t i = 0; i < count; ++i) {
        auto& slot = slots[i];
        if (slot.generation != generation) {
            continue;
        }
        const auto state = static_cast<PrefetchSlotState>(slot.state);
        if (IsLegalTransition(state, PrefetchSlotState::Failed)) {
            slot.state = static_cast<uint32_t>(PrefetchSlotState::Failed);
            ++failed;
        }
    }
    return failed;
}

}  // namespace prefetch_model
}  // namespace lifetchv2
