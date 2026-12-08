#pragma once

// Host-only policy oracle for the LIFetchV2 Prefetch integration.
// Device code must implement the same contract with bounded GM/UB storage;
// this file deliberately contains no CANN or runtime dependencies.

#include <stddef.h>
#include <stdint.h>
#include <vector>

#include "prefetch_contract.h"
#include "prefetch_policy.h"

namespace lifetchv2 {
namespace prefetch_model {

using BudgetInput = lifetchv2::prefetch_policy::BudgetInput;
using BudgetResult = lifetchv2::prefetch_policy::BudgetResult;
using lifetchv2::prefetch_policy::ComputeBudget;

struct CandidateUnionResult {
    bool valid;
    uint32_t count;
    uint32_t invalidCount;
    uint32_t duplicateCount;
    uint32_t residentHitCount;
    uint32_t mappedSlotHitCount;
    uint32_t reservedCount;
    uint32_t truncatedCount;
    bool scanLimited;
};

// Stable rank-major candidate union. The caller supplies the existing token map,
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
    uint32_t* output,
    uint32_t scanLimit = UINT32_MAX,
    uint32_t rankStart = 0) {
    CandidateUnionResult result{false, 0, 0, 0, 0, 0, 0, 0, false};
    const uint32_t requiredWords = (history + 31U) / 32U;
    if (!queryCandidates || !queryCounts || !tokenToSlot || !seenBitmap ||
        (!output && capacity) || queryCount > 4 || resident > slotCapacity ||
        rankStart > queryStride ||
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
    uint32_t maxCount = 0;
    for (uint32_t q = 0; q < queryCount; ++q) {
        if (queryCounts[q] > maxCount) maxCount = queryCounts[q];
    }
    const bool boundedScan = scanLimit < capacity;
    bool stopScan = false;
    for (uint32_t rank = rankStart; rank < maxCount && !stopScan; ++rank) {
        for (uint32_t q = 0; q < queryCount; ++q) {
            if (rank >= queryCounts[q]) continue;
            if (boundedScan && result.count >= scanLimit) {
                result.scanLimited = true;
                stopScan = true;
                break;
            }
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

// Host-side model of Q-parallel Candidate Build. Each Query classifies its
// own ranks independently inside a bounded window. The merge phase then
// consumes those records in the original rank-major (rank, Query) order.
//
// The classification phase is deliberately side-effect free: global
// deduplication and all externally visible counters are updated only by the
// rank-major merge. This preserves the serial oracle's first-occurrence and
// scanLimit semantics even when a window is classified in parallel.
enum class CandidateClassKind : uint8_t {
    InvalidToken = 0,
    InvalidMapping = 1,
    Resident = 2,
    MappedSlot = 3,
    Reserved = 4,
    Cold = 5,
};

struct CandidateClassRecord {
    uint32_t token;
    CandidateClassKind kind;
};

inline CandidateUnionResult BuildColdCandidateUnionWindowed(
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
    uint32_t* output,
    uint32_t scanLimit = UINT32_MAX,
    uint32_t rankStart = 0,
    uint32_t windowSize = 256) {
    CandidateUnionResult result{false, 0, 0, 0, 0, 0, 0, 0, false};
    const uint32_t requiredWords = (history + 31U) / 32U;
    if (!queryCandidates || !queryCounts || !tokenToSlot || !seenBitmap ||
        (!output && capacity) || queryCount > 4 || resident > slotCapacity ||
        rankStart > queryStride || !windowSize || bitmapWords < requiredWords) {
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
    uint32_t maxCount = 0;
    for (uint32_t q = 0; q < queryCount; ++q) {
        if (queryCounts[q] > maxCount) maxCount = queryCounts[q];
    }

    const bool boundedScan = scanLimit < capacity;
    bool stopScan = false;
    uint32_t windowBegin = rankStart;
    while (windowBegin < maxCount && !stopScan) {
        const uint32_t remaining = maxCount - windowBegin;
        const uint32_t windowSpan = windowSize < remaining ? windowSize : remaining;
        std::vector<CandidateClassRecord> records(
            static_cast<size_t>(queryCount) * windowSpan);

        // Phase A: independent per-Query classification. No global dedup
        // state or result counters are mutated here.
        for (uint32_t q = 0; q < queryCount; ++q) {
            for (uint32_t offset = 0; offset < windowSpan; ++offset) {
                const uint32_t rank = windowBegin + offset;
                if (rank >= queryCounts[q]) continue;

                auto& record = records[static_cast<size_t>(q) * windowSpan + offset];
                const uint32_t token = queryCandidates[q * queryStride + rank];
                record.token = token;

                if (token >= history) {
                    record.kind = CandidateClassKind::InvalidToken;
                    continue;
                }

                const uint32_t mappedSlot = tokenToSlot[token];
                if (mappedSlot != UINT32_MAX) {
                    if (mappedSlot >= slotCapacity) {
                        record.kind = CandidateClassKind::InvalidMapping;
                    } else if (mappedSlot < resident) {
                        record.kind = CandidateClassKind::Resident;
                    } else {
                        // Preserve the Host Oracle contract: an existing
                        // mapping inside slotCapacity but outside the current
                        // resident prefix is not a cold candidate.
                        record.kind = CandidateClassKind::MappedSlot;
                    }
                    continue;
                }

                const uint32_t word = token >> 5;
                const uint32_t bit = uint32_t{1} << (token & 31U);
                if (reservedBitmap && (reservedBitmap[word] & bit)) {
                    record.kind = CandidateClassKind::Reserved;
                } else {
                    record.kind = CandidateClassKind::Cold;
                }
            }
        }

        // Phase B: Q0-style stable merge. The cutoff is checked before
        // consuming each active (rank, Query) record, exactly as in the
        // serial Rank-Major implementation.
        for (uint32_t offset = 0; offset < windowSpan && !stopScan; ++offset) {
            const uint32_t rank = windowBegin + offset;
            for (uint32_t q = 0; q < queryCount; ++q) {
                if (rank >= queryCounts[q]) continue;
                if (boundedScan && result.count >= scanLimit) {
                    result.scanLimited = true;
                    stopScan = true;
                    break;
                }

                const auto& record =
                    records[static_cast<size_t>(q) * windowSpan + offset];
                switch (record.kind) {
                    case CandidateClassKind::InvalidToken:
                    case CandidateClassKind::InvalidMapping:
                        ++result.invalidCount;
                        result.valid = false;
                        break;
                    case CandidateClassKind::Resident:
                        ++result.residentHitCount;
                        break;
                    case CandidateClassKind::MappedSlot:
                        ++result.mappedSlotHitCount;
                        break;
                    case CandidateClassKind::Reserved:
                        ++result.reservedCount;
                        break;
                    case CandidateClassKind::Cold: {
                        const uint32_t word = record.token >> 5;
                        const uint32_t bit = uint32_t{1} << (record.token & 31U);
                        if (seenBitmap[word] & bit) {
                            ++result.duplicateCount;
                            break;
                        }
                        seenBitmap[word] |= bit;
                        if (result.count < capacity) {
                            output[result.count++] = record.token;
                        } else {
                            ++result.truncatedCount;
                        }
                        break;
                    }
                }
            }
        }

        windowBegin += windowSpan;
    }

    // Match the serial oracle: invalid producer IDs suppress the partial
    // candidate list, while diagnostic counters remain available.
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
