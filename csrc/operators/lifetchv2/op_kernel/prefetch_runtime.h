#pragma once

#include "prefetch_contract.h"
#include "prefetch_policy.h"
#include "lidu_plan.h"
#include "urma/queue_ledger.h"

namespace lifetchv2 {

// Device-callable equivalents of the Host-only layout helpers in
// prefetch_contract.h. Keep the shared ABI header usable by ordinary C++ tests.
__aicore__ inline uint32_t PrefetchBitmapWordsDevice(uint32_t history) {
    return (history + 31U) / 32U;
}

__aicore__ inline uint32_t PrefetchStateStrideWordsDevice(uint32_t history) {
    const uint32_t words = 16U + PrefetchBitmapWordsDevice(history);
    return (words + 15U) & ~15U;
}

__aicore__ inline uint32_t PrefetchLoadU32(
    const __gm__ uint32_t* address, uint64_t index = 0) {
    return reinterpret_cast<const __gm__ volatile uint32_t*>(address)[index];
}

__aicore__ inline void PrefetchStoreU32(
    __gm__ uint32_t* address, uint64_t index, uint32_t value) {
    reinterpret_cast<__gm__ volatile uint32_t*>(address)[index] = value;
}

__aicore__ inline uint64_t PrefetchLoadU64(
    const __gm__ uint64_t* address, uint64_t index = 0) {
    return reinterpret_cast<const __gm__ volatile uint64_t*>(address)[index];
}

__aicore__ inline __gm__ PrefetchCandidateState* GetPrefetchCandidateState(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row, uint32_t history) {
    auto base = reinterpret_cast<__gm__ uint32_t*>(ext->candidateState);
    return reinterpret_cast<__gm__ PrefetchCandidateState*>(
        base + uint64_t(row) * PrefetchStateStrideWordsDevice(history));
}

__aicore__ inline __gm__ PrefetchSlotRecord* GetPrefetchSlotRecords(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row) {
    return reinterpret_cast<__gm__ PrefetchSlotRecord*>(ext->slotRecords) +
        uint64_t(row) * ext->candidateCapacity;
}

__aicore__ inline __gm__ PrefetchQueueLedgerRecord* GetPrefetchQueueRecords(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row) {
    return reinterpret_cast<__gm__ PrefetchQueueLedgerRecord*>(ext->queueLedger) +
        uint64_t(row) * ext->maxEpochs;
}

// Stable rank-major candidate export. Only the Q0 post lane calls this function,
// after all four TopK vectors have crossed the TopKReady barrier.
__aicore__ inline uint32_t BuildColdPrefetchCandidates(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t history,
    uint32_t resident,
    uint32_t topk,
    const __gm__ uint32_t* selected,
    const __gm__ uint32_t* queryLengths,
    const __gm__ uint32_t* keyLengths,
    const __gm__ uint32_t* queryEnds,
    const __gm__ uint32_t* tokenToSlot,
    const __gm__ uint32_t* pendingSlots,
    uint32_t scanLimit) {
    auto state = GetPrefetchCandidateState(ext, row, history);
    auto bitmap = reinterpret_cast<__gm__ uint32_t*>(state) + 16;
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(ext->candidateBuffer) +
        uint64_t(row) * ext->candidateCapacity;
    const uint32_t bitmapWords = PrefetchBitmapWordsDevice(history);

    for (uint32_t word = 0; word < bitmapWords; ++word) {
        PrefetchStoreU32(bitmap, word, 0);
    }

    uint32_t count = 0;
    uint32_t invalid = 0;
    uint32_t duplicates = 0;
    uint32_t residentHits = 0;
    uint32_t reservedHits = 0;
    uint32_t truncated = 0;
    const uint32_t keyLength = keyLengths[row] < history ? keyLengths[row] : history;
    const uint32_t activeQueries = queryLengths[row] < 4 ? queryLengths[row] : 4;

    uint32_t validCounts[4] = {0, 0, 0, 0};
    uint32_t maxValid = 0;
    for (uint32_t q = 0; q < 4; ++q) {
        const uint32_t visible = q < activeQueries
            ? (queryEnds ? (keyLength < queryEnds[row * 4 + q] ? keyLength : queryEnds[row * 4 + q])
                         : keyLength)
            : 0;
        validCounts[q] = visible < topk ? visible : topk;
        if (validCounts[q] > maxValid) maxValid = validCounts[q];
    }

    // Rank-major traversal preserves the exact admitted prefix. When the
    // safe queue/slot budget is smaller than candidateCapacity, stop as soon
    // as that many cold candidates have been collected instead of scanning
    // the remainder of all four TopK tails.
    const uint32_t boundedLimit = scanLimit < ext->candidateCapacity
        ? scanLimit : ext->candidateCapacity;
    const bool boundedScan = boundedLimit < ext->candidateCapacity;
    bool scanLimited = false;
    for (uint32_t rank = ext->prefetchRankStart; rank < maxValid && !scanLimited; ++rank) {
        for (uint32_t q = 0; q < 4; ++q) {
            if (rank >= validCounts[q]) continue;
            if (boundedScan && count >= boundedLimit) {
                scanLimited = true;
                break;
            }
            const uint32_t token = PrefetchLoadU32(selected, (uint64_t(row) * 4 + q) * topk + rank);
            if (token >= history) {
                ++invalid;
                continue;
            }

            const uint32_t mapped = PrefetchLoadU32(tokenToSlot, token);
            if (mapped != kUnmapped) {
                if (mapped >= resident) {
                    ++invalid;
                } else {
                    ++residentHits;
                }
                continue;
            }

            const uint32_t pending = PrefetchLoadU32(pendingSlots, token);
            if (pending != kUnmapped) {
                if (pending >= resident) {
                    ++invalid;
                } else {
                    ++reservedHits;
                }
                continue;
            }

            const uint32_t word = token >> 5;
            const uint32_t bit = uint32_t{1} << (token & 31U);
            const uint32_t seen = PrefetchLoadU32(bitmap, word);
            if (seen & bit) {
                ++duplicates;
                continue;
            }
            PrefetchStoreU32(bitmap, word, seen | bit);
            if (count < ext->candidateCapacity) {
                PrefetchStoreU32(candidates, count++, token);
            } else {
                ++truncated;
            }
        }
    }

    state->candidateCount = count;
    state->invalidCount = invalid;
    state->duplicateCount = duplicates;
    state->truncatedCount = truncated;
    state->bitmapWords = bitmapWords;
    // Each query contributes at most TopK=2048 entries, so reservedHits
    // fits in 15 bits and bit 31 remains available for scanLimited.
    state->flags = (residentHits & 0xffffU) | ((reservedHits & 0x7fffU) << 16) |
        (scanLimited ? kPrefetchScanLimitedFlag : 0U);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    if (count) {
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(candidates), uint64_t(count) * sizeof(uint32_t));
    }
    return invalid ? 0 : count;
}

enum class PrefetchCandidateClassKind : uint32_t {
    Inactive = 0,
    InvalidToken = 1,
    InvalidMapping = 2,
    Resident = 3,
    Reserved = 4,
    Cold = 5,
};

__aicore__ inline __gm__ uint32_t* GetPrefetchClassScratchRow(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row) {
    return reinterpret_cast<__gm__ uint32_t*>(ext->candidateClassScratch) +
        uint64_t(row) * kPrefetchClassScratchRowWords;
}

__aicore__ inline uint32_t PrefetchQueryValidCount(
    const __gm__ uint32_t* queryLengths,
    const __gm__ uint32_t* keyLengths,
    const __gm__ uint32_t* queryEnds,
    uint32_t row,
    uint32_t query,
    uint32_t history,
    uint32_t topk) {
    const uint32_t activeQueries = queryLengths[row] < kPrefetchClassScratchQueryCount
        ? queryLengths[row] : kPrefetchClassScratchQueryCount;
    if (query >= activeQueries) return 0;
    const uint32_t keyLength = keyLengths[row] < history ? keyLengths[row] : history;
    const uint32_t visible = queryEnds
        ? (keyLength < queryEnds[row * kPrefetchClassScratchQueryCount + query]
            ? keyLength : queryEnds[row * kPrefetchClassScratchQueryCount + query])
        : keyLength;
    return visible < topk ? visible : topk;
}

// Each Post Q lane classifies only its own Query slice. This phase is
// side-effect-free with respect to the shared dedup bitmap and candidate list.
__aicore__ inline void ClassifyColdPrefetchCandidateWindow(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t query,
    uint32_t rankBegin,
    uint32_t rankCount,
    uint32_t validCount,
    uint32_t history,
    uint32_t resident,
    uint32_t topk,
    const __gm__ uint32_t* selected,
    const __gm__ uint32_t* tokenToSlot,
    const __gm__ uint32_t* pendingSlots) {
    if (query >= kPrefetchClassScratchQueryCount ||
        rankCount > kPrefetchScanWindow) {
        return;
    }
    auto scratch = GetPrefetchClassScratchRow(ext, row) +
        kPrefetchClassScratchHeaderWords +
        uint64_t(query) * kPrefetchScanWindow * kPrefetchClassScratchRecordWords;
    const uint64_t selectedBase =
        (uint64_t(row) * kPrefetchClassScratchQueryCount + query) * topk;
    for (uint32_t offset = 0; offset < rankCount; ++offset) {
        const uint32_t rank = rankBegin + offset;
        uint32_t token = 0;
        uint32_t kind = static_cast<uint32_t>(PrefetchCandidateClassKind::Inactive);
        if (rank < validCount) {
            token = PrefetchLoadU32(selected, selectedBase + rank);
            if (token >= history) {
                kind = static_cast<uint32_t>(PrefetchCandidateClassKind::InvalidToken);
            } else {
                const uint32_t mapped = PrefetchLoadU32(tokenToSlot, token);
                if (mapped != kUnmapped) {
                    kind = mapped >= resident
                        ? static_cast<uint32_t>(PrefetchCandidateClassKind::InvalidMapping)
                        : static_cast<uint32_t>(PrefetchCandidateClassKind::Resident);
                } else {
                    const uint32_t pending = PrefetchLoadU32(pendingSlots, token);
                    if (pending != kUnmapped) {
                        kind = pending >= resident
                            ? static_cast<uint32_t>(PrefetchCandidateClassKind::InvalidMapping)
                            : static_cast<uint32_t>(PrefetchCandidateClassKind::Reserved);
                    } else {
                        kind = static_cast<uint32_t>(PrefetchCandidateClassKind::Cold);
                    }
                }
            }
        }
        PrefetchStoreU32(scratch, uint64_t(offset) * kPrefetchClassScratchRecordWords + kPrefetchScratchRecordTokenWord, token);
        PrefetchStoreU32(scratch, uint64_t(offset) * kPrefetchClassScratchRecordWords + kPrefetchScratchRecordClassWord, kind);
    }
    if (rankCount) {
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(scratch),
            uint64_t(rankCount) * kPrefetchClassScratchRecordWords * sizeof(uint32_t));
    }
}

// Q0 performs the stable Rank-Major merge after all four Query slices are
// visible. This is the only phase that mutates global dedup state/counters.
__aicore__ inline bool MergeColdPrefetchCandidateWindow(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t rankBegin,
    uint32_t rankCount,
    const uint32_t* validCounts,
    uint32_t history,
    uint32_t scanLimit) {
    auto state = GetPrefetchCandidateState(ext, row, history);
    auto bitmap = reinterpret_cast<__gm__ uint32_t*>(state) + 16;
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(ext->candidateBuffer) +
        uint64_t(row) * ext->candidateCapacity;
    auto rowScratch = GetPrefetchClassScratchRow(ext, row);

    uint32_t count = state->candidateCount;
    uint32_t invalid = state->invalidCount;
    uint32_t duplicates = state->duplicateCount;
    uint32_t residentHits = state->flags & 0xffffU;
    uint32_t reservedHits = (state->flags >> 16) & 0x7fffU;
    uint32_t truncated = state->truncatedCount;
    const uint32_t boundedLimit = scanLimit < ext->candidateCapacity
        ? scanLimit : ext->candidateCapacity;
    const bool boundedScan = boundedLimit < ext->candidateCapacity;
    bool stopScan = false;
    const uint32_t oldCount = count;

    for (uint32_t offset = 0; offset < rankCount && !stopScan; ++offset) {
        const uint32_t rank = rankBegin + offset;
        for (uint32_t query = 0; query < kPrefetchClassScratchQueryCount; ++query) {
            if (rank >= validCounts[query]) continue;
            if (boundedScan && count >= boundedLimit) {
                stopScan = true;
                break;
            }
            auto queryScratch = rowScratch + kPrefetchClassScratchHeaderWords +
                uint64_t(query) * kPrefetchScanWindow * kPrefetchClassScratchRecordWords;
            const uint32_t token = PrefetchLoadU32(
                queryScratch, uint64_t(offset) * kPrefetchClassScratchRecordWords + kPrefetchScratchRecordTokenWord);
            const auto kind = static_cast<PrefetchCandidateClassKind>(
                PrefetchLoadU32(
                    queryScratch, uint64_t(offset) * kPrefetchClassScratchRecordWords + kPrefetchScratchRecordClassWord));
            switch (kind) {
                case PrefetchCandidateClassKind::Inactive:
                    break;
                case PrefetchCandidateClassKind::InvalidToken:
                case PrefetchCandidateClassKind::InvalidMapping:
                    ++invalid;
                    break;
                case PrefetchCandidateClassKind::Resident:
                    ++residentHits;
                    break;
                case PrefetchCandidateClassKind::Reserved:
                    ++reservedHits;
                    break;
                case PrefetchCandidateClassKind::Cold: {
                    const uint32_t word = token >> 5;
                    const uint32_t bit = uint32_t{1} << (token & 31U);
                    const uint32_t seen = PrefetchLoadU32(bitmap, word);
                    if (seen & bit) {
                        ++duplicates;
                    } else {
                        PrefetchStoreU32(bitmap, word, seen | bit);
                        if (count < ext->candidateCapacity) {
                            PrefetchStoreU32(candidates, count++, token);
                        } else {
                            ++truncated;
                        }
                    }
                    break;
                }
            }
        }
    }

    state->candidateCount = count;
    state->invalidCount = invalid;
    state->duplicateCount = duplicates;
    state->truncatedCount = truncated;
    state->bitmapWords = PrefetchBitmapWordsDevice(history);
    state->flags = (residentHits & 0xffffU) | ((reservedHits & 0x7fffU) << 16) |
        (stopScan ? kPrefetchScanLimitedFlag : 0U);
    if (count > oldCount) {
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(candidates + oldCount),
            uint64_t(count - oldCount) * sizeof(uint32_t));
    }
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    PrefetchStoreU32(rowScratch, kPrefetchScratchStopScanWord, stopScan ? 1U : 0U);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(rowScratch),
        kPrefetchClassScratchHeaderWords * sizeof(uint32_t));
    return stopScan;
}

__aicore__ inline void ResetPrefetchCandidateScanState(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row, uint32_t history) {
    auto state = GetPrefetchCandidateState(ext, row, history);
    auto bitmap = reinterpret_cast<__gm__ uint32_t*>(state) + 16;
    const uint32_t bitmapWords = PrefetchBitmapWordsDevice(history);
    for (uint32_t word = 0; word < bitmapWords; ++word) {
        PrefetchStoreU32(bitmap, word, 0);
    }
    state->candidateCount = 0;
    state->invalidCount = 0;
    state->duplicateCount = 0;
    state->truncatedCount = 0;
    state->flags = 0;
    state->bitmapWords = bitmapWords;
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(bitmap),
        uint64_t(bitmapWords) * sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
}

// Reserve slots in the same row-wide LRU cursor used by FinalMiss. The
// authoritative tokenToSlot/slotToToken maps are deliberately not committed
// here; pendingSlots keeps these reservations invisible until CQ succeeds.
enum class PrefetchSlotReserveResult : uint32_t {
    Success = 0,
    InvalidAddress = 1,
    InsufficientSlots = 2,
};

__aicore__ inline PrefetchSlotReserveResult ReservePrefetchSlots(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t history,
    uint32_t resident,
    uint32_t slotCapacity,
    uint32_t generation,
    uint32_t epoch,
    uint32_t count,
    const __gm__ uint64_t* addresses,
    uint64_t remoteBase,
    uint64_t maxRemoteOffset,
    __gm__ uint32_t* lru,
    __gm__ uint32_t* tokenToSlot,
    __gm__ uint32_t* pendingSlots,
    __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* uniqueTokens,
    __gm__ uint32_t* destinations,
    __gm__ uint32_t* cursor,
    uint32_t& slotBase,
    uint64_t validationStartCycle,
    bool trace) {
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(ext->candidateBuffer) +
        uint64_t(row) * ext->candidateCapacity;
    auto records = GetPrefetchSlotRecords(ext, row);
    slotBase = PrefetchLoadU32(cursor);
    const bool slotRangeValid = slotBase <= slotCapacity &&
        count <= slotCapacity - slotBase;
    bool reservationValid = slotRangeValid;

    // The first slot record's reserved words carry trace-only sub-stage
    // timings. The fused address+slot validation occupies reserved[0];
    // reserved[1] is zero. Normal (untraced) execution does not write them.
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = PrefetchLoadU32(candidates, i);
        if (token >= history) {
            // Do not dereference addresses or token-indexed maps for an
            // invalid token. Candidate construction should make this rare.
            reservationValid = false;
            continue;
        }

        // Preserve the old error precedence: all remote addresses are
        // validated before a reservation/mapping failure is reported.
        const uint64_t address = PrefetchLoadU64(addresses, token);
        if (address < remoteBase || address - remoteBase > maxRemoteOffset) {
            if (trace) {
                records[0].reserved[0] =
                    uint32_t(AscendC::GetSystemCycle() - validationStartCycle);
                records[0].reserved[1] = 0;
            }
            return PrefetchSlotReserveResult::InvalidAddress;
        }

        if (!slotRangeValid) continue;

        const uint32_t physical = PrefetchLoadU32(lru, slotBase + i);
        if (physical >= resident) {
            reservationValid = false;
            continue;
        }
        if (PrefetchLoadU32(tokenToSlot, token) != kUnmapped ||
            PrefetchLoadU32(pendingSlots, token) != kUnmapped) {
            reservationValid = false;
        }

        const uint32_t victim = PrefetchLoadU32(slotToToken, physical);
        if (victim != kUnmapped &&
            (victim >= history || PrefetchLoadU32(tokenToSlot, victim) != physical)) {
            reservationValid = false;
        }
    }
    if (trace) {
        records[0].reserved[0] =
            uint32_t(AscendC::GetSystemCycle() - validationStartCycle);
        records[0].reserved[1] = 0;
    }
    if (!reservationValid) return PrefetchSlotReserveResult::InsufficientSlots;

    uint64_t traceBegin = trace ? AscendC::GetSystemCycle() : 0;
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = PrefetchLoadU32(candidates, i);
        const uint32_t physical = PrefetchLoadU32(lru, slotBase + i);
        const uint32_t victim = PrefetchLoadU32(slotToToken, physical);
        PrefetchStoreU32(pendingSlots, token, physical);
        PrefetchStoreU32(uniqueTokens, slotBase + i, token);
        PrefetchStoreU32(destinations, slotBase + i, physical);

        auto& record = records[i];
        record.token = token;
        record.physicalSlot = physical;
        record.victimToken = victim;
        record.generation = generation;
        record.epoch = epoch;
        record.state = static_cast<uint32_t>(PrefetchSlotState::Reserved);
        record.operation = static_cast<uint32_t>(PrefetchOperation::Prefetch);
        record.flags = 0;

        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(pendingSlots + token),
            sizeof(uint32_t));
    }
    if (trace) records[0].reserved[2] = uint32_t(AscendC::GetSystemCycle() - traceBegin);

    traceBegin = trace ? AscendC::GetSystemCycle() : 0;
    PrefetchStoreU32(cursor, 0, slotBase + count);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(cursor), sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(uniqueTokens + slotBase),
        uint64_t(count) * sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(destinations + slotBase),
        uint64_t(count) * sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(records),
        uint64_t(count) * sizeof(PrefetchSlotRecord));
    if (trace) {
        records[0].reserved[3] = uint32_t(AscendC::GetSystemCycle() - traceBegin);
        // The trace word is written after the bulk record clean; publish it
        // explicitly so the diagnostic host can observe the measured value.
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&records[0].reserved[3]),
            sizeof(uint32_t));
    }
    return PrefetchSlotReserveResult::Success;
}

__aicore__ inline void MarkPrefetchGroupRecords(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t batch,
    uint32_t history,
    uint32_t group,
    PrefetchLedgerState nextState) {
    for (uint32_t row = 0; row < batch; ++row) {
        auto records = GetPrefetchQueueRecords(ext, row);
        auto state = GetPrefetchCandidateState(ext, row, history);
        auto slots = GetPrefetchSlotRecords(ext, row);
        for (uint32_t epoch = 0; epoch < ext->maxEpochs; ++epoch) {
            auto& ledger = records[epoch];
            if (uint32_t(ledger.epoch >> 32) != group ||
                ledger.state != static_cast<uint32_t>(PrefetchLedgerState::Submitted)) {
                continue;
            }
            ledger.state = static_cast<uint32_t>(nextState);
            const uint32_t slotState = nextState == PrefetchLedgerState::Completed
                ? static_cast<uint32_t>(PrefetchSlotState::CqCompleted)
                : static_cast<uint32_t>(PrefetchSlotState::Failed);
            for (uint32_t i = 0; i < state->admittedCount; ++i) {
                if (slots[i].state == static_cast<uint32_t>(PrefetchSlotState::Submitted)) {
                    slots[i].state = slotState;
                }
            }
            if (nextState == PrefetchLedgerState::Completed) {
                state->completedCount = state->admittedCount;
            } else {
                state->status = static_cast<uint32_t>(LiduStatus::TransportFailure);
            }
            CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&ledger), sizeof(ledger));
            CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(slots),
                uint64_t(state->admittedCount) * sizeof(PrefetchSlotRecord));
            CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        }
    }
}

__aicore__ inline void FinalizePrefetchRow(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t history,
    uint32_t status) {
    auto state = GetPrefetchCandidateState(ext, row, history);
    auto slots = GetPrefetchSlotRecords(ext, row);
    for (uint32_t i = 0; i < state->admittedCount; ++i) {
        if (!status && slots[i].state == static_cast<uint32_t>(PrefetchSlotState::CqCompleted)) {
            slots[i].state = static_cast<uint32_t>(PrefetchSlotState::MappingCommitted);
            slots[i].state = static_cast<uint32_t>(PrefetchSlotState::Consumable);
        } else {
            slots[i].state = static_cast<uint32_t>(PrefetchSlotState::Failed);
        }
    }
    state->status = status;
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    if (state->admittedCount) {
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(slots),
            uint64_t(state->admittedCount) * sizeof(PrefetchSlotRecord));
    }
}

}  // namespace lifetchv2
