#pragma once

#include "prefetch_contract.h"
#include "prefetch_policy.h"
#include "lidu_plan.h"
#include "urma/queue_ledger.h"

namespace lifetchv2 {

__aicore__ inline PrefetchCandidateState* GetPrefetchCandidateState(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row, uint32_t history) {
    auto base = reinterpret_cast<__gm__ uint32_t*>(ext->candidateState);
    return reinterpret_cast<__gm__ PrefetchCandidateState*>(
        base + uint64_t(row) * PrefetchStateStrideWords(history));
}

__aicore__ inline PrefetchSlotRecord* GetPrefetchSlotRecords(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row) {
    return reinterpret_cast<__gm__ PrefetchSlotRecord*>(ext->slotRecords) +
        uint64_t(row) * ext->candidateCapacity;
}

__aicore__ inline PrefetchQueueLedgerRecord* GetPrefetchQueueRecords(
    const __gm__ PrefetchBindingsExt* ext, uint32_t row) {
    return reinterpret_cast<__gm__ PrefetchQueueLedgerRecord*>(ext->queueLedger) +
        uint64_t(row) * ext->maxEpochs;
}

// Stable Q-major candidate export. Only the Q0 post lane calls this function,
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
    const __gm__ uint32_t* pendingSlots) {
    auto state = GetPrefetchCandidateState(ext, row, history);
    auto bitmap = reinterpret_cast<__gm__ uint32_t*>(state) + 16;
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(ext->candidateBuffer) +
        uint64_t(row) * ext->candidateCapacity;
    const uint32_t bitmapWords = PrefetchBitmapWords(history);

    for (uint32_t word = 0; word < bitmapWords; ++word) {
        bitmap[word] = 0;
    }

    uint32_t count = 0;
    uint32_t invalid = 0;
    uint32_t duplicates = 0;
    uint32_t residentHits = 0;
    uint32_t reservedHits = 0;
    uint32_t truncated = 0;
    const uint32_t keyLength = keyLengths[row] < history ? keyLengths[row] : history;
    const uint32_t activeQueries = queryLengths[row] < 4 ? queryLengths[row] : 4;

    for (uint32_t q = 0; q < 4; ++q) {
        const uint32_t visible = q < activeQueries
            ? (queryEnds ? (keyLength < queryEnds[row * 4 + q] ? keyLength : queryEnds[row * 4 + q])
                         : keyLength)
            : 0;
        const uint32_t valid = visible < topk ? visible : topk;
        const uint32_t begin = ext->prefetchRankStart < valid ? ext->prefetchRankStart : valid;
        for (uint32_t rank = begin; rank < valid; ++rank) {
            const uint32_t token = asc_ldcg(selected + (uint64_t(row) * 4 + q) * topk + rank);
            if (token >= history) {
                ++invalid;
                continue;
            }

            const uint32_t mapped = asc_ldcg(tokenToSlot + uint64_t(row) * history + token);
            if (mapped != kUnmapped) {
                if (mapped >= resident) {
                    ++invalid;
                } else {
                    ++residentHits;
                }
                continue;
            }

            const uint32_t pending = asc_ldcg(pendingSlots + uint64_t(row) * history + token);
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
            const uint32_t seen = bitmap[word];
            if (seen & bit) {
                ++duplicates;
                continue;
            }
            bitmap[word] = seen | bit;
            if (count < ext->candidateCapacity) {
                candidates[count++] = token;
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
    state->flags = (residentHits & 0xffffU) | ((reservedHits & 0xffffU) << 16);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    if (count) {
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(candidates), uint64_t(count) * sizeof(uint32_t));
    }
    return invalid ? 0 : count;
}

// Reserve slots in the same row-wide LRU cursor used by FinalMiss. The
// authoritative tokenToSlot/slotToToken maps are deliberately not committed
// here; pendingSlots keeps these reservations invisible until CQ succeeds.
__aicore__ inline bool ReservePrefetchSlots(
    const __gm__ PrefetchBindingsExt* ext,
    uint32_t row,
    uint32_t history,
    uint32_t resident,
    uint32_t slotCapacity,
    uint32_t generation,
    uint32_t epoch,
    uint32_t count,
    __gm__ uint32_t* lru,
    __gm__ uint32_t* tokenToSlot,
    __gm__ uint32_t* pendingSlots,
    __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* uniqueTokens,
    __gm__ uint32_t* destinations,
    __gm__ uint32_t* cursor,
    uint32_t& slotBase) {
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(ext->candidateBuffer) +
        uint64_t(row) * ext->candidateCapacity;
    auto records = GetPrefetchSlotRecords(ext, row);
    const uint64_t mapBase = uint64_t(row) * history;
    const uint64_t rowBase = uint64_t(row) * 4 * 2048;
    slotBase = asc_ldcg(cursor);
    if (slotBase > slotCapacity || count > slotCapacity - slotBase) {
        return false;
    }

    // Validate the entire reservation before changing any pending state.
    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = asc_ldcg(candidates + i);
        const uint32_t physical = asc_ldcg(lru + slotBase + i);
        if (token >= history || physical >= resident ||
            asc_ldcg(tokenToSlot + mapBase + token) != kUnmapped ||
            asc_ldcg(pendingSlots + mapBase + token) != kUnmapped) {
            return false;
        }
        const uint32_t victim = asc_ldcg(slotToToken + uint64_t(row) * resident + physical);
        if (victim != kUnmapped &&
            (victim >= history || asc_ldcg(tokenToSlot + mapBase + victim) != physical)) {
            return false;
        }
    }

    for (uint32_t i = 0; i < count; ++i) {
        const uint32_t token = asc_ldcg(candidates + i);
        const uint32_t physical = asc_ldcg(lru + slotBase + i);
        const uint32_t victim = asc_ldcg(slotToToken + uint64_t(row) * resident + physical);
        pendingSlots[mapBase + token] = physical;
        uniqueTokens[rowBase + slotBase + i] = token;
        destinations[rowBase + slotBase + i] = physical;

        auto& record = records[i];
        record.token = token;
        record.physicalSlot = physical;
        record.victimToken = victim;
        record.generation = generation;
        record.epoch = epoch;
        record.state = static_cast<uint32_t>(PrefetchSlotState::Reserved);
        record.operation = static_cast<uint32_t>(PrefetchOperation::Prefetch);
        record.flags = 0;

        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(pendingSlots + mapBase + token),
            sizeof(uint32_t));
    }

    cursor[0] = slotBase + count;
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(cursor), sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(uniqueTokens + rowBase + slotBase),
        uint64_t(count) * sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(destinations + rowBase + slotBase),
        uint64_t(count) * sizeof(uint32_t));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(records),
        uint64_t(count) * sizeof(PrefetchSlotRecord));
    return true;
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
