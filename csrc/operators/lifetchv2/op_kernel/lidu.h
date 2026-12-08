#pragma once

#include "lidu_plan.h"
#include "score_topk.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"

namespace lifetchv2 {
using namespace AscendC;

// Use an AIV-wide SIMT group to keep independent map loads in flight.
constexpr uint32_t kLiduThreads = 1024;
constexpr uint32_t kRowTopK = 4 * ScoreTopK::kCount;
constexpr uint32_t kMissTokenTag = 1U << 31;

// The device has no 16-bit CAS. Preserve the neighbor entry when
// different query lanes update the two halves of the same word.
__simt_callee__ __aicore__ inline void UpdateCompactSlot(__gm__ int16_t* map,
    uint32_t token, int16_t slot, bool compare, int16_t expected) {
    auto word = reinterpret_cast<__gm__ uint32_t*>(map) + token / 2;
    const uint32_t shift = (token & 1U) * 16;
    const uint32_t mask = 0xffffU << shift;
    uint32_t previous = asc_ldcg(word);
    while (!compare || ((previous & mask) >> shift) == static_cast<uint16_t>(expected)) {
        const uint32_t next = (previous & ~mask) | (uint32_t(static_cast<uint16_t>(slot)) << shift);
        const uint32_t observed = asc_atomic_cas(word, previous, next);
        if (observed == previous) return;
        previous = observed;
    }
}

// Adapted from LIDU's clear/install phases. The caller runs them only
// after the queue has finished writing all of this row's KV destinations.
template<typename Slot>
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void ClearLiduVictims(
    __gm__ Slot* tokenToSlot, __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* destinations, uint32_t count, uint32_t history, bool movingHits) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += kLiduThreads) {
        const uint32_t slot = asc_ldcg(destinations + i);
        const uint32_t victim = asc_ldcg(slotToToken + slot);
        if (victim < history && static_cast<uint32_t>(asc_ldcg(tokenToSlot + victim)) == slot) {
            if constexpr (sizeof(Slot) == 2) {
                UpdateCompactSlot(tokenToSlot, victim, -1, movingHits, slot);
            } else if (movingHits) {
                asc_atomic_cas(tokenToSlot + victim, slot, kUnmapped);
            } else {
                asc_stcg(tokenToSlot + victim, kUnmapped);
            }
        }
    }
    asc_threadfence();
}

template<typename Slot>
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void InstallLiduSlots(
    __gm__ Slot* tokenToSlot, __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* uniqueTokens, __gm__ uint32_t* destinations, uint32_t count, uint32_t resident, bool movingHits) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += kLiduThreads) {
        const uint32_t token = asc_ldcg(uniqueTokens + i);
        const uint32_t slot = asc_ldcg(destinations + i);
        if (movingHits) {
            const uint32_t oldSlot = asc_ldcg(tokenToSlot + token);
            if (oldSlot < resident && oldSlot != slot) {
                asc_atomic_cas(slotToToken + oldSlot, token, kUnmapped);
            }
        }
        if constexpr (sizeof(Slot) == 2) {
            UpdateCompactSlot(tokenToSlot, token, slot, false, 0);
        } else {
            asc_stcg(tokenToSlot + token, slot);
        }
        asc_stcg(slotToToken + slot, token);
    }
    asc_threadfence();
}

}  // namespace lifetchv2
