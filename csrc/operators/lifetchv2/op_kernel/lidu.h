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

// Adapted from LIDU's clear/install phases. The caller runs them only
// after the queue has finished writing all of this row's KV destinations.
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void ClearLiduVictims(
    __gm__ uint32_t* tokenToSlot, __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* destinations, uint32_t count, uint32_t history, bool movingHits) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += kLiduThreads) {
        const uint32_t slot = asc_ldcg(destinations + i);
        const uint32_t victim = asc_ldcg(slotToToken + slot);
        if (victim < history && asc_ldcg(tokenToSlot + victim) == slot) {
            if (movingHits) {
                asc_atomic_cas(tokenToSlot + victim, slot, kUnmapped);
            } else {
                asc_stcg(tokenToSlot + victim, kUnmapped);
            }
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void InstallLiduSlots(
    __gm__ uint32_t* tokenToSlot, __gm__ uint32_t* slotToToken,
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
        asc_stcg(tokenToSlot + token, slot);
        asc_stcg(slotToToken + slot, token);
    }
    asc_threadfence();
}

}  // namespace lifetchv2
