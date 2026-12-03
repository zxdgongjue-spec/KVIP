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
constexpr uint32_t kValidCountOffset = 2;
constexpr uint32_t kAssignedCountOffset = 6;
constexpr uint32_t kLruTile = 4096;

// Adapted from LIDU's per-query classification and bitmap deduplication.
// A row's four Qs share the hit tags, miss bitmap, and compact miss list.
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void CollectLidu(
    __ubuf__ uint32_t* selected, __gm__ uint32_t* tokenToSlot,
    __ubuf__ uint8_t* hitSlots, __ubuf__ uint32_t* missTokens,
    __gm__ uint32_t* uniqueTokens, __ubuf__ uint32_t* control,
    uint32_t history, uint32_t resident) {
    for (uint32_t query = 0; query < 4; ++query) {
        const uint32_t valid = control[kValidCountOffset + query];
        const uint32_t base = query * ScoreTopK::kCount;
        for (uint32_t pos = Simt::GetThreadIdx(); pos < valid; pos += kLiduThreads) {
            const uint32_t i = base + pos;
            const uint32_t token = selected[i];
            if (token == kUnmapped) {
                continue;
            }
            if (token >= history) {
                asc_atomic_or(control + 1, static_cast<uint32_t>(LiduStatus::InvalidCandidate));
                continue;
            }
            const uint32_t slot = ResidentHit(asc_ldcg(tokenToSlot + token), resident);
            if (slot != kUnmapped) {
                selected[i] = slot;
                // Each Q selects unique tokens and the resident map is one-to-one.
                hitSlots[slot] = 1;
                continue;
            }
            selected[i] = token | kMissTokenTag;
            const uint32_t bit = 1U << (token % 32);
            auto word = missTokens + token / 32;
            if ((*word & bit) == 0 && !(asc_atomic_or(word, bit) & bit)) {
                const uint32_t ordinal = asc_atomic_add(control, 1U);
                asc_stcg(uniqueTokens + ordinal, token);
            }
        }
        asc_syncthreads();
    }
    asc_threadfence();
}

// Per-row LRU order is supplied by the caller. Mark each chosen slot in the
// same tag array as hits so repeated LRU entries cannot reserve it twice.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void AssignLiduSlots(
    __ubuf__ const uint32_t* lru, __ubuf__ uint8_t* protectedSlots,
    __gm__ uint32_t* uniqueTokens, __gm__ uint32_t* destinations,
    __gm__ uint32_t* pendingSlots, __ubuf__ uint32_t* control,
    uint32_t lruCount, uint32_t resident) {
    const uint32_t misses = control[0];
    const uint32_t lane = Simt::GetThreadIdx();
    constexpr uint32_t width = 32;
    uint32_t assigned = control[kAssignedCountOffset];
    for (uint32_t first = 0; first < lruCount && assigned < misses; first += width) {
        const uint32_t i = first + lane;
        const uint32_t slot = i < lruCount ? lru[i] : kUnmapped;
        bool available = slot < resident && !protectedSlots[slot];
        if (!asc_ballot(available)) {
            continue;
        }
        // Within this warp, keep the earliest occurrence of repeated LRU
        // slots before deriving each lane's stable compact ordinal.
        for (uint32_t earlier = 0; earlier < width; ++earlier) {
            const uint32_t previous = asc_shfl(slot, earlier);
            available &= earlier >= lane || slot != previous;
        }
        const uint32_t mask = asc_ballot(available);
        const uint32_t ordinal = assigned + __popc(mask & ((1U << lane) - 1));
        if (available && ordinal < misses) {
            protectedSlots[slot] = 1;
            asc_stcg(destinations + ordinal, slot);
            asc_stcg(pendingSlots + asc_ldcg(uniqueTokens + ordinal), slot);
        }
        asc_syncthreads();
        assigned += __popc(mask);
    }
    if (!lane) control[kAssignedCountOffset] = assigned < misses ? assigned : misses;
    asc_threadfence();
}

// The first pass already replaced hits with their final slots. Only miss
// positions need the pending map; the original selected IDs remain in HBM.
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void FillLiduOutputs(
    __ubuf__ uint32_t* selected, __gm__ uint32_t* pendingSlots, __ubuf__ uint32_t* control) {
    for (uint32_t query = 0; query < 4; ++query) {
        const uint32_t valid = control[kValidCountOffset + query];
        const uint32_t base = query * ScoreTopK::kCount;
        for (uint32_t pos = Simt::GetThreadIdx(); pos < valid; pos += kLiduThreads) {
            const uint32_t i = base + pos;
            const uint32_t entry = selected[i];
            if (entry != kUnmapped && (entry & kMissTokenTag)) {
                selected[i] = asc_ldcg(pendingSlots + (entry & ~kMissTokenTag));
            }
        }
    }
}

// Adapted from LIDU's clear/install phases. The caller runs them only
// after the queue has finished writing all of this row's KV destinations.
__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void ClearLiduVictims(
    __gm__ uint32_t* tokenToSlot, __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* destinations, uint32_t count, uint32_t history) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += kLiduThreads) {
        const uint32_t slot = asc_ldcg(destinations + i);
        const uint32_t victim = asc_ldcg(slotToToken + slot);
        if (victim < history && asc_ldcg(tokenToSlot + victim) == slot) {
            asc_stcg(tokenToSlot + victim, kUnmapped);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kLiduThreads) inline void InstallLiduSlots(
    __gm__ uint32_t* tokenToSlot, __gm__ uint32_t* slotToToken,
    __gm__ uint32_t* uniqueTokens, __gm__ uint32_t* destinations, uint32_t count) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += kLiduThreads) {
        const uint32_t token = asc_ldcg(uniqueTokens + i);
        const uint32_t slot = asc_ldcg(destinations + i);
        asc_stcg(tokenToSlot + token, slot);
        asc_stcg(slotToToken + slot, token);
    }
    asc_threadfence();
}

}  // namespace lifetchv2
