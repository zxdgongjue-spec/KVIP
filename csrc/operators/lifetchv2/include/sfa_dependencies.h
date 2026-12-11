#pragma once

#include "score_bindings.h"

#ifdef KVIP_GLM53_FUSED
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_functions.h"
#endif

namespace lifetchv2 {

constexpr uint32_t kSfaQueries = 4;
constexpr uint32_t kSfaDependencyFailed = UINT32_MAX;

// Separate cache lines for row publications, Fetch cursors and per-Q traces.
// Each Q trace holds wait-start, score-to-SFA handoff, and output writeback
// per AIV so the host can distinguish the two vector halves.
constexpr uint32_t kSfaTraceWordsPerVector = 16;

#ifdef KVIP_GLM53_FUSED
constexpr uint32_t kSfaUnclaimed = UINT32_MAX;
constexpr uint32_t kSfaExhausted = UINT32_MAX - 1;
constexpr uint32_t kSfaClaimFailed = UINT32_MAX - 2;
constexpr uint32_t kSfaClaimsWord = 16;
constexpr uint32_t kSfaClaimMask = (1U << kSfaQueries) - 1;

// A warp checks the request rows in parallel. Only the first ready
// candidate in scan order updates its claim word.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void ClaimSfaQuery(
    __gm__ uint32_t* state, __ubuf__ uint32_t* result,
    uint32_t first, uint32_t rows, uint32_t fetchLanes) {
    const uint32_t lane = AscendC::Simt::GetThreadIdx();
    uint32_t row = first + lane;
    if (row >= rows) row -= rows;
    auto line = state + row * kPostLineWords;
    auto claims = line + kSfaClaimsWord;
    uint32_t mask = lane < rows ? asc_ldcg(claims) : kSfaClaimMask;
    const uint32_t published = mask != kSfaClaimMask ? asc_ldcg(line) : 0;
    bool failed = published == kSfaDependencyFailed;
    bool pending = mask != kSfaClaimMask && !published;
    const uint32_t count = published && !failed ? asc_ldcg(line + 1) - 1 : 0;

    // Fetch completion cursors are shared by all rows. Read each cursor
    // once per warp and reuse it for every row's dependency check.
    if (fetchLanes && asc_ballot(count != 0)) {
        const uint32_t end = count ? published - 1 : 0;
        const uint32_t begin = end - count;
        const uint32_t endRound = end / fetchLanes;
        const uint32_t beginRound = begin / fetchLanes;
        const uint32_t endRemainder = end % fetchLanes;
        const uint32_t beginRemainder = begin % fetchLanes;
        constexpr uint32_t warpSize = 32;
        for (uint32_t firstFetch = 0; firstFetch < fetchLanes; firstFetch += warpSize) {
            const uint32_t localFetch = firstFetch + lane;
            const uint32_t cursor = localFetch < fetchLanes
                ? asc_ldcg(state + (rows + localFetch) * kPostLineWords) : 0;
            for (uint32_t fetch = firstFetch; fetch < fetchLanes && fetch - firstFetch < warpSize; ++fetch) {
                const uint32_t completed = asc_shfl(cursor, fetch - firstFetch);
                const uint32_t required = endRound + (fetch < endRemainder);
                const uint32_t previous = beginRound + (fetch < beginRemainder);
                if (required == previous) continue;
                failed |= completed == kSfaDependencyFailed;
                pending |= completed < required;
            }
        }
    }
    if (asc_ballot(failed)) {
        if (lane == 0) *result = kSfaClaimFailed;
        return;
    }
    const uint32_t waiting = asc_ballot(pending);
    uint32_t ready = asc_ballot(mask != kSfaClaimMask && !pending);
    while (ready) {
        const uint32_t winner = __ffs(int32_t(ready)) - 1;
        bool claimed = false;
        if (lane == winner) {
            while (mask != kSfaClaimMask) {
                const uint32_t q = __ffs(int32_t(~mask)) - 1;
                const uint32_t observed = asc_atomic_cas(claims, mask, mask | (1U << q));
                if (observed == mask) {
                    *result = row * kSfaQueries + q;
                    claimed = true;
                    break;
                }
                mask = observed;
            }
        }
        if (asc_ballot(claimed)) return;
        ready &= ready - 1;
    }
    if (lane == 0) *result = waiting ? kSfaUnclaimed : kSfaExhausted;
}
#endif

struct SfaHandoff {
    __gm__ uint32_t* state = nullptr;
    __gm__ uint64_t* trace = nullptr;
    uint32_t rows = 0;
    uint32_t fetchLanes = 0;
    uint32_t scoreCores = 0;
    uint32_t liCores = 0;

    __aicore__ uint32_t AssignedQuery(uint32_t core, uint32_t wave) const {
        return SfaAssignedQuery(rows * kSfaQueries, liCores, scoreCores, core, wave);
    }

    __aicore__ uint32_t Read(uint32_t line) const {
        using namespace AscendC;
        GlobalTensor<uint32_t> value;
        value.SetGlobalBuffer(state + line * kPostLineWords);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(value[0]);
        // Invalidate the hardware cache and force a fresh scalar load on
        // every poll. The compiler may otherwise keep the first value live.
        return *reinterpret_cast<volatile __gm__ uint32_t*>(state + line * kPostLineWords);
    }

    __aicore__ bool IsReady(uint32_t row) const {
        const uint32_t published = Read(row);
        if (published == kSfaDependencyFailed) trap();
        if (!published) return false;
        const uint32_t count =
            reinterpret_cast<volatile __gm__ uint32_t*>(state)[row * kPostLineWords + 1] - 1;
        if (!count) return true;
        const uint32_t end = published - 1;
        const uint32_t first = end - count;
        for (uint32_t lane = 0; lane < fetchLanes; ++lane) {
            if (FetchLaneCoversRow(first, end, fetchLanes, lane, 0)) continue;
            const uint32_t completed = Read(rows + lane);
            if (completed == kSfaDependencyFailed) trap();
            if (!FetchLaneCoversRow(first, end, fetchLanes, lane, completed)) return false;
        }
        return true;
    }

#ifdef KVIP_GLM53_FUSED
    __aicore__ void IssueClaim(uint32_t first, __ubuf__ uint32_t* scratch) const {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            Simt::VF_CALL<ClaimSfaQuery>(Simt::Dim3{32, 1, 1},
                state, scratch, first, rows, fetchLanes);
            SetFlag<HardEvent::V_S>(EVENT_ID7);
        }
    }

    __aicore__ uint32_t FinishClaim(__ubuf__ uint32_t* scratch) const {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            WaitFlag<HardEvent::V_S>(EVENT_ID7);
            const uint32_t query = *reinterpret_cast<volatile __ubuf__ uint32_t*>(scratch);
            if (query == kSfaClaimFailed) trap();
            return query;
        }
        return kSfaExhausted;
    }
#endif

#ifdef KVIP_GLM53_FUSED
    __aicore__ void StampReadyStart(uint32_t query) const {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            if (!trace) return;
            GlobalTensor<uint64_t> times;
            times.SetGlobalBuffer(trace + (query * 2 + GetSubBlockIdx()) * kSfaTraceWordsPerVector);
            const uint64_t start = GetSystemCycle();
            times.SetValue(0, start);
            times.SetValue(1, start);
            DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(times[0]);
        }
    }

    __aicore__ void RecordClaim(uint32_t query, uint64_t ticks, uint32_t column = 5) const {
        using namespace AscendC;
        if (!trace) return;
        GlobalTensor<uint64_t> times;
        times.SetGlobalBuffer(trace + query * 2 * kSfaTraceWordsPerVector);
        times.SetValue(column, ticks);
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(times[0]);
    }
#endif

    __aicore__ void Wait(uint32_t row) const {
        uint32_t end;
        do {
            end = Read(row);
        } while (!end);
        if (end == kSfaDependencyFailed) trap();

        const uint32_t count =
            reinterpret_cast<volatile __gm__ uint32_t*>(state)[row * kPostLineWords + 1] - 1;
        if (!count) return;
        --end;
        const uint32_t first = end - count;
        for (uint32_t lane = 0; lane < fetchLanes; ++lane) {
            if (FetchLaneCoversRow(first, end, fetchLanes, lane, 0)) continue;
            uint32_t completed;
            do {
                completed = Read(rows + lane);
                if (completed == kSfaDependencyFailed) trap();
            } while (!FetchLaneCoversRow(first, end, fetchLanes, lane, completed));
        }
    }

    __aicore__ void Stamp(uint32_t query, uint32_t phase) const {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            if (!trace) return;
            GlobalTensor<uint64_t> times;
            times.SetGlobalBuffer(trace + (query * 2 + GetSubBlockIdx()) * kSfaTraceWordsPerVector);
            times.SetValue(phase, GetSystemCycle());
            if (phase == 2) times.SetValue(4, GetBlockIdx() / kVectorsPerCube + 1);
            DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(times[0]);
        }
    }
};

}  // namespace lifetchv2
