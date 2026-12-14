// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included in post_ccu. postState is reset for each replay. These bits
// live in reserved words, separate from the scalar Q status cache lines.
constexpr uint32_t kRowVote = lifetchv2::kGatherPrefixLine * kPostWords + 6;
constexpr uint32_t kGroupVote = kGatherControlLine * kPostWords + 8;
constexpr uint32_t kFailedVote = 16;
constexpr uint64_t kFinal = 1, kPrefetch = 2, kAborted = 3;

// One atomic per participant. The last newly set bit owns the next level.
// Failure travels in the same transaction, including an empty failed Q.
__simt_callee__ inline uint32_t Arrive(__gm__ uint32_t* word, uint32_t index, bool error) {
    const uint32_t bit = 1U << index, value = bit | (error ? kFailedVote : 0U);
    asc_threadfence();
    const uint32_t prior = asc_atomic_or(word, value);
    const uint32_t all = prior | value;
    return !(prior & bit) && (all & 15U) == 15U ? all : 0U;
}

__simt_callee__ inline void FastRelease(const __gm__ CcuResolveArgs* a,
    __gm__ uint64_t* ready, bool failed) {
    asc_threadfence();
    asc_stwt(ready, uint64_t{1});
    asc_threadfence();
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base + a->desc_hbm_bytes),
             failed ? kAborted : kFinal);
    asc_threadfence();
}

// Each of the sixteen AIVs calls this after its own validation and descriptor
// fence. No map changes are permitted until the separate Validated join.
// Unlike the old Q1 path, no lane waits for a chosen leader to notice it.
__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void FastCommit(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* state, __gm__ uint64_t* ready,
    uint32_t row, uint32_t q, uint32_t count, uint32_t error,
    __ubuf__ uint32_t* scratch, uint64_t start, uint64_t nextCarry, uint32_t usedPacked) {
    using namespace lifetchv2;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const uint32_t order = uint32_t(a->sequence);
    auto desc = reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base);
    auto gate = reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base + a->desc_hbm_bytes);
    if (!tid) {
        auto current = state + row * kStateWords;
        auto entry = current + kGatherPrefixLine * kPostWords;
        if (start) {
            asc_stcg(entry + 8 + 2 * q, uint32_t(start));
            asc_stcg(entry + 9 + 2 * q, uint32_t(start >> 32));
            asc_stcg(entry + 16 + q, usedPacked);
        }
        scratch[0] = 0;
        const uint32_t vote = Arrive(current + kRowVote, q, error != 0);
        if (vote) {
            const bool bad = vote & kFailedVote;
            // StripeBody checked every row cursor against that row's unique
            // count, then used that immutable snapshot for all public offsets.
            asc_stcg(entry + ExportFirst, bad ? 0U : scratch[9]);
            asc_stcg(entry + ExportCount, bad ? 0U : count);
            asc_threadfence();
            asc_stcg(entry + ExportState, uint32_t(bad ? ExportFailed : ExportReady));
            const uint32_t election = Arrive(state + kGroupVote, row, bad);
            scratch[0] = election;
            // Only the winning AIV may offer the immutable prologue. The
            // new CCU image can DMA it, but cannot issue a READ until kFinal.
            if (election == 15U) {
                // An early row knew only the first half's count. Row 3
                // published its immutable prefix before the group vote.
                const bool local = order == lifetch_stripe::stagedLocal;
                if (local && row < 2) {
                    auto last = state + 3 * kStateWords + kGatherPrefixLine * kPostWords;
                    const uint32_t total = asc_ldcg(last + ExportFirst) + asc_ldcg(last + ExportCount);
                    scratch[10] = total;
                    scratch[12] = total;
                }
                const bool relocate = local && scratch[15] > scratch[12] / kWave * kWave;
                if (!relocate && scratch[12]) {
                    asc_threadfence();
                    asc_stwt(gate, kPrefetch);
                    asc_threadfence();
                }
            }
        }
    }
    asc_syncthreads();
    if (!scratch[0]) return;
    const bool failed = scratch[0] & kFailedVote;
    const uint32_t issued = failed ? 0 : scratch[12];
    if (!failed && order == lifetch_stripe::stagedLocal && scratch[15] > issued / kWave * kWave)
        FinishLocalTail(desc, scratch[15], issued, tid);
    // No successful writer changes any header byte after kPrefetch.
    // Error paths have not offered a prologue and must scrub stale heads.
    if (failed && tid < 56) asc_stwt(desc + tid / 8 * kPrologue + tid % 8, uint64_t{0});
    if (!failed && !tid) asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->miss_count), scratch[10]);
    if (nextCarry && tid == 1) {
        auto next = reinterpret_cast<__gm__ uint64_t*>(nextCarry);
        const uint32_t cursor = order == lifetch_stripe::rotate128 ?
            lifetch_stripe::NextCursor(scratch[14], issued) : 0;
        asc_stwt(next + 1, failed ? uint64_t(UINT64_MAX) : uint64_t(cursor));
        asc_stwt(next, failed ? uint64_t(UINT64_MAX) : uint64_t(scratch[10] + scratch[11] - issued));
    }
    if (tid == 2) asc_stwt(desc + 7 * kPrologue, uint64_t(failed ? 2 : 1));
    if (tid == 3) asc_stwt(desc + 7 * kPrologue + 1, uint64_t(failed ? 0 : order));
    auto status = reinterpret_cast<__gm__ uint64_t*>(a->status_hbm);
    if (tid == 4) asc_stwt(status, uint64_t(kvaf::ccu::kCcuResolveStatusMagic));
    if (tid == 5) asc_stwt(status + 1, uint64_t(asc_ldcg(status + 1) + 1));
    if (tid == 6) asc_stwt(status + 2, uint64_t(failed ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
    if (tid == 7) asc_stwt(status + 3, uint64_t(failed ? 0 : UINT64_MAX));
    if (tid == 8) asc_stwt(status + 4, uint64_t(issued));
    if (tid == 9) asc_stwt(status + 5, failed ? uint64_t{0} :
        uint64_t(lifetch_stripe::ActiveWorkers(issued, 7, order, scratch[14], !nextCarry)));
    // Diagnostic only. The last entrant by cycle need not win the vote.
    // Avoid a serial scan of 32 GM words in the publication interval.
    if (start) {
        const uint32_t lane = tid & 15U;
        auto stamp = state + (lane / 4) * kStateWords + kGatherPrefixLine * kPostWords + 8 + 2 * (lane % 4);
        start = asc_ldcg(stamp) | (uint64_t(asc_ldcg(stamp + 1)) << 32);
        for (uint32_t step = 8; step; step >>= 1) {
            const auto lo = asc_shfl(uint32_t(start), lane ^ step);
            const auto hi = asc_shfl(uint32_t(start >> 32), lane ^ step);
            const uint64_t other = lo | (uint64_t(hi) << 32);
            if (other > start) start = other;
        }
    }
    if (tid == 10) {
        if (start) asc_stwt(ready + 1, start);
        asc_stwt(status + 6, start);
    }
    if (tid == 11 || tid == 12) asc_stwt(status + tid - 4, uint64_t{0});
    asc_threadfence();
    asc_syncthreads();
    if (!tid && !start) FastRelease(a, ready, failed);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void FastStamp(
    const __gm__ CcuResolveArgs* a, __gm__ uint64_t* ready, uint64_t finish, uint32_t vote) {
    if (AscendC::Simt::GetThreadIdx()) return;
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(a->status_hbm) + 7, finish);
    FastRelease(a, ready, vote & kFailedVote);
}
