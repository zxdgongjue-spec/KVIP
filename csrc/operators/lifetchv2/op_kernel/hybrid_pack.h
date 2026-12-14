// SPDX-License-Identifier: Apache-2.0
#pragma once

// One rotating Fetch AIV owns this lease. PushFetchPlan has already
// published every ticket covering [first, first + count). The other AIVs
// can continue submitting their disjoint ranges and retiring completion
// queues. No WQE bank, event or Post scratch is borrowed here.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void HybridPack(
    const __gm__ kvaf::ccu::CcuResolveArgs* a, __gm__ uint64_t* ready,
    const __gm__ lifetchv2::FetchBindings* fetch, uint32_t first, uint32_t count) {
    constexpr uint32_t capacity = 4 * lifetchv2::kFetchRequestsPerRow;
    constexpr uint32_t workers = 7, order = lifetch_stripe::stagedLocal;
    constexpr uint64_t bytes = 656;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const auto layout = lifetch_stripe::Make(workers, capacity);
    const uint64_t base = a->desc_hbm_base, size = a->desc_hbm_bytes;
    // The graph binding and reset validate the gate and status addresses
    // before the fork. Never form an out-of-range descriptor on bad input.
    const bool room = size >= sizeof(uint64_t) * layout.Body(workers);
    const bool counter = a->miss_count && !(a->miss_count & 3);
    const uint32_t stride = fetch->laneStride;
    const bool valid = room && counter && a->sequence == (lifetch_stripe::orderTag | order) &&
        a->request_capacity == capacity && a->worker_count == workers && a->wave_reads == 64 &&
        a->token_bytes == bytes && a->tokens_per_block == 128 && !a->resolver_blocks &&
        !a->ready_word && !a->pipeline_stage && a->pipeline_prime_waves == 1 &&
        fetch->remote && !(fetch->remote & 7) && fetch->slots && !(fetch->slots & 3) &&
        stride && stride <= lifetchv2::kFetchOffsetMask / 4 &&
        first <= 4 * stride && count <= capacity && count <= 4 * stride - first &&
        a->output_base && a->output_base == fetch->output && a->output_bytes >= bytes &&
        a->output_base <= UINT64_MAX - a->output_bytes &&
        a->remote_region_base && a->remote_region_length >= bytes &&
        a->remote_region_base <= UINT64_MAX - a->remote_region_length &&
        a->registered_remote_base && a->registered_remote_bytes >= a->remote_region_length &&
        a->registered_remote_base <= UINT64_MAX - a->registered_remote_bytes;
    auto desc = reinterpret_cast<__gm__ uint64_t*>(base);
    // Both MIX resets clear ready[0..7]. Word 16 lives on a separate
    // line and accumulates only successful CCU issues across replays.
    auto failure = reinterpret_cast<__gm__ uint32_t*>(ready + 2);
    const uint64_t prior = !tid ? asc_ldcg(ready + 16) : 0;
    bool error = !tid && (!valid || prior > UINT64_MAX - count);
    if (valid) {
        auto remote = reinterpret_cast<__gm__ uint64_t*>(fetch->remote);
        auto slots = reinterpret_cast<__gm__ uint32_t*>(fetch->slots);
        const uint32_t full = count / lifetch_stripe::sevenWidth * lifetch_stripe::sevenWidth;
        for (uint32_t i = tid; i < count; i += 256) {
            const uint32_t ordinal = first + i;
            const uint32_t pos = (ordinal % 4) * stride + ordinal / 4;
            const uint64_t canonical = asc_ldcg(remote + pos);
            const uint32_t slot = asc_ldcg(slots + pos);
            // The FIFO stores a canonical DDR address, not the AIV or
            // CCU registration. Translate it exactly once for this lease.
            const uint64_t offset = canonical - a->remote_region_base;
            if (canonical < a->remote_region_base || offset > a->remote_region_length - bytes ||
                slot > INT32_MAX || slot >= a->output_rows || uint64_t(slot) * bytes > a->output_bytes - bytes) {
                error = true;
                break;
            }
            const uint64_t source = a->registered_remote_base + offset;
            const uint64_t target = a->output_base + uint64_t(slot) * bytes;
            if (count <= 448 && !(count & 63)) {
                // One full wave at most per active worker. The same ragged
                // permutation as PairIndex, without the remainder walk.
                const uint32_t waves = count / 64;
                const uint32_t local = i / waves, w = i % waves;
                const uint32_t word = w * post_ccu::kPrologue + 8 + 2 * local;
                asc_stwt(desc + word, target);
                asc_stwt(desc + word + 1, source);
                if (!local) asc_stwt(desc + word + 128, uint64_t{0});
            } else if (i < full) post_ccu::WriteFullStripe1(layout, desc, count, i, source, target);
            else post_ccu::WriteStripePair(layout, desc, 0, count, i, source, target, order, 0);
        }
    }
    if (error) asc_atomic_or(failure, 1U);
    asc_threadfence();
    asc_syncthreads();
    const bool failed = asc_ldcg(failure) != 0;
    const uint32_t issued = failed ? 0 : count;
    if (room && tid < 56) post_ccu::StageHeader(a, issued, 0, true, tid, order);
    constexpr uint32_t stage2 = workers * post_ccu::kPrologue;
    if (room && tid == 56) asc_stwt(desc + stage2, uint64_t(failed ? 2 : 1));
    if (room && tid == 57) asc_stwt(desc + stage2 + 1, uint64_t(failed ? 0 : order));
    if (counter && tid == 58) asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->miss_count), issued);
    if (tid == 59) asc_stwt(ready + 3, uint64_t(first));
    if (tid == 60) asc_stwt(ready + 4, uint64_t(issued));
    if (!failed && !tid) asc_stwt(ready + 16, prior + issued);
    auto status = reinterpret_cast<__gm__ uint64_t*>(a->status_hbm);
    if (tid == 64) asc_stwt(status, uint64_t(kvaf::ccu::kCcuResolveStatusMagic));
    if (tid == 65) asc_stwt(status + 1, uint64_t(asc_ldcg(status + 1) + 1));
    if (tid == 66) asc_stwt(status + 2, uint64_t(failed ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
    if (tid == 67) asc_stwt(status + 3, uint64_t(failed ? 0 : UINT64_MAX));
    if (tid == 68) asc_stwt(status + 4, uint64_t(issued));
    if (tid == 69) asc_stwt(status + 5, uint64_t(lifetch_stripe::ActiveWorkers(issued, workers, order, 0, true)));
    if (tid >= 70 && tid <= 72) asc_stwt(status + tid - 64, uint64_t{0});
    asc_threadfence();
    asc_syncthreads();
    // No prefetch token. All pairs, live headers and status are immutable
    // before the worker can observe kFinal, including a zero-read lease.
    if (!tid) post_ccu::FastRelease(a, ready, failed);
}
