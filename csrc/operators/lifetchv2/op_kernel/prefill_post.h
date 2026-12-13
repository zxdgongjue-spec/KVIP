// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "post_stripe_layout.h"

// Untimed control only. The captured graph owns the workspace and columns.
// Resolve the frozen ledger once and leave the trailing gate open for replay.
namespace prefill_post {
constexpr uint32_t kLanes = 256, kCapacity = 32768;

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Build(
    const __gm__ kvaf::ccu::CcuResolveArgs* a, __ubuf__ uint32_t* failures) {
    constexpr uint32_t bytes = 656, pageBytes = 128 * bytes;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const uint32_t workers = a->worker_count == 7 ? 7U : 6U;
    const uint32_t order = lifetch_stripe::OrderBlock(a->sequence, workers, 4);
    const auto layout = lifetch_stripe::Make(workers, kCapacity);
    const uint64_t base = a->desc_hbm_base, size = a->desc_hbm_bytes;
    // SDK and mix_snapshot validate these allocations, including the trailing
    // gate. Never use a malformed workspace to report an error.
    if (!base || !a->status_hbm || ((base | size | a->status_hbm) & 63) ||
        size < 8 * layout.Body(0) || base > UINT64_MAX - size ||
        base + size > UINT64_MAX - 64 || a->status_hbm > UINT64_MAX - 128) return;
    auto desc = reinterpret_cast<__gm__ uint64_t*>(base);
    const bool validArgs = size >= 8 * layout.Body(workers) && a->wave_reads == 64 &&
        a->worker_count == workers && a->request_capacity == kCapacity &&
        !a->resolver_blocks && !a->profile_enabled && !a->pipeline_stage &&
        a->pipeline_prime_waves == 1 && !a->ready_word && order != UINT32_MAX &&
        // This control has neither the staged release nor a quota cursor.
        !lifetch_stripe::StagedOrder(order) &&
        a->token_bytes == bytes && a->tokens_per_block == 128 &&
        a->indices && a->offsets && a->output_indices && a->miss_count &&
        !((a->indices | a->offsets | a->output_indices | a->miss_count) & 3) &&
        a->address_table && !(a->address_table & 7) && a->valid_table &&
        a->output_base && a->output_bytes >= bytes && a->output_base <= UINT64_MAX - a->output_bytes &&
        a->remote_region_length >= pageBytes && a->remote_region_base <= UINT64_MAX - a->remote_region_length &&
        a->registered_remote_bytes >= a->remote_region_length &&
        a->registered_remote_base <= UINT64_MAX - a->registered_remote_bytes;
    const uint32_t total = validArgs ? asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(a->miss_count)) : 0;
    uint32_t failed = validArgs && total <= kCapacity ? UINT32_MAX : 0;
    for (uint32_t i = tid; i < total && failed == UINT32_MAX; i += kLanes) {
        const uint32_t index = asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(a->indices) + i);
        const uint32_t offset = asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(a->offsets) + i);
        const uint32_t dst = asc_ldcg(reinterpret_cast<__gm__ uint32_t*>(a->output_indices) + i);
        if (index > INT32_MAX || index >= a->table_capacity || index >= a->available_table_entries ||
            !asc_ldcg(reinterpret_cast<__gm__ uint8_t*>(a->valid_table) + index) ||
            offset >= pageBytes || offset % bytes || dst > INT32_MAX || dst >= a->output_rows ||
            uint64_t(dst) * bytes > a->output_bytes - bytes) {
            failed = i;
            break;
        }
        const uint64_t block = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(a->address_table) + index);
        const uint64_t relative = block - a->remote_region_base;
        if (!block || block < a->remote_region_base || relative > a->remote_region_length - pageBytes ||
            relative + offset > a->registered_remote_bytes - bytes) {
            failed = i;
            break;
        }
        // An aligned control receives this lease's already-cut ledger,
        // including all incoming pairs. Never trim it or forward a suffix.
        const uint32_t position = lifetch_stripe::PairIndex(i, total, order);
        const uint32_t w = layout.Worker(position), local = layout.Local(position), n = layout.Count(total, w);
        const uint32_t word = layout.Pair(w, n, local);
        asc_stwt(desc + word, a->output_base + uint64_t(dst) * bytes);
        asc_stwt(desc + word + 1, a->registered_remote_base + relative + offset);
        if (local % 64 == 0 && local / 64 < n / 64) {
            asc_stwt(desc + word + 128, uint64_t(local / 64 + 1 < n / 64));
        } else if (local / 64 == n / 64 && local % 16 == 0) {
            if (local / 16 < n / 16) {
                asc_stwt(desc + word + 32, uint64_t(local / 16 + 1 < n / 16));
            } else {
                for (uint32_t bit = 0; bit < 4; ++bit)
                    asc_stwt(desc + layout.Body(w) + layout.rem + 30 + bit, uint64_t((n >> bit) & 1));
            }
        }
    }
    failures[tid] = failed;
    asc_threadfence();
    asc_syncthreads();
    if (tid) return;
    for (uint32_t lane = 1; lane < kLanes; ++lane)
        if (failures[lane] < failed) failed = failures[lane];
    const bool ok = failed == UINT32_MAX;
    const uint32_t stage2 = workers * lifetch_stripe::prologue;
    uint64_t active = 0;
    for (uint32_t w = 0; w < workers; ++w) {
        auto header = desc + w * lifetch_stripe::prologue;
        const uint32_t n = ok ? layout.Count(total, w) : 0;
        const uint64_t body = base + 8 * layout.Body(w);
        const bool sub = n % 64 >= 16, rem = n % 16 != 0;
        asc_stwt(header, n >= 128 ? body : uint64_t{0});
        asc_stwt(header + 1, uint64_t(n >= 64));
        asc_stwt(header + 2, sub ? body + 8 * layout.sub : uint64_t{0});
        asc_stwt(header + 3, uint64_t(sub));
        asc_stwt(header + 4, rem ? body + 8 * layout.rem : uint64_t{0});
        asc_stwt(header + 5, uint64_t(rem));
        asc_stwt(header + 6, uint64_t(n));
        asc_stwt(header + 7, n ? base + 8 * stage2 : uint64_t{0});
        active += n != 0;
    }
    asc_stwt(desc + stage2, uint64_t(ok ? 1 : 2));
    if (workers == 7) asc_stwt(desc + stage2 + 1, uint64_t(ok ? order : 0));
    auto status = reinterpret_cast<__gm__ uint64_t*>(a->status_hbm);
    const uint64_t sequence = asc_ldcg(status + 1) + 1;
    asc_stwt(status, uint64_t(kvaf::ccu::kCcuResolveStatusMagic));
    asc_stwt(status + 1, sequence);
    asc_stwt(status + 2, uint64_t(ok ? kvaf::ccu::kCcuResolveOk : kvaf::ccu::kCcuResolveInternalError));
    asc_stwt(status + 3, ok ? uint64_t(UINT64_MAX) : uint64_t(failed));
    asc_stwt(status + 4, uint64_t(ok ? total : 0));
    asc_stwt(status + 5, active);
    for (uint32_t i = 6; i < 16; ++i) asc_stwt(status + i, uint64_t{0});
    asc_threadfence();
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(base + size), uint64_t{1});
    asc_threadfence();
}
}  // namespace prefill_post
