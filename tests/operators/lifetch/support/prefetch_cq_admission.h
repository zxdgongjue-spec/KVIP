// SPDX-License-Identifier: Apache-2.0
#pragma once
// Natural four-window build. The owner of the current row is the sole
// producer during this window. Only the terminal consumes its prefetch CQ.
using namespace rotating; // staged_fetch_worker.h also declares global helpers.
#include "staged_fetch_worker.h"
#define READY_PREFIX_INLINE __aicore__ inline
#include "credit_ready_prefix.h"
#undef READY_PREFIX_INLINE

namespace prefetch_credit {
template<class LocalRow>
__aicore__ inline uint32_t Available(__gm__ rotating::Context* ctx, LocalRow state, uint32_t row,
        uint32_t window, uint32_t requests, uint32_t pending, uint32_t limit,
        uint32_t available, uint32_t nominations) {
    // These four unused epochSuppressed slots travel in the ordinary row DMA.
    // epochCount and the first four epochSuppressed slots retain their native ABI.
    constexpr uint32_t kReceiptBase = offsetof(rotating::Row, epochSuppressed) / sizeof(uint32_t) + 4;
    state.SetValue(kReceiptBase + window, 0U);
    const uint32_t possible = nominations < available ? nominations : available;
    if (!possible || requests + possible <= limit) return available;
    // The ordinary pending count and consumer cursor remain intact. Each earlier
    // nonempty row window published one signalled CQE covering its whole list.
    const auto& args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args)[row*2];
    auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args.channel_entity);
    auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args.queue_state);
    if (!entity || !queue || window > 3 || pending > window || !pending) {
        state.SetValue(11, state.GetValue(11) | kvaf_device::kInvalidArgs);
        return 0;
    }
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    if (!queue->initialized || queue->magic != kvaf_device::kQueueMagic || queue->poisoned ||
            queue->last_error || entity->magic != kvaf_device::kEntityMagic ||
            entity->version != kvaf_device::kEntityVersion || !entity->cq_va ||
            entity->cqe_size < kvaf_device::kCqeProbeBytes) {
        state.SetValue(11, state.GetValue(11) | kvaf_device::kInvalidArgs);
        return 0;
    }
    CqAccess cq{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
                reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue};
    const auto prefix = ready_prefix::Scan(cq, queue->cq_consumer_index, pending, entity->cq_depth);
    if (prefix.status != ready_prefix::Ok) {
        state.SetValue(11, state.GetValue(11) | (prefix.status == ready_prefix::ErrorCqe
                ? kvaf_device::kCqError : kvaf_device::kInvalidArgs));
        return 0;
    }
    uint32_t completed = 0, nonempty = 0;
    for (uint32_t w=0; w<window; ++w) {
        uint32_t n = state.GetValue(16 + w);
        if (n) {
            if (nonempty < prefix.ready) completed += n;
            ++nonempty;
        }
    }
    if (nonempty != pending || completed > requests) {
        state.SetValue(11, state.GetValue(11) | kvaf_device::kInvalidArgs);
        return 0;
    }
    state.SetValue(kReceiptBase + window, (prefix.probes << 8) | prefix.ready);
    uint32_t outstanding = requests - completed;
    uint32_t free = outstanding < limit ? limit - outstanding : 0;
    return free < available ? free : available;
}
}
