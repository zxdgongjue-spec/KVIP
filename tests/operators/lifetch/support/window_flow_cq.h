// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included only by the guarded four-window LI build; every row has one Post
// owner per window and its predecessor has published its SQ and CQ state.
using namespace rotating; // staged_fetch_worker.h also exports helpers in the enclosing namespace.
#include "staged_fetch_worker.h"
#define READY_PREFIX_INLINE __aicore__ inline
#include "window_flow_ready_prefix.h"

namespace window_flow_cq {
constexpr uint32_t kReceipt = 0x51435734;

template<class LocalRow>
__aicore__ inline void AtWindow(__gm__ rotating::Context* ctx, uint32_t row, uint32_t window,
                                LocalRow state, uint32_t& pending) {
    auto trailer = reinterpret_cast<__gm__ uint64_t*>(
        reinterpret_cast<__gm__ uint8_t*>(ctx) + sizeof(rotating::Context));
    auto report = reinterpret_cast<__gm__ uint32_t*>(trailer[3]) + (row*4 + window)*16;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(report), 64);
    uint32_t enabled = report[15], prior = 0;
    for (uint32_t w=0; w<window; ++w) prior += state.GetValue(16+w) != 0;
    uint32_t initial = pending, mask = 0, tokens = 0, error = 0, probes = 0, retired = 0;
    uint64_t before = 0, after = 0;
    if (enabled > 1 || pending > prior) error = kvaf_device::kInvalidArgs;
    const auto& args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args)[row*2];
    if (enabled == 1 && window && pending && !error) {
        auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args.channel_entity);
        auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args.queue_state);
        if (!entity || !queue) error = kvaf_device::kInvalidArgs;
        else {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
            before = after = queue->cq_consumer_index;
            if (!queue->initialized || queue->magic != kvaf_device::kQueueMagic || queue->last_error ||
                queue->poisoned || queue->completed_batch_count > UINT64_MAX-pending ||
                entity->magic != kvaf_device::kEntityMagic || entity->version != kvaf_device::kEntityVersion ||
                !entity->cq_va || !entity->cq_db_va || entity->cqe_size < kvaf_device::kCqeProbeBytes) {
                error = kvaf_device::kInvalidArgs;
            } else {
                CqAccess cq{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
                            reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue};
                const auto prefix = ready_prefix::Scan(cq,before,pending,entity->cq_depth);
                probes = prefix.probes;
                if (prefix.status != ready_prefix::Ok) {
                    error = prefix.status == ready_prefix::ErrorCqe ? kvaf_device::kCqError : kvaf_device::kInvalidArgs;
                } else if (prefix.ready) {
                    retired = prefix.ready;
                    uint32_t skip = prior - pending, left = retired;
                    for (uint32_t w=0; w<window && left; ++w) {
                        const uint32_t n = state.GetValue(16+w);
                        if (n && skip) { --skip; continue; }
                        if (n) { mask |= 1U << w; tokens += n; --left; }
                    }
                    after = before + retired;
                    cq.Commit(after);
                    queue->completed_batch_count += retired;
                    // BatchPost later copies the full queue header from GM via DMA.
                    // Flush both CQ fields before it takes its SQ metadata snapshot.
                    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
                    pending -= retired;
                }
            }
        }
    }
    if (error) state.SetValue(11, state.GetValue(11) | error);
    // The tail adds this row's successful prefix to the CQEs it actually
    // retires. W4 is the last writer, including when it has no GET of its own.
    if (window == 3) {
        auto mailbox = reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args.core_status);
        mailbox->completed_batch_count = prior >= pending ? prior - pending : 0;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&mailbox->completed_batch_count),
                                     sizeof(mailbox->completed_batch_count));
    }
    report[1]=kReceipt; report[2]=initial; report[3]=pending; report[4]=retired; report[5]=probes;
    report[6]=mask; report[7]=tokens; report[8]=uint32_t(before); report[9]=uint32_t(before>>32);
    report[10]=uint32_t(after); report[11]=uint32_t(after>>32); report[12]=window;
    report[13]=error; report[14]=prior;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(report),64);
}
}
