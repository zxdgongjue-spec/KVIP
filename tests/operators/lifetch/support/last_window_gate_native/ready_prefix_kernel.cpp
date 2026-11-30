// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "kvaf_batch_get_device.h"
#include "context.h"
#include "pipeline_types.h"
#include "terminal_runtime_abi.h"
using namespace AscendC;
using namespace rotating;
#include "staged_fetch_worker.h"
#define READY_PREFIX_INLINE __aicore__ inline
#include "ready_prefix.h"

namespace ready_prefix {
__aicore__ inline void Row(GM_ADDR binding, GM_ADDR control, GM_ADDR receipts, uint32_t b) {
    const uint64_t begin = GetSystemCycle();
    auto out = reinterpret_cast<__gm__ uint64_t*>(receipts) + b * 24;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(control), sizeof(uint64_t));
    const uint64_t mode = *reinterpret_cast<volatile __gm__ uint64_t*>(control);
    uint32_t counts[4]{}, pending=0, depth=0, retired=0, mask=0;
    uint64_t cursor=0, complete=0, tokens=0, cursorAfter=0, completeAfter=0, pendingAfter=0;
    Prefix prefix{Invalid,0,0,{}};
    auto t = reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(t->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    if (mode <= 1 && ctx && ctx->rows && ctx->args && ctx->shape.rounds == 4 && b < ctx->shape.batch) {
        auto row = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows) + b;
        auto args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args) + 2*b;
        auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
        auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
        auto status = reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args->core_status);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->error), sizeof(row->error));
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochCount), 4*sizeof(uint32_t));
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochOrder), 4*sizeof(uint32_t));
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->pending), sizeof(row->pending));
        pending = row->pending;
        bool ordered = !row->error;
        uint32_t lastOrder=0, nonempty=0;
        for (uint32_t w=0; w<4; ++w) {
            counts[w] = row->epochCount[w];
            if (counts[w]) {
                const uint32_t order = row->epochOrder[w];
                if (order <= lastOrder) ordered=false;
                lastOrder=order;
                ++nonempty;
            }
        }
        pendingAfter=pending;
        // Exclusive owner: LI has finished; the existing Q2 consumer is on
        // the same stream in the NEXT kernel. One AIV owns this row.
        if (queue && entity && status && ordered && nonempty == pending) {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
            depth=entity->cq_depth;
            cursor=cursorAfter=queue->cq_consumer_index;
            complete=completeAfter=queue->completed_batch_count;
            if (entity->magic == kvaf_device::kEntityMagic && entity->version == kvaf_device::kEntityVersion &&
                !queue->last_error && !queue->poisoned && entity->cq_va && entity->cq_db_va &&
                entity->cqe_size >= kvaf_device::kCqeProbeBytes && complete <= UINT64_MAX-pending &&
                (queue->initialized ? queue->magic == kvaf_device::kQueueMagic : !pending)) {
                CqAccess access{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
                                reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue};
                prefix=Scan(access,cursor,pending,depth);
                // On a device-reported error, leave all entries for the
                // ordinary drain's failure-handling and quarantine path.
                if (mode && prefix.status==Ok && prefix.ready) {
                    retired=prefix.ready;
                    uint32_t left=retired;
                    for (uint32_t w=0; w<4 && left; ++w) if (counts[w]) {
                        mask |= 1U<<w;
                        tokens += counts[w];
                        --left;
                    }
                    access.Commit(cursor+retired);
                    queue->completed_batch_count=complete+retired;
                    row->pending=pending-retired;
                    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
                    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->pending), sizeof(row->pending));
                    cursorAfter=queue->cq_consumer_index;
                    completeAfter=queue->completed_batch_count;
                    pendingAfter=row->pending;
                }
            }
        }
        // Handoff belongs only to the prefetch view; the terminal consumer
        // replaces this with the complete, per-replay status after its drain.
        if (status) {
            status->completed_batch_count=retired;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&status->completed_batch_count),
                                         sizeof(status->completed_batch_count));
        }
    }
    out[0]=begin; out[1]=GetSystemCycle(); out[2]=mode; out[3]=prefix.status;
    out[4]=cursor; out[5]=cursorAfter; out[6]=pending; out[7]=pendingAfter;
    out[8]=prefix.ready; out[9]=retired; out[10]=prefix.probes; out[11]=depth;
    for (uint32_t w=0; w<4; ++w) { out[12+w]=prefix.words[w]; out[16+w]=counts[w]; }
    out[20]=tokens; out[21]=complete; out[22]=completeAfter; out[23]=mask;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(out), 24*sizeof(uint64_t));
}
}
#endif

extern "C" __global__ __aicore__ void v9_ready_prefix_gate(GM_ADDR binding, GM_ADDR control, GM_ADDR receipts) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { ready_prefix::Row(binding, control, receipts, AscendC::GetBlockIdx()); }
#endif
}
