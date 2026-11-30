// SPDX-License-Identifier: Apache-2.0
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "kvaf_batch_get_device.h"
#include "context.h"
#include "terminal_runtime_abi.h"
#include "pipeline_types.h"
#define LAST_WINDOW_INLINE __aicore__ inline
#include "observe.h"

namespace last_window {
struct Reader {
    __gm__ uint8_t* cq;
    uint32_t stride;
    __aicore__ inline uint32_t Read(uint32_t slot) {
        auto address = cq + uint64_t(slot) * stride;
        kvaf_device::CleanCacheLines(address, kvaf_device::kCqeProbeBytes);
        return *reinterpret_cast<volatile __gm__ uint32_t*>(address);
    }
};

__aicore__ inline void RowGate(GM_ADDR binding, GM_ADDR control, GM_ADDR receipts, uint32_t b) {
    const uint64_t begin = GetSystemCycle();
    auto out = reinterpret_cast<__gm__ uint64_t*>(receipts) + b * 16;
    auto flag = reinterpret_cast<__gm__ uint8_t*>(control);
    kvaf_device::CleanCacheLines(flag, sizeof(uint64_t));
    const uint64_t mode = *reinterpret_cast<volatile __gm__ uint64_t*>(flag);
    uint32_t counts[4]{}, pending=0, last=0, number=0, lastOrder=0, depth=0;
    uint64_t cursor=0, sequence=0;
    Sample sample{Invalid, 0, 0, 0};
    auto terminal = reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto pipeline = reinterpret_cast<__gm__ pipeline_ab::Args*>(terminal->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(pipeline->context);
    // Same stream as LI and tail. Only this node can run on these rows here.
    if (ctx && mode <= 1 && ctx->rows && ctx->args && ctx->shape.rounds == 4 && b < ctx->shape.batch) {
        auto row = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows) + b;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->error), 4);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochCount), 4*4);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->pending), 4);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochOrder), 4*4);
        pending = row->pending;
        bool ordered = !row->error;
        for (uint32_t w=0; w<4; ++w) {
            counts[w] = row->epochCount[w];
            if (counts[w]) {
                const uint32_t order = row->epochOrder[w];
                if (order <= lastOrder) ordered=false;
                lastOrder=order;
                last=w+1;
                ++number;
            }
        }
        auto args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args) + 2*b;
        auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
        auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
        if (queue && entity && ordered && pending <= number) {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
            depth=entity->cq_depth;
            cursor=queue->cq_consumer_index;
            if (entity->magic == kvaf_device::kEntityMagic && entity->version == kvaf_device::kEntityVersion &&
                !queue->last_error && !queue->poisoned &&
                (queue->initialized ? queue->magic == kvaf_device::kQueueMagic : !number && !pending) &&
                depth >= 2 && depth > pending && entity->cq_va &&
                entity->cqe_size >= kvaf_device::kCqeProbeBytes && cursor <= UINT64_MAX-pending) {
                if (!pending) sample.status=number ? Retired : Empty;
                else {
                    sequence=cursor+pending-1;
                    Reader reader{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va),entity->cqe_size};
                    sample=Observe(reader,sequence,depth,mode != 0,10*kvaf_device::kMaxCqPolls);
                }
            }
        }
    }
    out[0]=begin;
    out[1]=GetSystemCycle();
    out[2]=mode;
    out[3]=sample.status;
    out[4]=pending;
    out[5]=last;
    out[6]=cursor;
    out[7]=sequence;
    out[8]=sample.polls;
    out[9]=sample.firstVisible;
    out[10]=sample.word;
    out[11]=depth;
    for (uint32_t w=0; w<4; ++w) out[12+w]=counts[w];
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(out), 128);
}
}
#endif

extern "C" __global__ __aicore__ void v9_last_window_ready_gate(GM_ADDR binding, GM_ADDR control, GM_ADDR receipts) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { last_window::RowGate(binding, control, receipts, AscendC::GetBlockIdx()); }
#endif
}
