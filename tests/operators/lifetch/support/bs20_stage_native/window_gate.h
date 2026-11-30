// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#if defined(__CCE_AICORE__)
#define BS20_GATE_INLINE __aicore__ inline
#else
#define BS20_GATE_INLINE inline
#endif
namespace bs20_window_gate {
enum Receipt : uint64_t {
    Disabled = 1, NotEligible, Bypass, AlreadyReady, BecameReady, BudgetReached,
};
constexpr uint32_t kMaxProbes = 16;
constexpr uint64_t kMaxTicks = 4096;

// Observe one already-issued CQE without advancing its queue's consumer.
template<class Access, class Clock>
BS20_GATE_INLINE Receipt ObserveLatest(Access& access, Clock& clock, uint64_t sequence, uint32_t depth) {
    if (depth < 2) return Bypass;
    const uint32_t slot = uint32_t(sequence % depth);
    const uint32_t oldOwner = (sequence / depth) & 1U;
    const uint64_t begin = clock.Now();
    for (uint32_t i = 0; i < kMaxProbes; ++i) {
        const uint32_t status = access.Read(slot);
        if (((status >> 2) & 1U) != oldOwner) {
            if (status >> 16) return Bypass;  // The real CQ consumer reports errors.
            return i == 0 ? AlreadyReady : BecameReady;
        }
        if (clock.Now() - begin >= kMaxTicks) break;
    }
    return BudgetReached;
}

#if defined(__CCE_AICORE__)
struct Clock {
    __aicore__ inline uint64_t Now() { return GetSystemCycle(); }
};

__aicore__ inline Receipt ObserveRow(__gm__ rotating::Context* ctx, uint32_t rowId) {
    if (ctx->shape.rounds != 4) return Bypass;
    auto row = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows) + rowId;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row), 128);
    const auto counts = reinterpret_cast<__gm__ volatile uint32_t*>(row->epochCount);
    if (!counts[3]) return Bypass;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(row->epochOrder), 4 * sizeof(uint32_t));
    const auto orders = reinterpret_cast<__gm__ volatile uint32_t*>(row->epochOrder);
    const uint32_t last = orders[3];
    if (!last) return Bypass;
    for (uint32_t w = 0; w < 3; ++w) {
        if (counts[w] && (!orders[w] || orders[w] >= last)) return Bypass;
    }
    const uint32_t nonempty = 1U + (counts[0] != 0) + (counts[1] != 0) + (counts[2] != 0);
    auto pending = reinterpret_cast<__gm__ volatile uint32_t*>(&row->pending);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->pending), sizeof(row->pending));
    if (*pending != nonempty) return Bypass;
    auto args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args) + 2 * rowId;
    auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
    auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    auto cursor = reinterpret_cast<__gm__ volatile uint64_t*>(&queue->cq_consumer_index);
    const uint64_t begin = *cursor;
    const uint64_t depth = entity->cq_depth;
    if (depth <= nonempty || depth > UINT32_MAX || begin > UINT64_MAX - nonempty ||
        queue->last_error || queue->poisoned) return Bypass;
    CqAccess access{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
                    reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue};
    Clock clock;
    const auto observed = ObserveLatest(access, clock, begin + nonempty - 1U, uint32_t(depth));
    // The original drain owns this queue. Discard evidence if it moved concurrently.
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&row->pending), sizeof(row->pending));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    if (*cursor != begin || *pending != nonempty || queue->last_error || queue->poisoned) return Bypass;
    return observed;
}

__aicore__ inline void BeforePost(__gm__ terminal_runtime::Binding* runtime, __gm__ rotating::Context* ctx,
                                  uint32_t row, uint32_t q, bool safe, uint32_t batches) {
    auto control = reinterpret_cast<__gm__ uint64_t*>(runtime->reserved[7]);
    if (!control) return;
    Receipt receipt = Disabled;
    if (control[0]) {
        receipt = NotEligible;
        // Q1 and Q2 always issue immediately. A short or empty Q also takes the normal path.
        if (safe && q >= 2 && batches >= 2) receipt = ObserveRow(ctx, row);
    }
    auto line = control + uint64_t(1 + row * 4 + q) * 16;
    *line = receipt;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), sizeof(*line));
}
#endif
}
#undef BS20_GATE_INLINE
