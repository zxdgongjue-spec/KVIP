// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside namespace rotating, only in the isolated clock build.
enum FirstWaveStatus : uint64_t {
    WindowPending = 1, WindowVisible, WindowRetired, NoWindow, WindowUnknown,
};
constexpr uint32_t kWaveRetrySample = 128;

// Each active row has a separate window-prefetch CQ. Anchor the absolute cursor
// before any terminal worker may drain that CQ. A torn cursor/pending snapshot
// later cannot move the observer to a different slot or queue generation.
struct FirstWaveProbe {
    __gm__ Context* ctx{};
    __gm__ uint64_t* records{};
    __gm__ uint64_t* anchor{};  // This Q's copy, made by the row scheduler.
    uint32_t row{};

    // The scheduler writes these words with asc_stcg before publishing ready.
    // Each Q acquires its own 256-byte line before its first scalar store.
    // All consumers flushed the previous invocation at retirement.
    __aicore__ inline void Acquire() {
        if (anchor) kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(anchor),24);
    }
    __aicore__ inline void Sample(uint32_t ordinal, const __gm__ KvafExecuteBatchGetKernelArgs* final) {
        if (!records) return;
        auto out = records + 8 * ordinal;
        const uint64_t begin = GetSystemCycle();
        uint64_t status = anchor[2], pending = 0, cursor = 0, sequence = 0, raw = 0, depth = 0;
        if (status == WindowPending) {
            auto args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args) + row * 2;
            auto e = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
            auto f = reinterpret_cast<const __gm__ KvafBatchGetDirectUrmaEntity*>(final->channel_entity);
            auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
            auto state = reinterpret_cast<__gm__ Row*>(ctx->rows) + row;
            auto live = reinterpret_cast<__gm__ volatile KvafBatchGetQueueState*>(queue);
            auto left = reinterpret_cast<__gm__ volatile uint32_t*>(&state->pending);
            const uint64_t initial = anchor[0], count = anchor[1];
            status = WindowUnknown;
            if (e && f && queue && args->queue_state != final->queue_state && e->cq_va &&
                e->cq_va != f->cq_va && e->cqe_size >= 4 && e->cq_depth > count &&
                e->cq_depth <= UINT32_MAX && count && count <= 4 && initial <= UINT64_MAX - count) {
                depth = e->cq_depth;
                sequence = initial + count - 1;
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&state->pending),4);
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));
                cursor = live->cq_consumer_index;
                pending = *left;
                if (!live->last_error && !live->poisoned) {
                    if (!pending && cursor == sequence + 1) {
                        status = WindowRetired;
                    } else if (pending == count && cursor == initial) {
                        ::CqAccess access{reinterpret_cast<__gm__ uint8_t*>(e->cq_va),e->cqe_size,
                                          reinterpret_cast<__gm__ uint32_t*>(e->cq_db_va),queue};
                        raw = access.Read(uint32_t(sequence % depth));  // One read; never Commit.
                        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&state->pending),4);
                        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));
                        if (live->cq_consumer_index == cursor && *left == pending &&
                            !live->last_error && !live->poisoned) {
                            if (((raw >> 2) & 1U) == ((sequence / depth) & 1U)) status = WindowPending;
                            else if (!(raw >> 16)) status = WindowVisible;
                        }
                    }
                }
            }
        }
        out[0] = begin;
        out[1] = GetSystemCycle();
        out[2] = status;
        out[3] = pending;
        out[4] = cursor;
        out[5] = sequence;
        out[6] = raw;
        out[7] = depth;
    }
    __aicore__ inline void Flush() {
        if (records) kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(records),256);
    }
};
