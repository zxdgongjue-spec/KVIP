// SPDX-License-Identifier: Apache-2.0
// Keep all deferred Final entries in a pure-AIV TU. Legacy CANN derives the
// launch metadata for every entry in a TU from its first task-type marker.
#define KVIP_URMA_WINDOW_LI 1
#define KVIP_LARGE_BATCH_LI 1
#include "large_batch_li.h"
#include "indexer/large_li_inputs.h"

#if defined(__CCE_AICORE__)
#include "indexer/large_window_receipts.h"

namespace {
template<uint32_t Queries>
__aicore__ inline void FinishDeferredRow(const Inputs& input, GM_ADDR scratch, uint32_t row, uint32_t first, uint32_t block) {
    constexpr uint32_t rowQueries = large_window::kQueries;
    const uint32_t epoch = input.shape.rounds - 1;
    const bool trace = input.Trace();
    // Every row's two score producers and optional suffix producers have
    // returned before this launch. All policies use that same cut.
    auto progress = reinterpret_cast<__gm__ uint32_t*>(input.ctx->progress) + (row * rowQueries + first) * 32;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(progress), 128);
    const uint32_t ready = *reinterpret_cast<__gm__ volatile uint32_t*>(progress);
    TPipe pipe;
    Indexer op;
    input.Init(op, pipe, row, false);
    auto& vec = op.vectorService;
    vec.AllocEventID();
    vec.template AdvanceLargeWindowQueries<Queries>(row, epoch, ready, first);
    if (trace) {
        auto result = large_window::Entry(scratch, row, first);
        result->calls = vec.incrementalCalls_;
        result->scanned = vec.incrementalScanned_;
        result->candidates = vec.incrementalCandidates_;
    }
    const uint32_t launchBlocks = GetBlockNum();
    const uint32_t launchSubBlocks = GetSubBlockNum();
    for (uint32_t q = first; q < first + Queries; ++q) {
        auto receipt = large_window::Entry(scratch, row, q);
        receipt->queriesPerWorker = Queries;
        receipt->logicalBlockPlusOne = block + 1;
        receipt->launchBlockCount = launchBlocks;
        receipt->launchSubBlockCount = launchSubBlocks;
        if (q) large_window::Publish(scratch, row, q, 1);
    }
    if (!first) {
        for (uint32_t q = Queries; q < rowQueries; q += Queries) {
            large_window::Wait(scratch, row, q);
        }
        if (trace) {
            uint32_t calls = vec.incrementalCalls_;
            uint32_t scanned = vec.incrementalScanned_;
            uint32_t candidates = vec.incrementalCandidates_;
            for (uint32_t q = Queries; q < rowQueries; q += Queries) {
                const auto result = large_window::Entry(scratch, row, q);
                calls += result->calls;
                scanned += result->scanned;
                candidates += result->candidates;
            }
            auto event = reinterpret_cast<__gm__ rotating::Event*>(input.ctx->events) +
                epoch * input.shape.serviceLanes + row;
            auto stamp = reinterpret_cast<__gm__ uint64_t*>(event->pad);
            stamp[3] = GetSystemCycle();
            stamp[4] = uint64_t(calls) | (uint64_t(scanned) << 16) | (uint64_t(candidates) << 40);
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(event), 128);
        }
        vec.PostLargeWindowRow(row, epoch);
        large_window::Publish(scratch, row, 0, 1);
    }
    vec.FreeEventID();
    pipe.Destroy();
}

template<uint32_t Queries>
__aicore__ inline void FinishDeferredWindow(GM_ADDR bindings, GM_ADDR terminal) {
    Inputs input(bindings, terminal);
    const GM_ADDR scratch = DeferredWindowScratch(terminal);
    if (!scratch) return;
    constexpr uint32_t lanes = large_window::kQueries / Queries;
    constexpr uint32_t teams = large_window::kAivs / lanes;
    const uint32_t block = GetBlockIdx();
    if (block >= large_window::kAivs) return;
    const uint32_t first = (block % lanes) * Queries;
    for (uint32_t row = block / lanes; row < input.shape.batch; row += teams) {
        FinishDeferredRow<Queries>(input, scratch, row, first, block);
    }
}

} // namespace
#endif

extern "C" __global__ __aicore__ void v9_li_large_final_q1(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { FinishDeferredWindow<1>(bindings, terminal); }
#endif
}

extern "C" __global__ __aicore__ void v9_li_large_final_pair_dense(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { FinishDeferredWindow<2>(bindings, terminal); }
#endif
}

extern "C" __global__ __aicore__ void v9_li_large_final_q4(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { FinishDeferredWindow<4>(bindings, terminal); }
#endif
}
