// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "terminal/window_types.h"
#include "terminal/terminal_runtime_abi.h"

#if defined(__CCE_AICORE__)
namespace {
using namespace AscendC;
using namespace QLICommon;
using Type = QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true, LI_LAYOUT::BSND, LI_LAYOUT::PA_BSND, bfloat16_t,
                     float, float, uint16_t>;
using Indexer = QLIKernel::QuantLightningIndexerKernel<Type>;

struct Inputs {
    __gm__ uint64_t* ptrs;
    __gm__ rotating::Context* ctx;
    __gm__ pipeline_ab::Args* stream;
    __gm__ uint32_t* flags;
    __gm__ uint32_t* stagedMisses;
    rotating::RuntimeShape shape;
    uint32_t core, vecLane, helpers;

    __aicore__ inline Inputs(GM_ADDR bindings, GM_ADDR terminal) {
        ptrs = reinterpret_cast<__gm__ uint64_t*>(bindings);
        ctx = reinterpret_cast<__gm__ rotating::Context*>(ptrs[14]);
        auto binding = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
        stream = reinterpret_cast<__gm__ pipeline_ab::Args*>(binding->pipeline);
        flags = reinterpret_cast<__gm__ uint32_t*>(binding->reserved[2]);
        stagedMisses = reinterpret_cast<__gm__ uint32_t*>(binding->reserved[4]);
        shape = rotating::LoadRuntimeShape(ctx);
        if ASCEND_IS_AIV {
            core = GetBlockIdx() / 2;
            vecLane = GetBlockIdx() % 2;
        } else {
            core = GetBlockIdx();
            vecLane = 0;
        }
        helpers = shape.liCores - shape.batch;
    }

    __aicore__ inline GM_ADDR P(uint32_t i) const {
        return reinterpret_cast<GM_ADDR>(ptrs[i]);
    }

    __aicore__ inline uint32_t End(uint32_t row) const {
        uint32_t end = shape.history;
        if (ptrs[6]) {
            end = Min(end, reinterpret_cast<__gm__ uint32_t*>(ptrs[6])[row]);
        }
        if (ctx->queryEnds) {
            uint32_t upper = 0;
            auto q = reinterpret_cast<__gm__ uint32_t*>(ctx->queryEnds) + 4 * row;
            for (uint32_t j = 0; j < 4; ++j) {
                upper = Max(upper, q[j]);
            }
            end = Min(end, upper);
        }
        return end;
    }

    __aicore__ inline __gm__ uint32_t* Line(uint32_t row, uint32_t slot) const {
        return flags + (row * 8 + slot) * 32;
    }

    __aicore__ inline void Signal(uint32_t row, uint32_t slot, uint32_t value) const {
        auto p = Line(row, slot);
        *p = value;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p), 128);
    }

    __aicore__ inline void Wait(uint32_t row, uint32_t slot, uint32_t value) const {
        auto p = Line(row, slot);
        do {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p), 128);
        } while (*reinterpret_cast<__gm__ volatile uint32_t*>(p) < value);
    }

    __aicore__ inline void Init(Indexer& op, TPipe& pipe, uint32_t row, bool threshold) const {
        QLITilingData tiling{shape.batch,
                             shape.batch * 4,
                             shape.indexHeads,
                             4,
                             shape.history,
                             2048,
                             shape.liCores,
                             128,
                             shape.history / 128,
                             0,
                             16384,
                             128,
                             shape.resident,
                             0,
                             shape.aicCount};
        op.runtimeShape_ = shape;
        op.rotationContext_ = P(14);
        op.assignedRow_ = row;
        op.sequenceSplit_ = true;
        op.sequenceTopKOnly_ = threshold;
        if ASCEND_IS_AIV {
            op.vectorService.SetStreamingWorkspace(P(15));
        }
        op.Init(P(0), P(1), P(2), P(3), P(4), P(5), P(6), P(7), P(9), P(12), &tiling, &pipe);
        if ASCEND_IS_AIV {
            op.vectorService.SetPrefixStorage(P(13));
            op.vectorService.SetRotationContext(P(14));
        }
    }

    __aicore__ inline bool Trace() const {
        return stream->times && (stream->prefetchCount & 0x80000000U);
    }

    __aicore__ inline void Stamp(uint32_t row, uint32_t q, uint32_t slot, uint64_t value) const {
        auto times = reinterpret_cast<__gm__ uint64_t*>(stream->times) + shape.batch * 64 + (row * 4 + q) * 16;
        times[slot] = value;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(times), 128);
    }
};

__aicore__ inline GM_ADDR DeferredWindowScratch(GM_ADDR terminal) {
    return reinterpret_cast<GM_ADDR>(
        reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal)->reserved[5]);
}
} // namespace
#endif
