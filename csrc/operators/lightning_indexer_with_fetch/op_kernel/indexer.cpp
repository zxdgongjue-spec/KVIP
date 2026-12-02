#if !V9_UBMEM && KVIP_STREAMING_LI
// Only the URMA LI kernel uses the shared window rank selection.
#define KVIP_URMA_WINDOW_LI 1
#define KVIP_FIXED_SCORE_SHARDS 1
#define KVIP_WINDOW_Q1 1
#endif
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "context.h"
#if !V9_UBMEM
#include "round_prepare.h"
#endif
struct QLITilingData {
    uint32_t bSize,tSize,gSize,s1Size,s2Size,sparseCount,usedCoreNum,blockSize,maxBlockNumPerBatch,sparseMode;
    uint32_t keyStride0=16384,keyDequantScaleStride0=128;
    uint32_t resident,splitQ,aicCount;
};
#if KVIP_FIXED_SCORE_SHARDS
#include "terminal/terminal_runtime_abi.h"
#endif
#include "indexer.h"
namespace {
using QLIKernel::SequenceLiPhase;

__aicore__ inline bool HasUniformLengths(const rotating::RuntimeShape& shape, GM_ADDR q, GM_ADDR k) {
    auto query = reinterpret_cast<__gm__ const uint32_t*>(q);
    auto key = reinterpret_cast<__gm__ const uint32_t*>(k);
    for (uint32_t batch = 0; batch < shape.batch; ++batch) {
        if ((query && query[batch] != 4) || (key && key[batch] != shape.history)) return false;
    }
    return true;
}

#if KVIP_FIXED_SCORE_SHARDS
template <SequenceLiPhase Phase>
__aicore__ inline void RunBalancedRow(__gm__ uint64_t* bindings, const rotating::RuntimeShape& shape,
    uint32_t row, uint32_t begin, uint32_t end, uint32_t mainTiles = 0, uint32_t recentTile = 0) {
    using namespace AscendC;
    using namespace QLICommon;
    using Type = QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true, LI_LAYOUT::BSND,
        LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t, true>;
    QLITilingData tiling{shape.batch,shape.batch*4,shape.indexHeads,4,shape.history,
        2048,shape.liCores,128,shape.history/128,0,16384,128,shape.resident,0,shape.aicCount};
    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> op;
    op.runtimeShape_ = shape;
    op.rotationContext_ = reinterpret_cast<GM_ADDR>(bindings[14]);
    op.balancedRow_ = row;
    op.sequenceSplit_ = true;
    op.sequenceTopKOnly_ = Phase == SequenceLiPhase::Threshold;
#define BALANCED_PTR(i) reinterpret_cast<GM_ADDR>(bindings[i])
    if ASCEND_IS_AIV {
        op.vectorService.SetStreamingWorkspace(BALANCED_PTR(15));
        // Balanced slices publish through their own producer line.
        op.vectorService.fixedHelper_ = true;
    }
    op.Init(BALANCED_PTR(0),BALANCED_PTR(1),BALANCED_PTR(2),BALANCED_PTR(3),BALANCED_PTR(4),BALANCED_PTR(5),BALANCED_PTR(6),BALANCED_PTR(7),BALANCED_PTR(9),BALANCED_PTR(12),&tiling,&pipe);
    if ASCEND_IS_AIV {
        op.vectorService.SetPrefixStorage(BALANCED_PTR(13));
        op.vectorService.SetRotationContext(BALANCED_PTR(14));
    }
    if constexpr (Phase == SequenceLiPhase::Threshold) {
        if ASCEND_IS_AIV {
            const uint32_t query = (GetBlockIdx() % 2) * 2;
            op.SeedBalancedTopK(row, query);
            op.SeedBalancedTopK(row, query + 1);
        }
    } else if constexpr (Phase == SequenceLiPhase::Hot) {
        if (begin < mainTiles) op.ScoreBalancedRange(row, begin, Min(end, mainTiles), false);
        if (end > mainTiles) {
            op.ScoreBalancedRange(row, recentTile + Max(begin, mainTiles) - mainTiles,
                                  recentTile + end - mainTiles, false);
        }
    } else {
        op.ScoreBalancedRange(row, begin + shape.resident / 128, end + shape.resident / 128, true);
    }
    pipe.Destroy();
#undef BALANCED_PTR
}

struct BalancedScorePlan {
    uint32_t order[32], tiles[32], hotTiles[32], recent[32];
    uint32_t total;
};

template <SequenceLiPhase Phase>
__aicore__ inline void BuildBalancedScorePlan(__gm__ uint64_t* bindings,
    const rotating::RuntimeShape& shape, BalancedScorePlan& plan) {
    using namespace AscendC;
    using namespace QLICommon;
    auto context = reinterpret_cast<__gm__ rotating::Context*>(bindings[14]);
    plan.total = 0;
    const auto ends = reinterpret_cast<__gm__ const uint32_t*>(context->queryEnds);
    const auto lengths = reinterpret_cast<__gm__ const uint32_t*>(bindings[6]);

    for (uint32_t row = 0; row < shape.batch; ++row) {
        uint32_t end = shape.history;
        if (ends) {
            uint32_t maximum = 0;
            for (uint32_t q = 0; q < 4; ++q) maximum = Max(maximum, ends[row * 4 + q]);
            end = Min(end, maximum);
        }
        if (lengths) end = Min(end, lengths[row]);
        if constexpr (Phase == SequenceLiPhase::Hot) {
            plan.hotTiles[row] = (Min(end, shape.resident) + 127) / 128;
            auto range = kvip_recent_index::Tiles(kvip_recent_index::RecentRange(context, row, end), 0, 1);
            plan.recent[row] = range.begin;
            plan.tiles[row] = plan.hotTiles[row] + range.end - range.begin;
        } else {
            plan.tiles[row] = end > shape.resident ? (end - shape.resident + 127) / 128 : 0;
            plan.hotTiles[row] = plan.recent[row] = 0;
        }
        plan.total += plan.tiles[row];
        uint32_t rank = row;
        while (rank && plan.tiles[plan.order[rank - 1]] > plan.tiles[row]) {
            plan.order[rank] = plan.order[rank - 1];
            --rank;
        }
        plan.order[rank] = row;
    }
}

template <SequenceLiPhase Phase>
__aicore__ inline void RunBalancedScore(__gm__ uint64_t* bindings, const rotating::RuntimeShape& shape) {
    uint32_t core = GetBlockIdx();
    if ASCEND_IS_AIV { core /= 2; }
    if constexpr (Phase == SequenceLiPhase::Threshold) {
        if (core < shape.batch) RunBalancedRow<Phase>(bindings, shape, core, 0, 0);
    } else {
        BalancedScorePlan plan;
        BuildBalancedScorePlan<Phase>(bindings, shape, plan);
        uint32_t start = 0;
        for (uint32_t i = 0; i < shape.batch; ++i) {
            const uint32_t row = plan.order[i];
            const uint32_t count = plan.tiles[row];
            const auto slice = rotating::BalancedRowSlice(plan.total, shape.aicCount, core, start, count);
            if (slice.Length()) RunBalancedRow<Phase>(bindings, shape, row,
                slice.begin, slice.end, plan.hotTiles[row], plan.recent[row]);
            start += count;
        }
    }
}
__aicore__ inline void PublishBalancedProgress(__gm__ uint32_t* line, uint32_t value) {
    *reinterpret_cast<__gm__ volatile uint32_t*>(line) = value;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
}

__aicore__ inline void ServiceBalancedWindow(__gm__ uint64_t* bindings,
    const rotating::RuntimeShape& shape, uint32_t epoch, __gm__ uint32_t* ready) {
    using namespace AscendC;
    using namespace QLICommon;
    using Type = QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
        LI_LAYOUT::BSND, LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t>;
    QLIKernel::QLIVector<Type> op;
    op.SetRotationContext(reinterpret_cast<GM_ADDR>(bindings[14]));
    op.SetStreamingWorkspace(reinterpret_cast<GM_ADDR>(bindings[15]));
    op.ConfigureWindowRows(shape.batch, shape.serviceLanes);
    op.SetBalancedProgress(ready);
    ConstInfo info{};
    info.gSize = info.qHeadNum = 32;
    info.kHeadNum = 1;
    info.headDim = 128;
    info.s1BaseSize = 2;
    info.mBaseSize = 64;
    info.s2BaseSize = info.kCacheBlockSize = 128;
    info.sparseCount = 2048;
    info.kSeqSize = shape.history;
    info.maxBlockNumPerBatch = shape.history / 128;
    QLITilingData tiling{};
    TPipe pipe;
    op.InitParams(info, &tiling, false);
    op.InitBuffers(&pipe, false);
    op.AllocEventID();
    op.RotateFetch(epoch, 0);
    op.FreeEventID();
    pipe.Destroy();
}

__aicore__ inline void ResetBalancedProgress(__gm__ uint64_t* bindings,
    const rotating::RuntimeShape& shape, __gm__ uint32_t* ready) {
    const uint32_t block = GetBlockIdx();
    PublishBalancedProgress(ready + block * 32, 0);
    auto rows = ready + terminal_runtime::kBalancedProducerWords;
    if (block < shape.batch) {
        BalancedScorePlan plan;
        BuildBalancedScorePlan<SequenceLiPhase::Cold>(bindings, shape, plan);
        uint32_t start = 0;
        for (uint32_t i = 0; plan.order[i] != block; ++i) start += plan.tiles[plan.order[i]];
        auto line = rows + block * terminal_runtime::kBalancedProgressWordsPerRow;
        const uint32_t tiles = plan.tiles[block];
        uint32_t first = shape.aicCount, last = shape.aicCount;
        for (uint32_t core = 0; core < shape.aicCount; ++core) {
            if (!rotating::BalancedRowSlice(plan.total, shape.aicCount, core, start, tiles).Length()) continue;
            if (first == shape.aicCount) first = core;
            last = core + 1;
        }
        line[1] = tiles;
        line[2] = first;
        line[3] = last;
        PublishBalancedProgress(line, start);
    }
    for (uint32_t query = block; query < shape.batch * 4; query += 2 * shape.aicCount) {
        auto last = rows + (query / 4) * terminal_runtime::kBalancedProgressWordsPerRow + (1 + query % 4) * 32;
        for (uint32_t producer = 0; producer < shape.aicCount; ++producer) last[producer] = 0;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(last), 128);
    }
}

__aicore__ inline void RunBalancedCold(__gm__ uint64_t* bindings,
    const rotating::RuntimeShape& shape, __gm__ uint32_t* ready) {
    BalancedScorePlan plan;
    BuildBalancedScorePlan<SequenceLiPhase::Cold>(bindings, shape, plan);
    const uint32_t block = GetBlockIdx();
    uint32_t core = block;
    if ASCEND_IS_AIV { core /= 2; }
    uint32_t start = 0, coreBegin = 0, coreTiles = 0;
    for (uint32_t i = 0; ready && i < shape.batch; ++i) {
        const uint32_t count = plan.tiles[plan.order[i]];
        auto slice = rotating::BalancedRowSlice(plan.total, shape.aicCount, core, start, count);
        if (slice.Length()) {
            if (!coreTiles) coreBegin = start + slice.begin;
            coreTiles += slice.Length();
        }
        start += count;
    }
    auto line = ready ? ready + block * 32 : nullptr;
    const uint32_t epoch = rotating::ServiceRank(shape.batch, shape.splitQ, core) / shape.serviceAics;
    const bool service = ready && epoch < shape.rounds;
    const uint32_t threshold = service ? rotating::BalancedWindowTiles(coreTiles, shape.rounds, epoch) : coreTiles;
    if ASCEND_IS_AIV {
        if (line) line[1] = coreBegin;
        if (!threshold && service) ServiceBalancedWindow(bindings, shape, epoch, ready);
    }
    start = 0;
    uint32_t done = 0;
    for (uint32_t i = 0; i < shape.batch; ++i) {
        const uint32_t row = plan.order[i], count = plan.tiles[row];
        auto slice = rotating::BalancedRowSlice(plan.total, shape.aicCount, core, start, count);
        for (uint32_t begin = slice.begin; begin < slice.end;) {
            uint32_t end = slice.end;
            if (done < threshold && threshold - done < end - begin) end = begin + threshold - done;
            RunBalancedRow<SequenceLiPhase::Cold>(bindings, shape, row, begin, end);
            done += end - begin;
            if ASCEND_IS_AIV {
                if (line) PublishBalancedProgress(line, coreBegin + done + 1);
                if (service && done == threshold) ServiceBalancedWindow(bindings, shape, epoch, ready);
            }
            begin = end;
        }
        start += count;
    }
}

#endif

template <SequenceLiPhase Phase>
__aicore__ inline void RunLi(GM_ADDR bindings
#if KVIP_FIXED_SCORE_SHARDS
                             , GM_ADDR terminal = nullptr
#endif
) {
    using namespace AscendC; using namespace QLICommon;
    auto a=reinterpret_cast<__gm__ uint64_t*>(bindings);
#define P(i) reinterpret_cast<GM_ADDR>(a[i])
    auto shape = rotating::LoadRuntimeShape(reinterpret_cast<__gm__ rotating::Context*>(a[14]));
#if KVIP_FIXED_SCORE_SHARDS
    if constexpr (Phase != SequenceLiPhase::Final) {
        if (terminal && rotating::UseBalancedScore(shape)) {
            auto args = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
            auto ready = shape.rounds ? reinterpret_cast<__gm__ uint32_t*>(args->reserved[3]) : nullptr;
            if constexpr (Phase == SequenceLiPhase::Cold) {
                RunBalancedCold(a, shape, ready);
            } else {
                if constexpr (Phase == SequenceLiPhase::Hot) {
                    if ASCEND_IS_AIV { if (ready) ResetBalancedProgress(a, shape, ready); }
                }
                RunBalancedScore<Phase>(a, shape);
            }
            return;
        }
    }
#endif
    bool splitSequence = rotating::UseSequenceSplit(shape) && HasUniformLengths(shape, P(5), P(6));
    bool staged = splitSequence;
#if KVIP_FIXED_SCORE_SHARDS
    staged |= rotating::UseSingleShardStages(shape);
#endif
    if constexpr (Phase != SequenceLiPhase::Hot) {
        if (!staged) return;
    }
#if KVIP_FIXED_SCORE_SHARDS
    uint32_t physical = GetBlockIdx();
    if ASCEND_IS_AIV { physical /= 2; }
    auto args = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
    auto ready = args && splitSequence ? reinterpret_cast<__gm__ uint32_t*>(args->reserved[3]) : nullptr;
    if (!ready && physical >= shape.liCores) return;
    auto windowQ1 = ready && shape.rounds > 1 && shape.batch <= 2 * shape.serviceLanes
        ? reinterpret_cast<GM_ADDR>(args->reserved[5]) : nullptr;
    if constexpr (Phase == SequenceLiPhase::Hot) {
        if ASCEND_IS_AIV {
            if (ready) {
                const uint32_t block = GetBlockIdx();
                const uint32_t lanes = 2 * fixed_score_reassign::ColdGroups(shape);
                for (uint32_t lane = block; lane < lanes; lane += 2 * GetBlockNum()) {
                    auto line = ready + lane * 32;
                    *line = 0;
                    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
                }
                fixed_window_q1::Reset(windowQ1, shape.batch, block);
            }
        }
    }
#endif
    TPipe pipe;
    using Type=QLIType<fp8_e4m3fn_t,fp8_e4m3fn_t,int32_t,true,LI_LAYOUT::BSND,LI_LAYOUT::PA_BSND,
        bfloat16_t,float,float,uint16_t>;
    QLIKernel::QuantLightningIndexerKernel<Type> op;
    op.runtimeShape_ = shape;
#if KVIP_FIXED_SCORE_SHARDS
    op.fixedReady_ = ready;
    if constexpr (Phase == SequenceLiPhase::Hot) {
        op.tuneHotScore_ = staged;
        if ASCEND_IS_AIV { op.vectorService.tuneHotScore_ = op.tuneHotScore_; }
    }
    if constexpr (Phase == SequenceLiPhase::Cold) {
        if ASCEND_IS_AIV {
            op.vectorService.batchWindowMasks_ = staged;
            if (staged && shape.rounds > 1) {
                op.vectorService.ConfigureWindowRows(shape.batch, shape.serviceLanes);
            }
        }
    }
#endif
#if !V9_UBMEM
    op.rotationContext_ = P(14);
#endif
    op.sequenceSplit_ = staged;
    op.sequenceTopKOnly_ = Phase == SequenceLiPhase::Threshold || Phase == SequenceLiPhase::Final;
    QLITilingData tiling{shape.batch,shape.batch*4,shape.indexHeads,4,shape.history,
        2048,shape.liCores,128,shape.history/128,0,16384,128,shape.resident,
        staged ? 0U : shape.splitQ,shape.aicCount};
    if ASCEND_IS_AIV { op.vectorService.SetStreamingWorkspace(P(15)); }
    op.Init(P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7),P(9),P(12),&tiling,&pipe);
    if ASCEND_IS_AIV {
        op.vectorService.SetPrefixStorage(P(13));
        op.vectorService.SetRotationContext(P(14));
#if KVIP_WINDOW_Q1
        op.vectorService.windowQ1_ = splitSequence ? windowQ1 : nullptr;
#endif
    }
    if constexpr (Phase == SequenceLiPhase::Hot) {
        if (staged) op.template ProcessSequenceSplit<Phase>();
        else op.Process();
    } else {
        op.template ProcessSequenceSplit<Phase>();
    }
    pipe.Destroy();
#undef P
}
}
#endif

extern "C" __global__ __aicore__ void v9_li_kernel(GM_ADDR bindings
#if KVIP_FIXED_SCORE_SHARDS
    , GM_ADDR terminal
#endif
) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunLi<SequenceLiPhase::Hot>(bindings
#if KVIP_FIXED_SCORE_SHARDS
        , terminal
#endif
    );
#endif
}

extern "C" __global__ __aicore__ void v9_li_kernel_1(GM_ADDR bindings
#if KVIP_FIXED_SCORE_SHARDS
    , GM_ADDR terminal
#endif
) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV {
        RunLi<SequenceLiPhase::Threshold>(bindings
#if KVIP_FIXED_SCORE_SHARDS
            , terminal
#endif
        );
    }
#endif
}

extern "C" __global__ __aicore__ void v9_li_kernel_2(GM_ADDR bindings
#if KVIP_FIXED_SCORE_SHARDS
    , GM_ADDR terminal
#endif
) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunLi<SequenceLiPhase::Cold>(bindings
#if KVIP_FIXED_SCORE_SHARDS
        , terminal
#endif
    );
#endif
}

extern "C" __global__ __aicore__ void v9_li_kernel_3(GM_ADDR bindings) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV { RunLi<SequenceLiPhase::Final>(bindings); }
#endif
}
