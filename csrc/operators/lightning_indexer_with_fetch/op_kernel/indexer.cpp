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
    bool splitSequence = rotating::UseSequenceSplit(shape) && HasUniformLengths(shape, P(5), P(6));
    if constexpr (Phase != SequenceLiPhase::Hot) {
        if (!splitSequence) return;
    }
#if KVIP_FIXED_SCORE_SHARDS
    uint32_t physical = GetBlockIdx();
    if ASCEND_IS_AIV { physical /= 2; }
    auto args = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
    auto ready = args && splitSequence ? reinterpret_cast<__gm__ uint32_t*>(args->reserved[3]) : nullptr;
    if (!ready && physical >= shape.liCores) return;
    auto windowQ1 = ready && shape.rounds > 1 ? reinterpret_cast<GM_ADDR>(args->reserved[5]) : nullptr;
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
    if constexpr (Phase == SequenceLiPhase::Cold) {
        if (args && args->reserved[6] &&
            (reinterpret_cast<__gm__ pipeline_ab::Args*>(args->pipeline)->prefetchCount & 0x80000000U))
            op.coldTrace_ = reinterpret_cast<__gm__ uint64_t*>(args->reserved[6]);
    }
    op.vectorService.fixedHelper_ = ready && physical >= shape.liCores;
#endif
#if !V9_UBMEM
    op.rotationContext_ = P(14);
#endif
    op.sequenceSplit_ = splitSequence;
    op.sequenceTopKOnly_ = Phase == SequenceLiPhase::Threshold || Phase == SequenceLiPhase::Final;
    QLITilingData tiling{shape.batch,shape.batch*4,shape.indexHeads,4,shape.history,
        2048,shape.liCores,128,shape.history/128,0,16384,128,shape.resident,
        splitSequence ? 0U : shape.splitQ,shape.aicCount};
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
        if (splitSequence) op.template ProcessSequenceSplit<Phase>();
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

extern "C" __global__ __aicore__ void v9_li_kernel_1(GM_ADDR bindings) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV { RunLi<SequenceLiPhase::Threshold>(bindings); }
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
