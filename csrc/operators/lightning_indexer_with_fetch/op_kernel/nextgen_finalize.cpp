#if !V9_UBMEM && KVIP_STREAMING_LI
#define KVIP_URMA_WINDOW_LI 1
#endif
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "context.h"
#include "pipeline_types.h"
#include "nextgen_prefetch_abi.h"

struct QLITilingData {
    uint32_t bSize,tSize,gSize,s1Size,s2Size,sparseCount,usedCoreNum,blockSize,maxBlockNumPerBatch,sparseMode;
    uint32_t keyStride0=16384,keyDequantScaleStride0=128;
    uint32_t resident,splitQ,aicCount;
};
#include "indexer/indexer.h"

namespace {
using namespace AscendC;
using namespace QLICommon;
using Type=QLIType<fp8_e4m3fn_t,fp8_e4m3fn_t,int32_t,true,
    LI_LAYOUT::BSND,LI_LAYOUT::PA_BSND,bfloat16_t,float,float,uint16_t>;

__aicore__ inline void RunLiFinalize(GM_ADDR bindings, GM_ADDR prefetch_args_addr) {
    auto a=reinterpret_cast<__gm__ uint64_t*>(bindings);
    auto prefetch=reinterpret_cast<__gm__ const nextgen::NextgenPrefetchArgs*>(
        prefetch_args_addr);
#define P(i) reinterpret_cast<GM_ADDR>(a[i])
    if (!P(9) || !P(12) || !P(14) || !P(15)) return;
    auto stream_args=reinterpret_cast<__gm__ pipeline_ab::Args*>(a[15]);
    if (prefetch && (!stream_args || !stream_args->queryErrors ||
        (stream_args->queryErrors & (nextgen::kPrefetchAlignment - 1U)) != 0U)) return;
    auto shape=rotating::LoadRuntimeShape(
        reinterpret_cast<__gm__ rotating::Context*>(a[14]));
    const uint32_t query=GetBlockIdx();
    if (query>=shape.batch*4) return;
    if (prefetch && prefetch->streaming_workspace == a[15] &&
        prefetch->context == a[14]) {
        auto query_errors=reinterpret_cast<__gm__ uint32_t*>(stream_args->queryErrors);
        auto error_word=query_errors+
            uint64_t(query)*nextgen::kPrefetchQueryErrorStrideWords;
        // Clear the prior invocation's Finalize epoch before any validation or
        // classification can fail. Candidate must observe this invocation's
        // publication, never an old matching epoch left in replayed Workspace.
        error_word[nextgen::kPrefetchQueryFinalizeEpochWord]=0U;
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(error_word),128);
    }
    if (prefetch &&
        (prefetch->magic != nextgen::kPrefetchMagic ||
         prefetch->abi_version != nextgen::kPrefetchAbiVersion ||
         prefetch->struct_bytes != sizeof(nextgen::NextgenPrefetchArgs) ||
         prefetch->expected_global_epoch == 0U ||
         prefetch->finalize_bindings != reinterpret_cast<uint64_t>(bindings) ||
         prefetch->global_topk_ids != a[9] ||
         prefetch->context != a[14] ||
         prefetch->streaming_workspace != a[15] ||
         prefetch->batch != shape.batch ||
         prefetch->history != shape.history ||
         prefetch->resident != shape.resident ||
         prefetch->token_bytes != shape.tokenBytes)) return;
    if (prefetch) {
        for (uint32_t i = 0; i < 8; ++i) {
            if (!a[i]) return;
        }
    }
    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> op;
    op.runtimeShape_=shape;
    op.rotationContext_=P(14);
    op.sequenceSplit_=false;
    op.sequenceTopKOnly_=true;

    QLITilingData tiling{
        shape.batch,shape.batch*4,shape.indexHeads,4,shape.history,
        2048,shape.liCores,128,shape.history/128,0,
        16384,128,shape.resident,shape.splitQ,shape.aicCount
    };

    // Set before Init: topkOnly InitBuffers allocates streaming metadata
    // scratch and does not initialize the Cube/Score execution path.
    op.vectorService.SetStreamingWorkspace(P(15));
    op.Init(P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7),P(9),P(12),&tiling,&pipe);
    op.vectorService.SetPrefixStorage(P(13));
    op.vectorService.SetRotationContext(P(14));

    op.vectorService.AllocEventID();
    op.vectorService.FinalizeExternalTopK(query);
    op.vectorService.FreeEventID();

    // Publish a per-query Finalize completion epoch only after the existing
    // classifier, locations DMA, and event retirement have all completed.
    if (prefetch) {
        auto query_errors=reinterpret_cast<__gm__ uint32_t*>(stream_args->queryErrors);
        auto error_word=query_errors+
            uint64_t(query)*nextgen::kPrefetchQueryErrorStrideWords;
        if (error_word[0] == 0U) {
            error_word[nextgen::kPrefetchQueryFinalizeEpochWord] =
                prefetch->expected_global_epoch;
            kvaf_device::CleanCacheLines(
                reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
        }
    }
    pipe.Destroy();
#undef P
}
}
#endif

// Preserve the original one-argument Finalize ABI for the existing path.
extern "C" __global__ __aicore__ void v9_nextgen_finalize_kernel(GM_ADDR bindings) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV { RunLiFinalize(bindings, nullptr); }
#endif
}

// Opt-in Prefetch validation path carries the immutable generation descriptor.
extern "C" __global__ __aicore__ void v9_nextgen_finalize_prefetch_kernel(
    GM_ADDR bindings, GM_ADDR prefetch_args) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    if ASCEND_IS_AIV { RunLiFinalize(bindings, prefetch_args); }
#endif
}
