#if !V9_UBMEM && KVIP_STREAMING_LI
#define KVIP_URMA_WINDOW_LI 1
#endif
#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "context.h"
#include "pipeline_types.h"
#include "nextgen_stage_status.h"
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

constexpr uint32_t kFinalizeGlobalStageIncomplete = 1U << 18;
constexpr uint32_t kFinalizeUpstreamStageIncomplete = 1U << 19;
constexpr uint32_t kFinalizeVisibleLengthInvalid = 1U << 20;
constexpr uint32_t kFinalizeBitmapWordsPerQuery = 512U;

__aicore__ inline bool IsStageArrayReadyForFinalize(
    uint64_t address, uint64_t bytes, uint32_t expected_epoch) {
    if (!address || (address & 63U) != 0U ||
        bytes != nextgen::kStageStatusBytes || expected_epoch == 0U) {
        return false;
    }
    auto base = reinterpret_cast<__gm__ uint32_t*>(address);
    for (uint32_t lane = 0; lane < nextgen::kStageStatusLanes; ++lane) {
        auto status = base + lane * nextgen::kStageStatusWords;
        const uint32_t expected = ReadGmByPassDCache<uint32_t>(status);
        const uint32_t published = ReadGmByPassDCache<uint32_t>(status + 1);
        const uint32_t code = ReadGmByPassDCache<uint32_t>(status + 2);
        const uint32_t error = ReadGmByPassDCache<uint32_t>(status + 5);
        if (expected != expected_epoch || published != expected_epoch ||
            error != 0U ||
            (code != nextgen::kStageComplete && code != nextgen::kStageEmpty)) {
            return false;
        }
    }
    return true;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512)
inline void ClearEmptyQueryOutputs(
    __gm__ uint32_t* locations, __gm__ uint32_t* query_bitmap) {
    for (uint32_t i = threadIdx.x; i < nextgen::kPrefetchTopK; i += 512U) {
        asc_stcg(locations + i, UINT32_MAX);
    }
    for (uint32_t i = threadIdx.x; i < kFinalizeBitmapWordsPerQuery; i += 512U) {
        asc_stcg(query_bitmap + i, 0U);
    }
    asc_threadfence();
    asc_syncthreads();
}

__aicore__ inline bool IsGlobalStageReadyForFinalize(
    __gm__ const nextgen::NextgenPrefetchArgs* prefetch, uint32_t query,
    uint32_t visible) {
    if (!prefetch || query >= nextgen::kStageStatusLanes ||
        !prefetch->global_stage_status ||
        (prefetch->global_stage_status & 63U) != 0U ||
        prefetch->global_stage_status_bytes != nextgen::kStageStatusBytes ||
        prefetch->expected_global_epoch == 0U) {
        return false;
    }
    auto status = reinterpret_cast<__gm__ uint32_t*>(
        prefetch->global_stage_status) +
        query * nextgen::kStageStatusWords;
    const uint32_t expected = ReadGmByPassDCache<uint32_t>(status);
    const uint32_t published = ReadGmByPassDCache<uint32_t>(status + 1);
    const uint32_t code = ReadGmByPassDCache<uint32_t>(status + 2);
    const uint32_t error = ReadGmByPassDCache<uint32_t>(status + 5);
    return expected == prefetch->expected_global_epoch &&
        published == prefetch->expected_global_epoch &&
        error == 0U &&
        ((code == nextgen::kStageEmpty && visible == 0U) ||
         (code == nextgen::kStageComplete && visible != 0U));
}

__aicore__ inline void RunLiFinalize(GM_ADDR bindings, GM_ADDR prefetch_args_addr) {
    // Do not dereference a caller-provided descriptor or binding table until
    // their basic address contracts have been checked.
    if (!bindings ||
        (reinterpret_cast<uint64_t>(bindings) & (alignof(uint64_t) - 1U)) != 0U ||
        (prefetch_args_addr &&
         (reinterpret_cast<uint64_t>(prefetch_args_addr) &
          (alignof(nextgen::NextgenPrefetchArgs) - 1U)) != 0U)) {
        return;
    }
    auto a = reinterpret_cast<__gm__ uint64_t*>(bindings);
    auto prefetch = reinterpret_cast<__gm__ const nextgen::NextgenPrefetchArgs*>(
        prefetch_args_addr);
#define P(i) reinterpret_cast<GM_ADDR>(a[i])

    if (!P(9) || !P(12) || !P(14) || !P(15)) return;
    auto stream_args = reinterpret_cast<__gm__ pipeline_ab::Args*>(a[15]);

    if (prefetch) {
        // Validate the complete cross-object ownership contract before the
        // first write to queryErrors, Locations, Bitmaps, or any workspace.
        // Matching args->streaming_workspace to bindings[15] is not enough:
        // that workspace must itself belong to Context A.
        if (!stream_args ||
            (a[15] & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            prefetch->magic != nextgen::kPrefetchMagic ||
            prefetch->abi_version != nextgen::kPrefetchAbiVersion ||
            prefetch->struct_bytes != sizeof(nextgen::NextgenPrefetchArgs) ||
            prefetch->expected_global_epoch == 0U ||
            prefetch->finalize_bindings != reinterpret_cast<uint64_t>(bindings) ||
            prefetch->global_topk_ids != a[9] ||
            prefetch->context != a[14] ||
            prefetch->streaming_workspace != a[15] ||
            stream_args->context != prefetch->context ||
            stream_args->history != prefetch->history ||
            stream_args->resident != prefetch->resident ||
            !stream_args->queryErrors ||
            (stream_args->queryErrors & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            !stream_args->queryBitmaps ||
            (stream_args->queryBitmaps & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            ((stream_args->prefetchCount & 0x80000000U) &&
             (!stream_args->times ||
              (stream_args->times & (nextgen::kPrefetchAlignment - 1U)) != 0U)) ||
            prefetch->batch != 16U ||
            prefetch->history < 32768U || prefetch->history > 524288U ||
            (prefetch->history & 255U) != 0U ||
            prefetch->resident != 16384U ||
            prefetch->token_bytes == 0U ||
            prefetch->topk_row_stride != nextgen::kPrefetchTopK ||
            prefetch->topk_k != nextgen::kPrefetchTopK ||
            prefetch->prefetch_limit > nextgen::kPrefetchMaxCandidates ||
            prefetch->candidate_capacity != nextgen::kPrefetchMaxCandidates ||
            prefetch->service_blocks != prefetch->batch ||
            prefetch->wqe_bank_size != nextgen::kPrefetchWqeBankSize ||
            prefetch->workspace == 0U ||
            (prefetch->workspace & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            prefetch->workspace_bytes < sizeof(nextgen::PrefetchWorkspaceHeader) ||
            !prefetch->global_stage_status ||
            (prefetch->global_stage_status & 63U) != 0U ||
            prefetch->global_stage_status_bytes != nextgen::kStageStatusBytes ||
            !prefetch->score_stage_status ||
            (prefetch->score_stage_status & 63U) != 0U ||
            prefetch->score_stage_status_bytes != nextgen::kStageStatusBytes ||
            !prefetch->local_stage_status ||
            (prefetch->local_stage_status & 63U) != 0U ||
            prefetch->local_stage_status_bytes != nextgen::kStageStatusBytes ||
            !prefetch->visible_lengths ||
            (prefetch->visible_lengths & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            prefetch->visible_lengths_bytes != 16U * 4U * sizeof(uint32_t) ||
            (prefetch->flags & (nextgen::kPrefetchFlagValidateGlobalStatus |
                                nextgen::kPrefetchFlagValidateUpstreamStatus |
                                nextgen::kPrefetchFlagValidateVisibleLengths)) !=
                (nextgen::kPrefetchFlagValidateGlobalStatus |
                 nextgen::kPrefetchFlagValidateUpstreamStatus |
                 nextgen::kPrefetchFlagValidateVisibleLengths) ||
            (prefetch->flags & ~(nextgen::kPrefetchFlagValidateGlobalStatus |
                                 nextgen::kPrefetchFlagValidateUpstreamStatus |
                                 nextgen::kPrefetchFlagValidateVisibleLengths)) != 0U) {
            return;
        }
        for (uint32_t i = 0; i < 8; ++i) {
            if (!a[i]) return;
        }
    }

    auto shape = rotating::LoadRuntimeShape(
        reinterpret_cast<__gm__ rotating::Context*>(a[14]));
    if (prefetch &&
        (prefetch->batch != shape.batch ||
         prefetch->history != shape.history ||
         prefetch->resident != shape.resident ||
         prefetch->token_bytes != shape.tokenBytes ||
         shape.batch != 16U ||
         shape.resident != 16384U ||
         shape.history < 32768U || shape.history > 524288U ||
         (shape.history & 255U) != 0U ||
         !shape.tokenBytes)) {
        return;
    }

    if (prefetch) {
        auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a[14]);
        // FinalizeExternalTopK reads these Context-owned metadata arrays and
        // writes the following two StreamingWorkspace outputs.
        if (!ctx->locations ||
            (ctx->locations & (nextgen::kPrefetchAlignment - 1U)) != 0U ||
            !ctx->rows || !ctx->mapping || !ctx->lruSlots) {
            return;
        }
    }

    const uint32_t query = GetBlockIdx();
    if (query >= shape.batch * 4U) return;

    if (prefetch) {
        auto query_errors = reinterpret_cast<__gm__ uint32_t*>(stream_args->queryErrors);
        auto error_word = query_errors +
            uint64_t(query) * nextgen::kPrefetchQueryErrorStrideWords;

        // This is the first mutation in the Prefetch path. All descriptor,
        // Context/StreamingWorkspace ownership, geometry, and required output
        // checks above have succeeded.
        for (uint32_t i = 0; i < nextgen::kPrefetchQueryErrorStrideWords; ++i) {
            error_word[i] = 0U;
        }
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(error_word), 128);

        // Same-stream ordering does not prove upstream business success.
        // Validate every physical AIV lane from both producer stages before
        // any query consumes the logical Global TopK rows.
        if (!IsStageArrayReadyForFinalize(
                prefetch->score_stage_status,
                prefetch->score_stage_status_bytes,
                prefetch->expected_global_epoch) ||
            !IsStageArrayReadyForFinalize(
                prefetch->local_stage_status,
                prefetch->local_stage_status_bytes,
                prefetch->expected_global_epoch)) {
            error_word[0] = kFinalizeUpstreamStageIncomplete;
            kvaf_device::CleanCacheLines(
                reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
            return;
        }

        const uint32_t visible = ReadGmByPassDCache<uint32_t>(
            reinterpret_cast<__gm__ uint32_t*>(prefetch->visible_lengths) + query);
        if (visible > shape.history ||
            (visible != 0U && visible < nextgen::kPrefetchTopK)) {
            error_word[0] = kFinalizeVisibleLengthInvalid;
            kvaf_device::CleanCacheLines(
                reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
            return;
        }

        // Global Empty is valid only for a zero-visible query; Global Complete
        // is valid only for a non-empty query. Never classify stale TopK data
        // from an Empty row.
        if (!IsGlobalStageReadyForFinalize(prefetch, query, visible)) {
            error_word[0] = kFinalizeGlobalStageIncomplete;
            kvaf_device::CleanCacheLines(
                reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
            return;
        }

        if (visible == 0U) {
            auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a[14]);
            auto locations = reinterpret_cast<__gm__ uint32_t*>(ctx->locations) +
                uint64_t(query) * nextgen::kPrefetchTopK;
            auto query_bitmap = reinterpret_cast<__gm__ uint32_t*>(
                stream_args->queryBitmaps) +
                uint64_t(query) * kFinalizeBitmapWordsPerQuery;
            Simt::VF_CALL<ClearEmptyQueryOutputs>(
                Simt::Dim3{512, 1, 1}, locations, query_bitmap);
            SetFlag<HardEvent::V_S>(EVENT_ID0);
            WaitFlag<HardEvent::V_S>(EVENT_ID0);
            error_word[nextgen::kPrefetchQueryFinalizeEpochWord] =
                prefetch->expected_global_epoch;
            kvaf_device::CleanCacheLines(
                reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
            return;
        }
    }

    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> op;
    op.runtimeShape_ = shape;
    op.rotationContext_ = P(14);
    op.sequenceSplit_ = false;
    op.sequenceTopKOnly_ = true;

    QLITilingData tiling{
        shape.batch, shape.batch * 4, shape.indexHeads, 4, shape.history,
        2048, shape.liCores, 128, shape.history / 128, 0,
        16384, 128, shape.resident, shape.splitQ, shape.aicCount
    };

    // Set before Init: topkOnly InitBuffers allocates streaming metadata
    // scratch and does not initialize the Cube/Score execution path.
    op.vectorService.SetStreamingWorkspace(P(15));
    op.Init(P(0), P(1), P(2), P(3), P(4), P(5), P(6), P(7), P(9), P(12),
            &tiling, &pipe);
    op.vectorService.SetPrefixStorage(P(13));
    op.vectorService.SetRotationContext(P(14));

    op.vectorService.AllocEventID();
    op.vectorService.FinalizeExternalTopK(query);
    op.vectorService.FreeEventID();

    // Publish a per-query Finalize completion epoch only after the existing
    // classifier, locations DMA, and event retirement have all completed.
    if (prefetch) {
        auto query_errors = reinterpret_cast<__gm__ uint32_t*>(stream_args->queryErrors);
        auto error_word = query_errors +
            uint64_t(query) * nextgen::kPrefetchQueryErrorStrideWords;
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
