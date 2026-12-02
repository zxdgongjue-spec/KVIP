#include "kernel_operator.h"
#include "context.h"
#include "nextgen_stage_status.h"
#include "nextgen_prefetch_abi.h"
#include "kvaf_batch_get_device.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_warp_functions.h"
#include "simt_api/device_functions.h"

#if defined(__CCE_AICORE__)

#include "pipeline_types.h"

namespace nextgen {
using namespace AscendC;

constexpr uint32_t kCandidateThreads = 512;
constexpr uint32_t kCandidateInvalidToken = 1U << 0;
constexpr uint32_t kCandidateFinalizeError = 1U << 16;
constexpr uint32_t kCandidateFinalizeIncomplete = 1U << 17;
constexpr uint32_t kCandidateGlobalStageIncomplete = 1U << 18;
constexpr uint32_t kCandidateUpstreamStageIncomplete = 1U << 19;
constexpr uint32_t kCandidateVisibleLengthInvalid = 1U << 20;
constexpr uint32_t kCandidateTokenBeyondVisible = 1U << 1;

__simt_vf__ __aicore__ LAUNCH_BOUND(kCandidateThreads)
inline void ClearCandidateBitmap(__gm__ uint32_t* bitmap, uint32_t words) {
    for (uint32_t i = threadIdx.x; i < words; i += kCandidateThreads) {
        asc_stcg(bitmap + i, 0U);
    }
    asc_threadfence();
    asc_syncthreads();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kCandidateThreads)
inline void InitializeCandidateState(__gm__ PrefetchRequestState* state,
                                     uint32_t generation) {
    if (threadIdx.x == 0) {
        asc_stcg(&state->generation, generation);
        asc_stcg(&state->phase, kPrefetchPhaseEmpty);
        asc_stcg(&state->error, 0U);
        asc_stcg(&state->candidate_count, 0U);
        asc_stcg(&state->accepted_count, 0U);
        asc_stcg(&state->submitted_wqes, 0U);
        asc_stcg(&state->submitted_batches, 0U);
        asc_stcg(&state->completed_batches, 0U);
        for (uint32_t i = 0; i < 8U; ++i) {
            asc_stcg(&state->reserved[i], 0U);
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

// One TopK row is unique by construction. Queries are processed in order, so
// the request Bitmap removes cross-query duplicates while the prefix scan
// preserves rank order inside each query.
__simt_vf__ __aicore__ LAUNCH_BOUND(kCandidateThreads)
inline void CompactPrefetchQuery(
    __gm__ const uint32_t* topk_ids,
    __gm__ const uint32_t* classified_locations,
    __gm__ uint32_t* bitmap,
    __gm__ uint32_t* candidate_ids,
    __gm__ PrefetchRequestState* state,
    uint32_t history,
    uint32_t visible,
    uint32_t output_base,
    uint32_t budget) {
    const uint32_t tid = threadIdx.x;
    const uint32_t warp = tid / 32U;
    const uint32_t lane = tid % 32U;
    uint32_t selected = 0U;
    // CANN 9.2.1's asc_ldcg load intrinsic is not const-qualified.
    // The casts satisfy its signature only; these TopK/Locations inputs remain read-only.
    uint32_t tokens[4] = {UINT32_MAX, UINT32_MAX, UINT32_MAX, UINT32_MAX};
    for (uint32_t j = 0; j < 4; ++j) {
        const uint32_t rank = tid * 4U + j;
        const uint32_t token = asc_ldcg(
            const_cast<__gm__ uint32_t*>(topk_ids + rank));
        const uint32_t location = asc_ldcg(
            const_cast<__gm__ uint32_t*>(classified_locations + rank));
        tokens[j] = token;
        if (token == UINT32_MAX) {
            continue;
        }
        if (token >= history) {
            asc_atomic_or(&state->error, kCandidateInvalidToken);
            continue;
        }
        if (token >= visible) {
            asc_atomic_or(&state->error, kCandidateTokenBeyondVisible);
            continue;
        }
        if (location != UINT32_MAX) {
            continue;
        }

        const uint32_t bit = 1U << (token & 31U);
        const uint32_t previous = asc_atomic_or(bitmap + (token >> 5U), bit);
        if ((previous & bit) == 0U) {
            selected |= 1U << j;
        }
    }

    const uint32_t own = __popc(selected);
    uint32_t inclusive = own;
    for (uint32_t distance = 1; distance < 32; distance <<= 1) {
        const uint32_t previous = asc_shfl_up(inclusive, distance);
        if (lane >= distance) {
            inclusive += previous;
        }
    }
    if (lane == 31U) {
        asc_stcg(state->prefix_scratch + warp, inclusive);
    }
    asc_syncthreads();

    if (warp == 0U) {
        uint32_t prefix = lane < 16U ? asc_ldcg(state->prefix_scratch + lane) : 0U;
        for (uint32_t distance = 1; distance < 16; distance <<= 1) {
            const uint32_t previous = asc_shfl_up(prefix, distance);
            if (lane >= distance) {
                prefix += previous;
            }
        }
        if (lane < 16U) {
            asc_stcg(state->prefix_scratch + lane, prefix);
        }
    }
    asc_syncthreads();

    const uint32_t total = asc_ldcg(state->prefix_scratch + 15U);
    uint32_t output = inclusive - own;
    if (warp != 0U) {
        output += asc_ldcg(state->prefix_scratch + warp - 1U);
    }

    for (uint32_t j = 0; j < 4; ++j) {
        if ((selected & (1U << j)) == 0U) {
            continue;
        }
        const uint32_t destination = output_base + output++;
        if (destination < budget) {
            asc_stcg(candidate_ids + destination, tokens[j]);
        }
    }

    if (tid == 0U) {
        const uint32_t admitted = total < (budget - output_base)
            ? total : (budget - output_base);
        asc_stcg(&state->candidate_count, output_base + admitted);

    }
    asc_threadfence();
    asc_syncthreads();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kCandidateThreads)
inline void SetCandidateError(__gm__ PrefetchRequestState* state,
                              uint32_t error) {
    if (threadIdx.x == 0U) {
        asc_stcg(&state->error, error);
    }
    asc_threadfence();
    asc_syncthreads();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(kCandidateThreads)
inline void FinishCandidateState(__gm__ PrefetchRequestState* state) {
    if (threadIdx.x == 0U) {
        const uint32_t error = asc_ldcg(&state->error);
        if (error != 0U) {
            asc_stcg(&state->candidate_count, 0U);
            asc_stcg(&state->phase, kPrefetchPhaseFailed);
        } else {
            asc_stcg(&state->phase, kPrefetchPhaseFiltered);
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

__aicore__ inline bool ValidateCandidateArgs(
    __gm__ const NextgenPrefetchArgs* args,
    __gm__ const rotating::Context* ctx,
    __gm__ const PrefetchWorkspaceHeader* header,
    __gm__ const pipeline_ab::Args* stream_args,
    GM_ADDR expected_finalize_bindings,
    uint32_t block) {
    if (!args || !ctx || !header || !stream_args || !expected_finalize_bindings ||
        (reinterpret_cast<uint64_t>(expected_finalize_bindings) &
            (alignof(uint64_t) - 1U)) != 0U ||
        !args->finalize_bindings ||
        (args->workspace & (kPrefetchAlignment - 1U)) != 0U ||
        (args->global_topk_ids & (kPrefetchAlignment - 1U)) != 0U ||
        (args->streaming_workspace & (kPrefetchAlignment - 1U)) != 0U ||
        (args->finalize_bindings & (alignof(uint64_t) - 1U)) != 0U ||
        args->finalize_bindings != reinterpret_cast<uint64_t>(expected_finalize_bindings)) {
        return false;
    }
    auto finalize_bindings =
        reinterpret_cast<__gm__ const uint64_t*>(expected_finalize_bindings);
    for (uint32_t i = 0; i < 8; ++i) {
        if (!finalize_bindings[i]) return false;
    }
    if (!finalize_bindings[9] || !finalize_bindings[12] ||
        finalize_bindings[9] != args->global_topk_ids ||
        finalize_bindings[14] != args->context ||
        finalize_bindings[15] != args->streaming_workspace) return false;
    if (args->magic != kPrefetchMagic ||
        args->abi_version != kPrefetchAbiVersion ||
        args->struct_bytes != sizeof(NextgenPrefetchArgs) ||
        args->batch != 16U || args->service_blocks != args->batch ||
        args->history < 32768U || args->history > 524288U ||
        (args->history & 255U) != 0U ||
        args->resident != 16384U ||
        args->topk_row_stride != kPrefetchTopK ||
        args->topk_k != kPrefetchTopK ||
        args->candidate_capacity != kPrefetchMaxCandidates ||
        args->prefetch_limit > args->candidate_capacity ||
        args->wqe_bank_size != kPrefetchWqeBankSize ||
        args->expected_global_epoch == 0U ||
        (args->flags & (kPrefetchFlagValidateGlobalStatus |
                        kPrefetchFlagValidateUpstreamStatus |
                        kPrefetchFlagValidateVisibleLengths)) !=
            (kPrefetchFlagValidateGlobalStatus |
             kPrefetchFlagValidateUpstreamStatus |
             kPrefetchFlagValidateVisibleLengths) ||
        (args->flags & ~(kPrefetchFlagValidateGlobalStatus |
                         kPrefetchFlagValidateUpstreamStatus |
                         kPrefetchFlagValidateVisibleLengths)) != 0U ||
        args->workspace_bytes < sizeof(PrefetchWorkspaceHeader) ||
        !args->global_stage_status ||
        (args->global_stage_status & 63U) != 0U ||
        args->global_stage_status_bytes != kStageStatusBytes ||
        !args->score_stage_status ||
        (args->score_stage_status & 63U) != 0U ||
        args->score_stage_status_bytes != kStageStatusBytes ||
        !args->local_stage_status ||
        (args->local_stage_status & 63U) != 0U ||
        args->local_stage_status_bytes != kStageStatusBytes ||
        !args->visible_lengths ||
        (args->visible_lengths & (kPrefetchAlignment - 1U)) != 0U ||
        args->visible_lengths_bytes != 16U * kPrefetchQueries * sizeof(uint32_t) ||
        args->token_bytes != ctx->shape.tokenBytes ||
        block >= args->batch) {
        return false;
    }
    if (ctx->shape.batch != args->batch ||
        ctx->shape.history != args->history ||
        ctx->shape.resident != args->resident ||
        stream_args->context != args->context ||
        stream_args->history != args->history ||
        stream_args->resident != args->resident ||
        !stream_args->queryErrors ||
        (stream_args->queryErrors & (kPrefetchAlignment - 1U)) != 0U ||
        !stream_args->queryBitmaps ||
        (stream_args->queryBitmaps & (kPrefetchAlignment - 1U)) != 0U ||
        ((stream_args->prefetchCount & 0x80000000U) &&
         (!stream_args->times ||
          (stream_args->times & (kPrefetchAlignment - 1U)) != 0U)) ||
        (ctx->locations & (kPrefetchAlignment - 1U)) != 0U ||
        !ctx->locations || !ctx->rows || !ctx->mapping || !ctx->lruSlots ||
        !args->global_topk_ids) {
        return false;
    }

    const uint64_t state_begin = header->request_state_offset;
    const uint64_t state_end = state_begin +
        uint64_t(args->batch) * header->request_state_stride_bytes;
    const uint64_t bitmap_begin = header->bitmap_offset;
    const uint64_t bitmap_end = bitmap_begin +
        uint64_t(args->batch) * header->bitmap_stride_bytes;
    const uint64_t candidate_begin = header->candidate_ids_offset;
    const uint64_t candidate_end = candidate_begin +
        uint64_t(args->batch) * header->candidate_ids_stride_bytes;
    const uint32_t bitmap_words = (args->history + 31U) / 32U;

    return header->magic == kPrefetchMagic &&
        header->abi_version == kPrefetchAbiVersion &&
        header->struct_bytes == sizeof(PrefetchWorkspaceHeader) &&
        header->batch == args->batch &&
        header->history == args->history &&
        header->bitmap_words_per_request == bitmap_words &&
        header->candidate_capacity == args->candidate_capacity &&
        header->request_state_stride_bytes == sizeof(PrefetchRequestState) &&
        header->bitmap_stride_bytes >= bitmap_words * sizeof(uint32_t) &&
        header->candidate_ids_stride_bytes >=
            args->candidate_capacity * sizeof(uint32_t) &&
        (header->request_state_offset % kPrefetchAlignment) == 0U &&
        (header->bitmap_offset % kPrefetchAlignment) == 0U &&
        (header->bitmap_stride_bytes % kPrefetchAlignment) == 0U &&
        (header->candidate_ids_offset % kPrefetchAlignment) == 0U &&
        (header->candidate_ids_stride_bytes % kPrefetchAlignment) == 0U &&
        state_begin >= sizeof(PrefetchWorkspaceHeader) &&
        state_end <= bitmap_begin &&
        bitmap_end <= candidate_begin &&
        candidate_end <= header->total_bytes &&
        header->total_bytes >= sizeof(PrefetchWorkspaceHeader) &&
        (header->total_bytes % kPrefetchAlignment) == 0U &&
        header->total_bytes <= args->workspace_bytes;
}

__aicore__ inline bool IsStageArrayReadyForCandidate(
    uint64_t address, uint64_t bytes, uint32_t expected_epoch) {
    if (!address || (address & 63U) != 0U ||
        bytes != kStageStatusBytes || expected_epoch == 0U) {
        return false;
    }
    auto base = reinterpret_cast<__gm__ uint32_t*>(address);
    for (uint32_t lane = 0; lane < kStageStatusLanes; ++lane) {
        auto status = base + lane * kStageStatusWords;
        const uint32_t expected = ReadGmByPassDCache<uint32_t>(status);
        const uint32_t published = ReadGmByPassDCache<uint32_t>(status + 1);
        const uint32_t code = ReadGmByPassDCache<uint32_t>(status + 2);
        const uint32_t error = ReadGmByPassDCache<uint32_t>(status + 5);
        if (expected != expected_epoch || published != expected_epoch ||
            error != 0U || (code != kStageComplete && code != kStageEmpty)) {
            return false;
        }
    }
    return true;
}

__aicore__ inline void PublishCandidateValidationStatus(
    __gm__ PrefetchWorkspaceHeader* header, uint32_t status) {
    header->validation_status = status;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(header),
        sizeof(PrefetchWorkspaceHeader));
}

__aicore__ inline void RunPrefetchCandidateKernel(
    GM_ADDR raw_args, GM_ADDR expected_finalize_bindings) {
    auto args = reinterpret_cast<__gm__ NextgenPrefetchArgs*>(raw_args);
    if (!args ||
        (reinterpret_cast<uint64_t>(args) &
            (alignof(NextgenPrefetchArgs) - 1U)) != 0U ||
        !args->workspace) return;

    const uint32_t block = GetBlockIdx();
    if (block >= 16U ||
        (args->workspace & (kPrefetchAlignment - 1U)) != 0U ||
        args->workspace_bytes < sizeof(PrefetchWorkspaceHeader)) return;

    auto workspace = reinterpret_cast<__gm__ uint8_t*>(args->workspace);
    auto header = reinterpret_cast<__gm__ PrefetchWorkspaceHeader*>(workspace);
    if (block == 0U) {
        PublishCandidateValidationStatus(
            header, kPrefetchDeviceStatusRunning);
    }

    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(args->context);
    auto stream_args = reinterpret_cast<__gm__ pipeline_ab::Args*>(
        args->streaming_workspace);

    // The actual Finalize binding pointer is passed separately by the Host
    // wrapper; reject a different pointer array even if selected slots match.
    if (!ValidateCandidateArgs(args, ctx, header, stream_args,
                               expected_finalize_bindings, block)) {
        if (block == 0U) {
            PublishCandidateValidationStatus(
                header, kPrefetchDeviceStatusBadArgs);
        }
        return;
    }
    if (block == 0U) {
        PublishCandidateValidationStatus(
            header, kPrefetchDeviceStatusSuccess);
    }

    auto state = reinterpret_cast<__gm__ PrefetchRequestState*>(
        workspace + header->request_state_offset +
        uint64_t(block) * header->request_state_stride_bytes);
    auto bitmap = reinterpret_cast<__gm__ uint32_t*>(
        workspace + header->bitmap_offset +
        uint64_t(block) * header->bitmap_stride_bytes);
    auto candidates = reinterpret_cast<__gm__ uint32_t*>(
        workspace + header->candidate_ids_offset +
        uint64_t(block) * header->candidate_ids_stride_bytes);

    auto topk = reinterpret_cast<__gm__ const uint32_t*>(args->global_topk_ids) +
        uint64_t(block) * kPrefetchQueries * kPrefetchTopK;
    auto locations = reinterpret_cast<__gm__ const uint32_t*>(ctx->locations) +
        uint64_t(block) * kPrefetchQueries * kPrefetchTopK;

    const uint32_t words = header->bitmap_words_per_request;
    const uint32_t budget = args->prefetch_limit;

    Simt::VF_CALL<InitializeCandidateState>(
        Simt::Dim3{kCandidateThreads, 1, 1},
        state, args->expected_global_epoch);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    // Each request owns four logical Global TopK lanes. Validate only those
    // four records, then record a per-request failure without touching others.
    auto stage_status =
        reinterpret_cast<__gm__ StageLaneStatus*>(args->global_stage_status);
    auto request_status = stage_status + block * kPrefetchQueries;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(request_status),
        kPrefetchQueries * sizeof(StageLaneStatus));
    uint32_t stage_error = 0U;
    if (!IsStageArrayReadyForCandidate(
            args->score_stage_status, args->score_stage_status_bytes,
            args->expected_global_epoch) ||
        !IsStageArrayReadyForCandidate(
            args->local_stage_status, args->local_stage_status_bytes,
            args->expected_global_epoch)) {
        stage_error |= kCandidateUpstreamStageIncomplete;
    }
    auto visible_lengths = reinterpret_cast<__gm__ const uint32_t*>(
        args->visible_lengths) + uint64_t(block) * kPrefetchQueries;
    for (uint32_t q = 0; q < kPrefetchQueries; ++q) {
        const auto& status = request_status[q];
        const uint32_t visible = ReadGmByPassDCache<uint32_t>(
            const_cast<__gm__ uint32_t*>(visible_lengths + q));
        if (status.expected_epoch != args->expected_global_epoch ||
            status.published_epoch != args->expected_global_epoch ||
            status.error != 0U ||
            (status.code != kStageComplete && status.code != kStageEmpty)) {
            stage_error |= kCandidateGlobalStageIncomplete;
        }
        if (visible > args->history ||
            (visible != 0U && visible < kPrefetchTopK) ||
            ((status.code == kStageEmpty) != (visible == 0U))) {
            stage_error |= kCandidateVisibleLengthInvalid;
        }
    }
    if (stage_error != 0U) {
        Simt::VF_CALL<SetCandidateError>(
            Simt::Dim3{kCandidateThreads, 1, 1}, state, stage_error);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Simt::VF_CALL<FinishCandidateState>(
            Simt::Dim3{kCandidateThreads, 1, 1}, state);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return;
    }

    auto query_errors = reinterpret_cast<__gm__ uint32_t*>(stream_args->queryErrors);
    uint32_t finalize_error = 0U;
    for (uint32_t q = 0; q < kPrefetchQueries; ++q) {
        auto error_word = query_errors + uint64_t(block * kPrefetchQueries + q) *
            kPrefetchQueryErrorStrideWords;
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(error_word), 128);
        const uint32_t query_error = error_word[0];
        const uint32_t finalize_epoch =
            error_word[kPrefetchQueryFinalizeEpochWord];
        finalize_error |= query_error;
        if (finalize_epoch != args->expected_global_epoch) {
            finalize_error |= kCandidateFinalizeIncomplete;
        }
    }
    if (finalize_error != 0U) {
        Simt::VF_CALL<SetCandidateError>(
            Simt::Dim3{kCandidateThreads, 1, 1},
            state, kCandidateFinalizeError | finalize_error);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        Simt::VF_CALL<FinishCandidateState>(
            Simt::Dim3{kCandidateThreads, 1, 1}, state);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return;
    }

    Simt::VF_CALL<ClearCandidateBitmap>(
        Simt::Dim3{kCandidateThreads, 1, 1}, bitmap, words);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);

    for (uint32_t query = 0; query < kPrefetchQueries; ++query) {
        const uint32_t visible = ReadGmByPassDCache<uint32_t>(
            const_cast<__gm__ uint32_t*>(visible_lengths + query));
        // A verified Empty Global row has no visible tokens. Skip it even if
        // stale non-padding TopK data remains from an older invocation.
        if (visible == 0U) continue;
        // Continue scanning non-empty rows after budget exhaustion so invalid
        // or non-visible token IDs in later rows still fail this request.
        const uint32_t output_base =
            ReadGmByPassDCache<uint32_t>(&state->candidate_count);
        Simt::VF_CALL<CompactPrefetchQuery>(
            Simt::Dim3{kCandidateThreads, 1, 1},
            topk + uint64_t(query) * kPrefetchTopK,
            locations + uint64_t(query) * kPrefetchTopK,
            bitmap, candidates, state, args->history, visible,
            output_base, budget);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (ReadGmByPassDCache<uint32_t>(&state->error) != 0U) break;
    }

    Simt::VF_CALL<FinishCandidateState>(
        Simt::Dim3{kCandidateThreads, 1, 1}, state);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // These fields were last published by the SIMT VF task. Do not consume
    // them through the AICore scalar DCache after the V_S completion event.
    const uint32_t final_phase =
        ReadGmByPassDCache<uint32_t>(&state->phase);
    const uint32_t final_count =
        ReadGmByPassDCache<uint32_t>(&state->candidate_count);
    if (final_phase == kPrefetchPhaseFiltered && final_count != 0U) {
        const uint64_t output_bytes =
            (uint64_t(final_count) * sizeof(uint32_t) +
             kPrefetchAlignment - 1U) &
            ~uint64_t(kPrefetchAlignment - 1U);
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(candidates), output_bytes);
    }
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
}
}  // namespace nextgen

#endif  // defined(__CCE_AICORE__)

extern "C" __global__ __aicore__ void v9_nextgen_prefetch_candidate_kernel(
    GM_ADDR args, GM_ADDR finalize_bindings) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        nextgen::RunPrefetchCandidateKernel(args, finalize_bindings);
    }
#endif
}
