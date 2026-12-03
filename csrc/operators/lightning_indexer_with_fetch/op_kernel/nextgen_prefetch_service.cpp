#include "kernel_operator.h"

// The AscendC kernel body is also passed through the Host Bisheng sub-build.
// Keep device-only headers inside the AICORE guard: pipeline_types.h requires
// KVIP_OUTPUT_WORKER, while prefetch.h pulls in MicroAPI RegTensor declarations.
// The host stub still sees kernel_operator.h and the exported kernel entrypoint.
#if defined(__CCE_AICORE__)

#include "context.h"
#include "pipeline_types.h"
#include "nextgen_prefetch_abi.h"
#include "kvaf_batch_get_device.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"
#include "simt_api/device_sync_functions.h"
#include "simt_api/device_functions.h"
#include "prefetch.h"

namespace nextgen {
using namespace AscendC;

constexpr uint32_t kServiceThreads = 512;
constexpr uint32_t kServiceSqDepthWqebbs = kvaf_device::kSqDepthWqebbs;
constexpr uint32_t kServiceCqeProbeBytes = kvaf_device::kCqeProbeBytes;
constexpr uint32_t kSubmitCfgWords = 256U + 80U;
constexpr uint32_t kSubmitWorkWords = 1792U;
constexpr uint32_t kSubmitWqeWords =
    kPrefetchWqeBankSize * 16U;

constexpr uint32_t kServiceErrorCandidateState = 1U << 24;
constexpr uint32_t kServiceErrorRowState = 1U << 25;
constexpr uint32_t kServiceErrorQueueState = 1U << 26;
constexpr uint32_t kServiceErrorEntity = 1U << 27;
constexpr uint32_t kServiceErrorOutput = 1U << 28;
constexpr uint32_t kServiceErrorAddressTable = 1U << 29;
constexpr uint32_t kServiceErrorLruSnapshot = 1U << 30;
constexpr uint32_t kServiceErrorSubmitBudget = 1U << 31;

constexpr uint32_t kTransportFlagQueueValidated = 1U << 0;
constexpr uint32_t kTransportFlagLruValidated = 1U << 1;
constexpr uint32_t kTransportFlagDoorbellPublished = 1U << 2;
constexpr uint32_t kTransportFlagNoWork = 1U << 3;

__simt_vf__ __aicore__ LAUNCH_BOUND(kServiceThreads)
inline void ValidateLruPrefix(
    __gm__ uint32_t* lru_slots,
    __gm__ int32_t* reserved_hot,
    uint32_t resident,
    uint32_t count,
    __gm__ PrefetchRequestState* state) {
    for (uint32_t i = threadIdx.x; i < count; i += kServiceThreads) {
        const uint32_t physical = asc_ldcg(lru_slots + i);
        if (physical >= resident) {
            asc_atomic_or(&state->error, kServiceErrorLruSnapshot);
            continue;
        }
        // Policy builds reserved_hot from the same immutable candidate
        // snapshot: reserved_hot[physical_slot] must point back to ordinal i.
        // This also rejects duplicate physical slots without a second bitmap.
        const int32_t ordinal = asc_ldcg(reserved_hot + physical);
        if (ordinal != static_cast<int32_t>(i)) {
            asc_atomic_or(&state->error, kServiceErrorLruSnapshot);
        }
    }
    asc_threadfence();
    asc_syncthreads();
}

__aicore__ inline void FailRequest(
    __gm__ PrefetchRequestState* state,
    __gm__ rotating::Row* row,
    uint32_t error,
    bool mark_row) {
    state->accepted_count = 0U;
    state->submitted_wqes = 0U;
    state->submitted_batches = 0U;
    state->error = error;
    state->phase = kPrefetchPhaseFailed;
    state->transport.flags = 0U;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    if (mark_row && row) {
        row->error = error;
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(row), 64U);
    }
}

__aicore__ inline bool CheckedMulU64U32(
    uint64_t a,
    uint32_t b,
    uint64_t* result) {

    const uint64_t low_product =
        (a & 0xffffffffULL) * static_cast<uint64_t>(b);

    const uint64_t high_product =
        (a >> 32U) * static_cast<uint64_t>(b);

    const uint64_t carry = low_product >> 32U;

    if (high_product > 0xffffffffULL - carry) return false;

    const uint64_t high = high_product + carry;
    *result = (high << 32U) | (low_product & 0xffffffffULL);
    return true;
}

__aicore__ inline bool ValidateServiceArgs(
    __gm__ const NextgenPrefetchArgs* args,
    __gm__ const rotating::Context* ctx,
    __gm__ const PrefetchWorkspaceHeader* header,
    __gm__ const pipeline_ab::Args* stream_args,
    GM_ADDR expected_finalize_bindings,
    uint32_t block) {
    if (!args || !ctx || !header || !stream_args ||
        !expected_finalize_bindings ||
        (reinterpret_cast<uint64_t>(expected_finalize_bindings) &
            (alignof(uint64_t) - 1U)) != 0U ||
        !args->workspace || !args->finalize_bindings ||
        (args->workspace & (kPrefetchAlignment - 1U)) != 0U ||
        (args->streaming_workspace & (kPrefetchAlignment - 1U)) != 0U ||
        (args->finalize_bindings & (alignof(uint64_t) - 1U)) != 0U ||
        args->finalize_bindings !=
            reinterpret_cast<uint64_t>(expected_finalize_bindings)) {
        return false;
    }

    auto bindings =
        reinterpret_cast<__gm__ const uint64_t*>(expected_finalize_bindings);
    if (!bindings[9] || !bindings[12] ||
        bindings[9] != args->global_topk_ids ||
        bindings[14] != args->context ||
        bindings[15] != args->streaming_workspace) {
        return false;
    }

    if (args->magic != kPrefetchMagic ||
        args->abi_version != kPrefetchAbiVersion ||
        args->struct_bytes != sizeof(NextgenPrefetchArgs) ||
        args->batch != 16U ||
        args->service_blocks != args->batch ||
        args->history < 32768U || args->history > 524288U ||
        (args->history & 255U) != 0U ||
        args->resident != 16384U ||
        args->token_bytes == 0U ||
        args->token_bytes != ctx->shape.tokenBytes ||
        args->topk_row_stride != kPrefetchTopK ||
        args->topk_k != kPrefetchTopK ||
        args->candidate_capacity != kPrefetchMaxCandidates ||
        args->prefetch_limit > args->candidate_capacity ||
        args->wqe_bank_size != kPrefetchWqeBankSize ||
        args->expected_global_epoch == 0U ||
        args->workspace_bytes < sizeof(PrefetchWorkspaceHeader) ||
        block >= args->batch) {
        return false;
    }

    if (ctx->shape.batch != args->batch ||
        ctx->shape.history != args->history ||
        ctx->shape.resident != args->resident ||
        stream_args->context != args->context ||
        stream_args->history != args->history ||
        stream_args->resident != args->resident ||
        (stream_args->prefetchCount & 0xffffU) != args->prefetch_limit ||
        ctx->prefetchLimit != args->prefetch_limit ||
        !ctx->rows || !ctx->mapping || !ctx->args ||
        !ctx->locations || !ctx->lruSlots || !ctx->reservedHot ||
        !ctx->changes || !ctx->changeSlots ||
        (reinterpret_cast<uint64_t>(ctx->args) &
            (alignof(uint64_t) - 1U)) != 0U ||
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
    const uint64_t bitmap_bytes = uint64_t(bitmap_words) * sizeof(uint32_t);

    if (header->magic != kPrefetchMagic ||
        header->abi_version != kPrefetchAbiVersion ||
        header->struct_bytes != sizeof(PrefetchWorkspaceHeader) ||
        header->batch != args->batch ||
        header->history != args->history ||
        header->candidate_capacity != args->candidate_capacity ||
        header->bitmap_words_per_request != bitmap_words ||
        header->request_state_stride_bytes != sizeof(PrefetchRequestState) ||
        header->bitmap_stride_bytes < bitmap_bytes ||
        (header->request_state_offset & (kPrefetchAlignment - 1U)) != 0U ||
        (header->request_state_stride_bytes & (kPrefetchAlignment - 1U)) != 0U ||
        (header->bitmap_offset & (kPrefetchAlignment - 1U)) != 0U ||
        (header->bitmap_stride_bytes & (kPrefetchAlignment - 1U)) != 0U ||
        (header->candidate_ids_offset & (kPrefetchAlignment - 1U)) != 0U ||
        header->candidate_ids_stride_bytes !=
            kPrefetchMaxCandidates * sizeof(uint32_t) ||
        state_begin < sizeof(PrefetchWorkspaceHeader) ||
        state_end > bitmap_begin ||
        bitmap_end > candidate_begin ||
        candidate_end > header->total_bytes ||
        header->total_bytes > args->workspace_bytes ||
        ReadGmBypassDCache<uint32_t>(
            const_cast<__gm__ uint32_t*>(&header->validation_status)) != kPrefetchDeviceStatusSuccess) {
        return false;
    }
    return true;
}

__aicore__ inline void PublishNoWork(
    __gm__ PrefetchRequestState* state,
    uint32_t owner,
    uint32_t block,
    uint32_t flags) {
    state->accepted_count = 0U;
    state->submitted_wqes = 0U;
    state->submitted_batches = 0U;
    state->completed_batches = 0U;
    state->error = 0U;
    state->transport.sq_head_begin = 0U;
    state->transport.sq_head_end = 0U;
    state->transport.cq_consumer_begin = 0U;
    state->transport.cq_consumer_end = 0U;
    state->transport.flags = flags | kTransportFlagNoWork;
    state->transport.owner = owner;
    state->transport.service_block = block;
    state->phase = kPrefetchPhaseSubmitted;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
}

__aicore__ inline void RunPrefetchServiceKernel(
    GM_ADDR raw_args,
    GM_ADDR expected_finalize_bindings) {
    auto args = reinterpret_cast<__gm__ NextgenPrefetchArgs*>(raw_args);
    if (!args ||
        (reinterpret_cast<uint64_t>(args) &
            (alignof(NextgenPrefetchArgs) - 1U)) != 0U ||
        !args->workspace ||
        (args->workspace & (kPrefetchAlignment - 1U)) != 0U ||
        args->workspace_bytes < sizeof(PrefetchWorkspaceHeader)) {
        return;
    }

    const uint32_t block = GetBlockIdx();
    if (block >= kPrefetchQueries * 4U) {
        return;
    }

    auto workspace = reinterpret_cast<__gm__ uint8_t*>(args->workspace);
    auto header = reinterpret_cast<__gm__ PrefetchWorkspaceHeader*>(workspace);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(args->context);
    auto stream_args = reinterpret_cast<__gm__ pipeline_ab::Args*>(
        args->streaming_workspace);

    if (!ValidateServiceArgs(args, ctx, header, stream_args,
                             expected_finalize_bindings, block)) {
        return;
    }

    auto state = reinterpret_cast<__gm__ PrefetchRequestState*>(
        workspace + header->request_state_offset +
        uint64_t(block) * header->request_state_stride_bytes);
    // SubmitBatchedJobs -> BatchBuild indexes jobsBase by request * jobsStride.
    // Pass the complete B16 matrix here; a per-request slice would be offset twice.
    auto candidate_ids_base = reinterpret_cast<__gm__ uint32_t*>(
        workspace + header->candidate_ids_offset);
    auto row = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows) + block;

    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    const uint32_t generation =
        ReadGmBypassDCache<uint32_t>(&state->generation);
    const uint32_t phase =
        ReadGmBypassDCache<uint32_t>(&state->phase);
    const uint32_t candidate_error =
        ReadGmBypassDCache<uint32_t>(&state->error);
    const uint32_t candidate_count =
        ReadGmBypassDCache<uint32_t>(&state->candidate_count);

    if (generation != args->expected_global_epoch ||
        phase != kPrefetchPhaseFiltered ||
        candidate_error != 0U ||
        candidate_count > args->candidate_capacity ||
        candidate_count > args->prefetch_limit) {
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(row), 64U);
        const uint32_t pending =
            ReadGmBypassDCache<uint32_t>(&row->pending);
        FailRequest(state, row, kServiceErrorCandidateState, pending == 0U);
        return;
    }

    uint32_t owner = block;
    if (ctx->rowOwners) {
        owner = ReadGmBypassDCache<uint32_t>(
            reinterpret_cast<__gm__ uint32_t*>(ctx->rowOwners) + block);
    }

    if (candidate_count == 0U) {
        PublishNoWork(state, owner, block, 0U);
        return;
    }

    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(row), 64U);
    const uint32_t old_slots =
        ReadGmBypassDCache<uint32_t>(&row->slots);
    const uint32_t old_requests =
        ReadGmBypassDCache<uint32_t>(&row->requests);
    const uint32_t old_suppressed =
        ReadGmBypassDCache<uint32_t>(&row->suppressed);
    const uint32_t old_error =
        ReadGmBypassDCache<uint32_t>(&row->error);
    const uint32_t old_pending =
        ReadGmBypassDCache<uint32_t>(&row->pending);

    if (old_error != 0U) {
        FailRequest(state, row, kServiceErrorRowState, false);
        return;
    }
    // A non-zero pending count belongs to an earlier submit. Do not overwrite
    // it; the existing unique Resolver/CQ consumer must still drain that work.
    if (old_pending != 0U) {
        FailRequest(state, row, kServiceErrorRowState, false);
        return;
    }
    // NextGen owns one global submit after Finalize. A non-empty Row would
    // indicate mixed legacy/NextGen state or a previous replay was not retired.
    if (old_slots != 0U || old_requests != 0U || old_suppressed != 0U) {
        FailRequest(state, row, kServiceErrorRowState, true);
        return;
    }

    auto kvaf_args =
        reinterpret_cast<__gm__ const KvafExecuteBatchGetKernelArgs*>(ctx->args) +
        block * 2U;
    if (!kvaf_args->channel_entity || !kvaf_args->queue_state ||
        !kvaf_args->output ||
        (kvaf_args->channel_entity & 63U) != 0U ||
        (kvaf_args->queue_state & 63U) != 0U) {
        FailRequest(state, row, kServiceErrorEntity, true);
        return;
    }

    auto entity = reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(
        kvaf_args->channel_entity);
    auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(
        kvaf_args->queue_state);
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(entity), sizeof(*entity));
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));

    const uint32_t entity_magic =
        ReadGmBypassDCache<uint32_t>(&entity->magic);
    const uint32_t entity_version =
        ReadGmBypassDCache<uint32_t>(&entity->version);
    const uint32_t sq_depth =
        ReadGmBypassDCache<uint32_t>(&entity->sq_depth);
    const uint32_t wqe_size =
        ReadGmBypassDCache<uint32_t>(&entity->wqe_size);
    const uint64_t sq_va =
        ReadGmBypassDCache<uint64_t>(&entity->sq_va);
    const uint64_t sq_db_va =
        ReadGmBypassDCache<uint64_t>(&entity->sq_db_va);
    const uint64_t cq_va =
        ReadGmBypassDCache<uint64_t>(&entity->cq_va);
    const uint64_t cq_db_va =
        ReadGmBypassDCache<uint64_t>(&entity->cq_db_va);
    const uint32_t cq_depth =
        ReadGmBypassDCache<uint32_t>(&entity->cq_depth);
    const uint32_t cqe_size =
        ReadGmBypassDCache<uint32_t>(&entity->cqe_size);
    const uint64_t local_hbm =
        ReadGmBypassDCache<uint64_t>(&entity->local_hbm_address);
    const uint64_t local_hbm_size =
        ReadGmBypassDCache<uint64_t>(&entity->local_hbm_size);
    const uint64_t remote_host_ddr_address =
        ReadGmBypassDCache<uint64_t>(&entity->remote_host_ddr_address);
    const uint64_t remote_host_ddr_size =
        ReadGmBypassDCache<uint64_t>(&entity->remote_host_ddr_size);
    const uint32_t remote_token_id =
        ReadGmBypassDCache<uint32_t>(&entity->remote_token_id);
    const uint32_t remote_token_value =
        ReadGmBypassDCache<uint32_t>(&entity->remote_token_value);
    const uint32_t local_token_id =
        ReadGmBypassDCache<uint32_t>(&entity->local_token_id);

    if (entity_magic != kvaf_device::kEntityMagic ||
        entity_version != kvaf_device::kEntityVersion ||
        !remote_host_ddr_address ||
        remote_host_ddr_size < args->token_bytes ||
        remote_host_ddr_size > UINT64_MAX - remote_host_ddr_address ||
        !remote_token_id || !remote_token_value || !local_token_id ||
        wqe_size != kvaf_device::kWqeBytes ||
        sq_depth != kServiceSqDepthWqebbs ||
        !sq_va || !sq_db_va || !cq_va || !cq_db_va ||
        cq_depth < 2U || cqe_size < kServiceCqeProbeBytes ||
        kvaf_args->token_bytes != args->token_bytes ||
        local_hbm != kvaf_args->output ||
        local_hbm_size < args->token_bytes) {
        FailRequest(state, row, kServiceErrorEntity, true);
        return;
    }

    const uint32_t queue_magic =
        ReadGmBypassDCache<uint32_t>(&queue->magic);
    const uint32_t queue_initialized =
        ReadGmBypassDCache<uint32_t>(&queue->initialized);
    const uint64_t queue_last_error =
        ReadGmBypassDCache<uint64_t>(&queue->last_error);
    const uint64_t queue_poisoned =
        ReadGmBypassDCache<uint64_t>(&queue->poisoned);
    const uint64_t sq_head =
        ReadGmBypassDCache<uint64_t>(&queue->sq_producer_index);
    const uint64_t cq_consumer =
        ReadGmBypassDCache<uint64_t>(&queue->cq_consumer_index);
    const uint64_t completed_batches =
        ReadGmBypassDCache<uint64_t>(&queue->completed_batch_count);

    if (queue_initialized > 1U ||
        (queue_initialized == 1U && queue_magic != kvaf_device::kQueueMagic) ||
        (queue_initialized == 0U && queue_magic != 0U &&
            queue_magic != kvaf_device::kQueueMagic) ||
        queue_last_error != 0U || queue_poisoned != 0U ||
        (queue_initialized == 0U &&
            (sq_head != 0U || cq_consumer != 0U ||
             completed_batches != 0U))) {
        FailRequest(state, row, kServiceErrorQueueState, true);
        return;
    }

    const uint64_t output_base = kvaf_args->output;
    const uint64_t output_stride =
        ctx->outputStride ? ctx->outputStride : args->resident;
    if (owner >= kvaf_args->output_rows ||
        output_stride < args->resident ||
        output_stride > UINT32_MAX ||
        args->token_bytes == 0U) {
        FailRequest(state, row, kServiceErrorOutput, true);
        return;
    }
    const uint32_t output_stride32 = static_cast<uint32_t>(output_stride);
    const uint64_t owner_stride =
        static_cast<uint64_t>(owner) * static_cast<uint64_t>(output_stride32);
    uint64_t output_offset = 0U;
    if (!CheckedMulU64U32(owner_stride, args->token_bytes, &output_offset)) {
        FailRequest(state, row, kServiceErrorOutput, true);
        return;
    }
    const uint64_t required_output_bytes =
        output_offset + uint64_t(args->resident) * args->token_bytes;
    if (required_output_bytes < output_offset ||
        required_output_bytes > local_hbm_size ||
        required_output_bytes > UINT64_MAX - output_base) {
        FailRequest(state, row, kServiceErrorOutput, true);
        return;
    }
    const uint64_t output =
        output_base + output_offset;
    if (output < output_base || (output & 31U) != 0U) {
        FailRequest(state, row, kServiceErrorOutput, true);
        return;
    }

    uint64_t addresses = 0U;
    if (ctx->tokenAddresses) {
        uint64_t owner_address_stride = 0U;
        if (ctx->addressStride < args->history ||
            ctx->addressStride > (UINT64_MAX >> 3U) ||
            !CheckedMulU64U32(ctx->addressStride, owner, &owner_address_stride) ||
            owner_address_stride > (UINT64_MAX >> 3U)) {
            FailRequest(state, row, kServiceErrorAddressTable, true);
            return;
        }
        const uint64_t address_offset = owner_address_stride << 3U;
        if (address_offset > UINT64_MAX - ctx->tokenAddresses) {
            FailRequest(state, row, kServiceErrorAddressTable, true);
            return;
        }
        addresses = ctx->tokenAddresses + address_offset;
    } else if (ctx->rowAddressBase) {
        addresses = rotating::RequestAddressTable(
            reinterpret_cast<__gm__ rotating::Context*>(ctx),
            block, owner, args->history);
    } else {
        addresses = ReadGmBypassDCache<uint64_t>(&row->addresses);
    }
    const uint64_t address_table_bytes =
        uint64_t(args->history) * sizeof(uint64_t);
    if (!addresses ||
        addresses > UINT64_MAX - address_table_bytes ||
        (addresses & (alignof(uint64_t) - 1U)) != 0U) {
        FailRequest(state, row, kServiceErrorAddressTable, true);
        return;
    }

    uint32_t accepted = candidate_count;
    const uint32_t budget_room =
        old_requests < args->prefetch_limit
            ? args->prefetch_limit - old_requests : 0U;
    const uint32_t slot_room =
        old_slots < kPrefetchTopK ? kPrefetchTopK - old_slots : 0U;
    const uint32_t queue_room = sq_depth - 1U;
    if (accepted > budget_room) accepted = budget_room;
    if (accepted > slot_room) accepted = slot_room;
    if (accepted > queue_room) accepted = queue_room;

    if (accepted == 0U) {
        row->suppressed = old_suppressed + candidate_count;
        kvaf_device::CleanCacheLines(
            reinterpret_cast<__gm__ uint8_t*>(row), 64U);
        PublishNoWork(state, owner, block, kTransportFlagQueueValidated);
        return;
    }

    if (sq_head > UINT64_MAX - accepted) {
        FailRequest(state, row, kServiceErrorSubmitBudget, true);
        return;
    }

    auto lru_slots = reinterpret_cast<__gm__ uint32_t*>(
        ctx->lruSlots) + uint64_t(block) * kPrefetchTopK;
    auto reserved_hot = reinterpret_cast<__gm__ int32_t*>(
        ctx->reservedHot) + uint64_t(block) * args->resident;
    Simt::VF_CALL<ValidateLruPrefix>(
        Simt::Dim3{kServiceThreads, 1, 1},
        lru_slots, reserved_hot, args->resident, accepted, state);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    if (ReadGmBypassDCache<uint32_t>(&state->error) != 0U) {
        FailRequest(state, row, kServiceErrorLruSnapshot, true);
        return;
    }

    // Row.slots / requests / suppressed are Service-owned. Row.pending is
    // intentionally not written here: BatchBuild owns its single +1 update.
    row->slots = old_slots + accepted;
    row->requests = old_requests + accepted;
    row->suppressed = old_suppressed + candidate_count - accepted;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(row), 64U);

    TPipe pipe;
    TBuf<TPosition::VECCALC> cfg_buffer;
    TBuf<TPosition::VECCALC> work_buffer;
    TBuf<TPosition::VECCALC> wqe_buffer;
    pipe.InitBuffer(cfg_buffer, kSubmitCfgWords * sizeof(uint32_t));
    pipe.InitBuffer(work_buffer, kSubmitWorkWords * sizeof(uint32_t));
    pipe.InitBuffer(wqe_buffer, kSubmitWqeWords * sizeof(uint32_t));
    auto cfg = cfg_buffer.Get<uint32_t>();
    auto work = work_buffer.Get<uint32_t>();
    auto scratch = wqe_buffer.Get<uint32_t>();

    auto input = cfg[256];
    auto input64 = input.ReinterpretCast<uint64_t>();
    GlobalTensor<uint32_t> entity_gm;
    entity_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint32_t*>(kvaf_args->channel_entity));
    GlobalTensor<uint32_t> queue_gm;
    queue_gm.SetGlobalBuffer(
        reinterpret_cast<__gm__ uint32_t*>(kvaf_args->queue_state));
    DataCopy(input, entity_gm, 48U);
    DataCopy(input[48], queue_gm, 16U);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    input.SetValue(64, accepted);
    input.SetValue(65, args->resident + old_slots);
    input.SetValue(66, old_pending);
    input64.SetValue(34, addresses);
    input64.SetValue(35, output);
    input64.SetValue(36, kvaf_args->queue_state);
    input64.SetValue(37, 0U);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    uint64_t post_ticks = 0U;
    uint64_t first_doorbell = 0U;
    uint64_t last_doorbell = 0U;
    const uint32_t jobs_stride =
        header->candidate_ids_stride_bytes / sizeof(uint32_t);
    rotating::SubmitBatchedJobs<V9_BATCH_POST == 1, false>(
        args->batch,
        args->history,
        args->resident,
        args->batch,
        args->token_bytes,
        kServiceThreads,
        args->wqe_bank_size,
        reinterpret_cast<__gm__ rotating::Context*>(ctx),
        args->expected_global_epoch,
        block,
        candidate_ids_base,
        jobs_stride,
        cfg,
        work,
        scratch,
        post_ticks,
        first_doorbell,
        last_doorbell);

    state->accepted_count = accepted;
    state->submitted_wqes = accepted;
    state->submitted_batches = 1U;
    state->completed_batches = 0U;
    state->error = 0U;
    state->transport.sq_head_begin = sq_head;
    state->transport.sq_head_end = sq_head + accepted;
    state->transport.cq_consumer_begin = cq_consumer;
    state->transport.cq_consumer_end = cq_consumer;
    state->transport.flags =
        kTransportFlagQueueValidated |
        kTransportFlagLruValidated |
        kTransportFlagDoorbellPublished;
    state->transport.owner = owner;
    state->transport.service_block = block;
    state->phase = kPrefetchPhaseSubmitted;
    kvaf_device::CleanCacheLines(
        reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    pipe.Destroy();
}
}  // namespace nextgen

#endif  // defined(__CCE_AICORE__)

extern "C" __global__ __aicore__ void v9_nextgen_prefetch_service_kernel(
    GM_ADDR args, GM_ADDR finalize_bindings) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        nextgen::RunPrefetchServiceKernel(args, finalize_bindings);
    }
#endif
}
