// Host-only ABI probe for C6B-3A. This file must never launch a device kernel.
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <initializer_list>
#include <type_traits>

#include "context.h"
#include "pipeline_types.h"
#include "nextgen_prefetch_abi.h"
#include "batch_get_abi.h"

#define TYPE(T) \
    std::printf("TYPE %-48s size=%zu align=%zu\n", #T, sizeof(T), alignof(T))
#define OFF(T, F) \
    std::printf("OFF  %-48s %-32s %zu\n", #T, #F, offsetof(T, F))

int main() {
    static_assert(sizeof(rotating::RuntimeShape) == 80, "RuntimeShape ABI");
    static_assert(sizeof(rotating::Context) == 352, "Context ABI");
    static_assert(sizeof(rotating::Row) == 1024, "Row ABI");
    static_assert(sizeof(rotating::Event) == 128, "Event ABI");
    static_assert(sizeof(pipeline_ab::Args) == 256, "Streaming Args ABI");
    static_assert(sizeof(pipeline_ab::BatchFlag) == 128, "BatchFlag ABI");
    static_assert(sizeof(nextgen::NextgenPrefetchArgs) == 192, "Prefetch Args ABI");
    static_assert(sizeof(nextgen::PrefetchWorkspaceHeader) == 128, "Workspace Header ABI");
    static_assert(sizeof(nextgen::PrefetchRequestState) == 128, "Request State ABI");
    static_assert(sizeof(KvafExecuteBatchGetKernelArgs) == 14 * sizeof(uint64_t),
                  "KVAF Args must remain 14 words");
    static_assert(sizeof(KvafBatchGetQueueState) == KVAF_AIV_BATCH_GET_QUEUE_STATE_BYTES,
                  "KVAF Queue ABI");
    static_assert(sizeof(KvafBatchGetCoreStatus) == KVAF_AIV_BATCH_GET_STATUS_BYTES,
                  "KVAF CoreStatus ABI");
    static_assert(sizeof(KvafBatchGetDirectUrmaEntity) == 192,
                  "KVAF Entity ABI");

    std::puts("=== ABI TYPE SIZES / ALIGNMENTS ===");
    TYPE(rotating::RuntimeShape);
    TYPE(rotating::Context);
    TYPE(rotating::Row);
    TYPE(rotating::Event);
    TYPE(rotating::MappingJournal);
    TYPE(rotating::Progress);
    TYPE(rotating::FinalPost);
    TYPE(pipeline_ab::Args);
    TYPE(pipeline_ab::BatchFlag);
    TYPE(nextgen::NextgenPrefetchArgs);
    TYPE(nextgen::PrefetchWorkspaceHeader);
    TYPE(nextgen::PrefetchRequestState);
    TYPE(KvafExecuteBatchGetKernelArgs);
    TYPE(KvafBatchGetQueueState);
    TYPE(KvafBatchGetCoreStatus);
    TYPE(KvafBatchGetDirectUrmaEntity);
    std::printf("CONST KVIP_OUTPUT_WORKER=%d kResolveCores=%u kFlagCount=%u\n",
                KVIP_OUTPUT_WORKER, pipeline_ab::kResolveCores, pipeline_ab::kFlagCount);

    std::puts("=== RuntimeShape OFFSETS ===");
#define SHAPE(F) OFF(rotating::RuntimeShape, F)
    SHAPE(batch); SHAPE(history); SHAPE(resident); SHAPE(indexHeads);
    SHAPE(aicCount); SHAPE(splitQ); SHAPE(liCores); SHAPE(rounds);
    SHAPE(serviceAics); SHAPE(serviceLanes); SHAPE(finalWorkers); SHAPE(finalCores);
    SHAPE(finalPostOffset); SHAPE(finalOwnerBytes); SHAPE(tokenBytes);
    SHAPE(postGroups); SHAPE(postThreads); SHAPE(postBank); SHAPE(batchedRows);
    SHAPE(scanTokens);
#undef SHAPE

    std::puts("=== rotating::Context OFFSETS ===");
#define CTX(F) OFF(rotating::Context, F)
    CTX(progress); CTX(rows); CTX(mapping); CTX(locations); CTX(events); CTX(hits);
    CTX(selected); CTX(owners); CTX(args); CTX(sourceBlocks); CTX(sourceOffsets);
    CTX(destinations); CTX(count); CTX(rowStatus); CTX(finalStatus);
    CTX(prefetchLimit); CTX(windowLimit); CTX(lruSlots); CTX(reservedHot);
    CTX(changes); CTX(queryEnds); CTX(fallbackAddresses); CTX(fallbackValid);
    CTX(hotValid); CTX(rowOwners); CTX(tokenAddresses); CTX(addressStride);
    CTX(outputStride); CTX(tailBounds); CTX(shape); CTX(changeSlots);
    CTX(changeCount); CTX(incremental); CTX(prefetchRankStart);
    CTX(mappingJournal); CTX(rowAddressBase);
#undef CTX

    std::puts("=== rotating::Row / Event / FinalPost OFFSETS ===");
#define ROW(F) OFF(rotating::Row, F)
    ROW(entity); ROW(queue); ROW(addresses); ROW(output); ROW(slots); ROW(requests);
    ROW(suppressed); ROW(error); ROW(consumed); ROW(epochCount); ROW(epochSuppressed);
    ROW(snapshot); ROW(limit); ROW(prefetchLimit); ROW(queueLimit); ROW(pending);
    ROW(initialHead); ROW(epochOrder); ROW(sequence); ROW(finalRequests);
    ROW(finalPending); ROW(finalHead); ROW(finalBegin); ROW(finalEnd);
#undef ROW
#define EVENT(F) OFF(rotating::Event, F)
    EVENT(begin); EVENT(end); EVENT(core); EVENT(epoch); EVENT(complete); EVENT(skipped);
    EVENT(waitBegin); EVENT(scanTicks); EVENT(candidateTicks); EVENT(postTicks);
    EVENT(bitmapBytes); EVENT(candidateCount); EVENT(postedCount); EVENT(pad);
#undef EVENT
#define POST(F) OFF(rotating::FinalPost, F)
    POST(count); POST(pending); POST(error); POST(deferred); POST(descriptor);
    POST(nonconflicting); POST(head);
#undef POST

    std::puts("=== pipeline_ab::Args OFFSETS ===");
#define PARGS(F) OFF(pipeline_ab::Args, F)
    PARGS(context); PARGS(keys); PARGS(scales); PARGS(addresses); PARGS(logical);
    PARGS(valid); PARGS(flags); PARGS(eventsSrc); PARGS(eventsDst); PARGS(workerStatus);
    PARGS(times); PARGS(history); PARGS(resident); PARGS(prefetchCount); PARGS(maxEvents);
    PARGS(queryBitmaps); PARGS(queryErrors); PARGS(updateBindings); PARGS(denseShadow);
    PARGS(packedFetch); PARGS(completedFlags); PARGS(liveCount); PARGS(completedRows);
    PARGS(completedEvents); PARGS(completedMapping); PARGS(completedJournal);
#undef PARGS
    OFF(pipeline_ab::BatchFlag, ready);
    OFF(pipeline_ab::BatchFlag, count);
    OFF(pipeline_ab::BatchFlag, error);
    OFF(pipeline_ab::BatchFlag, reserved);

    std::puts("=== NextGen Prefetch ABI OFFSETS ===");
#define NPA(F) OFF(nextgen::NextgenPrefetchArgs, F)
    NPA(context); NPA(global_topk_ids); NPA(workspace); NPA(streaming_workspace);
    NPA(finalize_bindings); NPA(magic); NPA(abi_version); NPA(struct_bytes);
    NPA(expected_global_epoch); NPA(batch); NPA(history); NPA(resident); NPA(token_bytes);
    NPA(topk_row_stride); NPA(topk_k); NPA(prefetch_limit); NPA(candidate_capacity);
    NPA(service_blocks); NPA(wqe_bank_size); NPA(flags); NPA(reserved0);
    NPA(workspace_bytes); NPA(global_stage_status); NPA(global_stage_status_bytes);
    NPA(score_stage_status); NPA(score_stage_status_bytes); NPA(local_stage_status);
    NPA(local_stage_status_bytes); NPA(visible_lengths); NPA(visible_lengths_bytes);
    NPA(reserved);
#undef NPA
#define WH(F) OFF(nextgen::PrefetchWorkspaceHeader, F)
    WH(magic); WH(abi_version); WH(struct_bytes); WH(flags); WH(batch); WH(history);
    WH(bitmap_words_per_request); WH(candidate_capacity); WH(request_state_offset);
    WH(request_state_stride_bytes); WH(bitmap_offset); WH(bitmap_stride_bytes);
    WH(candidate_ids_offset); WH(candidate_ids_stride_bytes); WH(total_bytes);
    WH(validation_status); WH(reserved);
#undef WH
#define STATE(F) OFF(nextgen::PrefetchRequestState, F)
    STATE(generation); STATE(phase); STATE(error); STATE(candidate_count);
    STATE(accepted_count); STATE(submitted_wqes); STATE(submitted_batches);
    STATE(completed_batches); STATE(prefix_scratch); STATE(transport); STATE(reserved);
#undef STATE
    OFF(nextgen::PrefetchRequestState, transport.sq_head_begin);
    OFF(nextgen::PrefetchRequestState, transport.sq_head_end);
    OFF(nextgen::PrefetchRequestState, transport.cq_consumer_begin);
    OFF(nextgen::PrefetchRequestState, transport.cq_consumer_end);
    OFF(nextgen::PrefetchRequestState, transport.flags);
    OFF(nextgen::PrefetchRequestState, transport.owner);
    OFF(nextgen::PrefetchRequestState, transport.service_block);

    std::puts("=== KVAF ABI OFFSETS (from the exact build KVAF_INCLUDE) ===");
#define KARG(F) OFF(KvafExecuteBatchGetKernelArgs, F)
    KARG(address_table); KARG(valid_table); KARG(indices); KARG(offsets);
    KARG(miss_count); KARG(output_indices); KARG(output); KARG(core_status);
    KARG(channel_entity); KARG(queue_state); KARG(table_capacity); KARG(request_capacity);
    KARG(output_rows); KARG(token_bytes); KARG(tokens_per_block); KARG(block_count);
    KARG(jettys_per_core); KARG(batch_get_max_inflight_total);
#undef KARG
#define QUEUE(F) OFF(KvafBatchGetQueueState, F)
    QUEUE(magic); QUEUE(initialized); QUEUE(sq_producer_index); QUEUE(cq_consumer_index);
    QUEUE(completed_batch_count); QUEUE(last_error); QUEUE(poisoned); QUEUE(reserved);
#undef QUEUE
#define ENTITY(F) OFF(KvafBatchGetDirectUrmaEntity, F)
    ENTITY(magic); ENTITY(version); ENTITY(remote_host_ddr_address);
    ENTITY(remote_host_ddr_size); ENTITY(remote_token_id); ENTITY(remote_token_value);
    ENTITY(local_hbm_address); ENTITY(local_hbm_size); ENTITY(local_token_id);
    ENTITY(local_token_value); ENTITY(sq_va); ENTITY(sq_db_va); ENTITY(jetty_id);
    ENTITY(sq_depth); ENTITY(tp_id); ENTITY(wqe_size); ENTITY(remote_eid);
    ENTITY(cq_va); ENTITY(cq_db_va); ENTITY(jfc_id); ENTITY(cq_depth);
    ENTITY(cqe_size); ENTITY(reserved0); ENTITY(registered_base); ENTITY(reserved);
#undef ENTITY
    OFF(KvafBatchGetCoreStatus, magic);
    OFF(KvafBatchGetCoreStatus, processed_request_count);
    OFF(KvafBatchGetCoreStatus, result);
    OFF(KvafBatchGetCoreStatus, completed_batch_count);
    OFF(KvafBatchGetCoreStatus, sq_producer_index);
    OFF(KvafBatchGetCoreStatus, cq_consumer_index);
    OFF(KvafBatchGetCoreStatus, failed_request_index);
    OFF(KvafBatchGetCoreStatus, last_wqe_protocol);
    OFF(KvafBatchGetCoreStatus, profile);

    std::puts("=== B16 KVAF QUEUE-VIEW REQUIREMENTS ===");
    for (uint32_t workers : {1U, 2U, 4U}) {
        const uint32_t prefetch_views = 2U * 16U;
        const uint32_t fetch_views = 2U * 4U * workers;
        const uint32_t total_views = prefetch_views + fetch_views;
        std::printf(
            "QUEUE_VIEWS workers=%u prefetch=%u fetch=%u total=%u ctx_args_bytes=%llu\n",
            workers, prefetch_views, fetch_views, total_views,
            static_cast<unsigned long long>(
                uint64_t(total_views) * sizeof(KvafExecuteBatchGetKernelArgs)));
        std::printf("FINALIZE_Q3_QUEUE_PAIR workers=%u batch_rows=0..15 pair_formula=32+2*(3*%u+b%%%u)\n",
                    workers, workers, workers);
    }

    std::puts("=== PREFETCH WORKSPACE LAYOUTS (B16, capacity=2048) ===");
    for (uint32_t history : {32768U, 65536U, 131072U, 262144U, 524288U}) {
        nextgen::PrefetchWorkspaceHeader h{};
        const int32_t rc = nextgen::ComputePrefetchWorkspaceLayout(
            16U, history, 2048U, &h);
        std::printf(
            "WORKSPACE history=%u rc=%d state_off=%u state_stride=%u bitmap_off=%u bitmap_stride=%u candidate_off=%u candidate_stride=%u total_bytes=%u\n",
            history, rc, h.request_state_offset, h.request_state_stride_bytes,
            h.bitmap_offset, h.bitmap_stride_bytes, h.candidate_ids_offset,
            h.candidate_ids_stride_bytes, h.total_bytes);
        if (rc != nextgen::kPrefetchLayoutOk) return 2;
    }

    std::puts("ABI_HOST_PROBE_PASS (no device allocation, no kernel launch)");
    return 0;
}
