#include "context.h"
#include "../op_kernel/pipeline_types.h"
#include "nextgen/device_plan.h"
#include "nextgen/mtp_planner.h"
#include "../op_kernel/nextgen_stage_status.h"
#include "nextgen_prefetch_abi.h"
#include <acl/acl_rt.h>
#include <cstdint>
#include <cstring>

extern "C" uint32_t aclrtlaunch_v9_b16_score_clip_kernel(uint32_t,void*,void*);
extern "C" uint32_t aclrtlaunch_v9_b16_local_topk_kernel(uint32_t,void*,void*);
extern "C" uint32_t aclrtlaunch_v9_b16_global_topk_kernel(uint32_t,void*,void*);
extern "C" uint32_t aclrtlaunch_v9_nextgen_finalize_kernel(
    uint32_t, void*, void*);
extern "C" uint32_t aclrtlaunch_v9_nextgen_finalize_prefetch_kernel(
    uint32_t, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_v9_nextgen_prefetch_candidate_kernel(
    uint32_t, void*, void*, void*);

extern "C" uint32_t aclrtlaunch_v9_nextgen_prefetch_service_kernel(
    uint32_t, void*, void*, void*);
extern "C" uint32_t aclrtlaunch_v9_streaming_resolve_update(uint32_t,void*,void*);
extern "C" uint32_t aclrtlaunch_v9_streaming_resolve_update_nextgen(
    uint32_t, void*, void*, void*);

// V4-C2.2 Host/DevicePlan bridge. The output host image may be ordinary or
// page-locked memory; use page-locked memory for genuinely asynchronous H2D.
// The caller owns both images. The host image must remain immutable until the
// supplied stream has consumed the copy.
extern "C" uint32_t kvip_nextgen_device_plan_bytes() {
    return static_cast<uint32_t>(sizeof(nextgen::DevicePlan));
}
extern "C" uint32_t kvip_nextgen_stage_status_bytes() {
    return nextgen::kStageStatusBytes;
}

extern "C" uint32_t kvip_nextgen_prefetch_args_bytes() {
    return static_cast<uint32_t>(sizeof(nextgen::NextgenPrefetchArgs));
}
extern "C" uint32_t kvip_nextgen_prefetch_workspace_header_bytes() {
    return static_cast<uint32_t>(sizeof(nextgen::PrefetchWorkspaceHeader));
}

// Host-only layout calculation. The caller owns an aligned host header image
// and a device Workspace allocation of at least the returned total_bytes.
extern "C" int32_t kvip_nextgen_prefetch_workspace_layout(
    uint32_t batch, uint32_t history, uint32_t candidate_capacity,
    void* host_header, uint32_t header_capacity) {
    if (!host_header || header_capacity < sizeof(nextgen::PrefetchWorkspaceHeader) ||
        (reinterpret_cast<std::uintptr_t>(host_header) %
            alignof(nextgen::PrefetchWorkspaceHeader)) != 0U) {
        return nextgen::kPrefetchLayoutBadOutput;
    }
    return nextgen::ComputePrefetchWorkspaceLayout(
        batch, history, candidate_capacity,
        reinterpret_cast<nextgen::PrefetchWorkspaceHeader*>(host_header));
}

// Prepare one 64-lane StageStatus array for a fresh invocation epoch.
// Call independently for Score, Local and Global; all three arrays must use
// the same invocation epoch before the Prefetch Finalize gate is launched.
extern "C" int32_t kvip_nextgen_init_stage_status(
    void* host_status, uint32_t status_capacity, uint32_t expected_epoch) {
    if (!host_status || status_capacity < nextgen::kStageStatusBytes ||
        expected_epoch == 0U) {
        return -1;
    }
    if ((reinterpret_cast<std::uintptr_t>(host_status) %
            alignof(nextgen::StageLaneStatus)) != 0U) {
        return -2;
    }
    auto status = reinterpret_cast<nextgen::StageLaneStatus*>(host_status);
    for (uint32_t lane = 0; lane < nextgen::kStageStatusLanes; ++lane) {
        status[lane] = nextgen::StageLaneStatus{};
        status[lane].expected_epoch = expected_epoch;
        status[lane].code = nextgen::kStageNotRun;
    }
    return 0;
}

// These are explicit, caller-owned H2D staging operations. Enqueue them on
// the same stream before the corresponding staged kernels; no allocation or
// explicit device synchronization is hidden. Use page-locked Host images for
// genuinely asynchronous H2D.
extern "C" uint32_t kvip_nextgen_stage_prefetch_args(
    const void* host_args, void* device_args, uint32_t device_capacity,
    void* stream) {
    if (!host_args || !device_args || !stream ||
        device_capacity < sizeof(nextgen::NextgenPrefetchArgs) ||
        (reinterpret_cast<std::uintptr_t>(host_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(device_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U) {
        return 100000;
    }
    return static_cast<uint32_t>(aclrtMemcpyAsync(
        device_args, sizeof(nextgen::NextgenPrefetchArgs),
        host_args, sizeof(nextgen::NextgenPrefetchArgs),
        ACL_MEMCPY_HOST_TO_DEVICE, reinterpret_cast<aclrtStream>(stream)));
}

extern "C" uint32_t kvip_nextgen_stage_prefetch_workspace_header(
    const void* host_header, void* device_workspace,
    uint32_t workspace_capacity, void* stream) {
    if (!host_header || !device_workspace || !stream ||
        workspace_capacity < sizeof(nextgen::PrefetchWorkspaceHeader) ||
        (reinterpret_cast<std::uintptr_t>(host_header) %
            alignof(nextgen::PrefetchWorkspaceHeader)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(device_workspace) %
            nextgen::kPrefetchAlignment) != 0U) {
        return 100000;
    }
    const auto header =
        reinterpret_cast<const nextgen::PrefetchWorkspaceHeader*>(host_header);
    if (header->magic != nextgen::kPrefetchMagic ||
        header->abi_version != nextgen::kPrefetchAbiVersion ||
        header->struct_bytes != sizeof(nextgen::PrefetchWorkspaceHeader) ||
        header->total_bytes < sizeof(nextgen::PrefetchWorkspaceHeader) ||
        header->total_bytes > workspace_capacity) {
        return 100000;
    }
    return static_cast<uint32_t>(aclrtMemcpyAsync(
        device_workspace, sizeof(nextgen::PrefetchWorkspaceHeader),
        host_header, sizeof(nextgen::PrefetchWorkspaceHeader),
        ACL_MEMCPY_HOST_TO_DEVICE, reinterpret_cast<aclrtStream>(stream)));
}

// Generic StageStatus H2D staging helper retained under its historical symbol.
// It may stage Score, Local or Global status arrays; the caller owns the buffers.
extern "C" uint32_t kvip_nextgen_stage_global_stage_status(
    const void* host_status, void* device_status,
    uint32_t device_capacity, void* stream) {
    if (!host_status || !device_status || !stream ||
        device_capacity < nextgen::kStageStatusBytes ||
        (reinterpret_cast<std::uintptr_t>(host_status) %
            alignof(nextgen::StageLaneStatus)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(device_status) %
            alignof(nextgen::StageLaneStatus)) != 0U) {
        return 100000;
    }
    const auto status =
        reinterpret_cast<const nextgen::StageLaneStatus*>(host_status);
    const uint32_t epoch = status[0].expected_epoch;
    if (epoch == 0U) return 100000;
    for (uint32_t lane = 0; lane < nextgen::kStageStatusLanes; ++lane) {
        if (status[lane].expected_epoch != epoch ||
            status[lane].published_epoch != 0U ||
            status[lane].code != nextgen::kStageNotRun ||
            status[lane].error != 0U) {
            return 100000;
        }
    }
    return static_cast<uint32_t>(aclrtMemcpyAsync(
        device_status, nextgen::kStageStatusBytes,
        host_status, nextgen::kStageStatusBytes,
        ACL_MEMCPY_HOST_TO_DEVICE, reinterpret_cast<aclrtStream>(stream)));
}
extern "C" uint32_t kvip_nextgen_score_binding_count() { return 16; }
extern "C" uint32_t kvip_nextgen_local_binding_count() { return 9; }
extern "C" uint32_t kvip_nextgen_global_binding_count() { return 10; }
extern "C" uint32_t kvip_nextgen_finalize_binding_count() { return 16; }

extern "C" int32_t kvip_nextgen_pack_device_plan(
    const uint32_t* key_lengths,const uint32_t* visible,uint32_t h_cap,
    uint32_t adaptive,void* output,uint32_t capacity,uint32_t* task_count) {
    if(!key_lengths||!visible||!output||capacity<sizeof(nextgen::DevicePlan)||adaptive>1)
        return -100;
    MtpPacked planned{};
    const int plan_rc=mtp_plan(key_lengths,visible,static_cast<int>(adaptive),&planned);
    if(plan_rc) return -200+plan_rc;
    nextgen::DevicePlan image{};
    const int pack_rc=nextgen::PackDevicePlan(planned,h_cap,key_lengths,visible,image);
    if(pack_rc) return -300+pack_rc;
    std::memcpy(output,&image,sizeof(image));
    if(task_count) *task_count=planned.n;
    return 0;
}

extern "C" uint32_t kvip_nextgen_stage_device_plan(
    const void* host_plan,void* device_plan,uint32_t capacity,void* stream) {
    if(!host_plan||!device_plan||!stream||capacity<sizeof(nextgen::DevicePlan)) return 100000;
    return static_cast<uint32_t>(aclrtMemcpyAsync(
        device_plan,sizeof(nextgen::DevicePlan),host_plan,sizeof(nextgen::DevicePlan),
        ACL_MEMCPY_HOST_TO_DEVICE,reinterpret_cast<aclrtStream>(stream)));
}

// V4-C2 exposes the three validated stages from the same opt-in shared
// library. The caller owns stage bindings, device buffers, and same-stream
// ordering; these wrappers perform exactly one stage launch and no hidden sync.
extern "C" uint32_t kvip_nextgen_score_queue(void* stage_bindings,void* stream) {
    if (!stage_bindings || !stream) return 100000;
    return aclrtlaunch_v9_b16_score_clip_kernel(32,stream,stage_bindings);
}
extern "C" uint32_t kvip_nextgen_local_topk(void* stage_bindings,void* stream) {
    if (!stage_bindings || !stream) return 100000;
    return aclrtlaunch_v9_b16_local_topk_kernel(32,stream,stage_bindings);
}
extern "C" uint32_t kvip_nextgen_global_topk(void* stage_bindings,void* stream) {
    if (!stage_bindings || !stream) return 100000;
    return aclrtlaunch_v9_b16_global_topk_kernel(32,stream,stage_bindings);
}

// P0-B device diagnostic: launch only the AIV Candidate Kernel. This is
// intentionally lower-level than finalize_and_build_prefetch_candidates so
// the Candidate stage can be isolated with synthetic, epoch-valid upstream
// records. Candidate independently validates Score/Local/Global status epochs
// and Finalize query records; the caller owns the status buffers and their lifetime.
extern "C" uint32_t kvip_nextgen_prefetch_candidates_only(
    void* device_prefetch_args, void* bindings, void* stream) {
    if (!device_prefetch_args || !bindings || !stream ||
        (reinterpret_cast<std::uintptr_t>(device_prefetch_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(bindings) % alignof(uint64_t)) != 0U) {
        return 100000;
    }
    return aclrtlaunch_v9_nextgen_prefetch_candidate_kernel(
        16, stream, device_prefetch_args, bindings);
}



// C6B-2: launch the independent AIV Prefetch Submit Service.
// Candidate must have been enqueued earlier on the same stream.
// Args must specify batch=16 and service_blocks=16.
// finalize_bindings must be the same device pointer encoded in Args.
// Device-side validation remains authoritative for these fields.
extern "C" uint32_t kvip_nextgen_prefetch_service_launch(
    void* device_prefetch_args,
    void* finalize_bindings,
    void* stream) {

    constexpr uint32_t kServiceBlocks = 16U;

    if (!device_prefetch_args ||
        !finalize_bindings ||
        !stream ||
        (reinterpret_cast<std::uintptr_t>(device_prefetch_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(finalize_bindings) %
            alignof(uint64_t)) != 0U) {
        return 100000;
    }

    return aclrtlaunch_v9_nextgen_prefetch_service_kernel(
        kServiceBlocks,
        stream,
        device_prefetch_args,
        finalize_bindings);
}

 // V4-B1 consumes Global TopK already written to bindings[9]. Score/Local/Global
// are launched by the staged caller before this function on the same stream.
// This entry never launches legacy LI or waits on native Rotation event 8.
// P0-B validation entry: run the existing Finalize classifier, then build
// stable Cold Candidate IDs. The host boolean is an additional admission
// assertion only: Finalize independently validates all 64 Score and Local
// completion records plus the query's Global record on device. This entry
// deliberately does not launch WQE submission, Resolver, or CQ work.
extern "C" uint32_t kvip_nextgen_finalize_and_build_prefetch_candidates(
    void* bindings, void* device_prefetch_args, void* stream,
    const rotating::RuntimeShape* shape, uint32_t upstream_validated) {
    if (!bindings || !device_prefetch_args || !stream || !shape ||
        upstream_validated != 1 ||
        (reinterpret_cast<std::uintptr_t>(bindings) % alignof(uint64_t)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(device_prefetch_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U) return 100000;

    auto prepared = *shape;
    if (rotating::PrepareNextgenShape(&prepared) != 0 ||
        std::memcmp(&prepared, shape, sizeof(prepared)) != 0 ||
        shape->history < 32768U || shape->history > 524288U) {
        return 100000;
    }

    uint32_t result = aclrtlaunch_v9_nextgen_finalize_prefetch_kernel(
        shape->liCores, stream, bindings, device_prefetch_args);
    if (!result) {
        result = aclrtlaunch_v9_nextgen_prefetch_candidate_kernel(
            shape->batch, stream, device_prefetch_args, bindings);
    }
    return result;
}

extern "C" uint32_t kvip_nextgen_finalize_and_resolve(
    void* bindings, void* update, void* workspace, void* stream,
    const rotating::RuntimeShape* shape, uint32_t workers,
    uint32_t prefetch_limit, uint32_t upstream_validated) {
    if (!bindings || !update || !workspace || !stream || !shape || upstream_validated != 1) return 100000;
    // Score/Local/Global publish per-lane completion records, but this host
    // wrapper does not read them back or guard downstream device execution.
    // The caller must synchronize, inspect all 64 records, then assert
    // upstream_validated=1 only after every stage has completed without error.
    // C2.1 accepts the NextGen H_cap range; the legacy PrepareShape/LI gate
    // remains unchanged. The caller must prepare this exact shape through
    // kvip_nextgen_prepare_shape before launching any staged device work.
    auto prepared=*shape;
    if (rotating::PrepareNextgenShape(&prepared) != 0 ||
        std::memcmp(&prepared,shape,sizeof(prepared)) != 0 ||
        (workers != 1 && workers != 2 && workers != 4) ||
        prefetch_limit != 0 ||
        shape->batch * pipeline_ab::kResolveCores + 4 * workers >
            shape->aicCount * 2) {
        return 100000;
    }
    uint32_t result=aclrtlaunch_v9_nextgen_finalize_kernel(
        shape->liCores,stream,bindings);
    if (!result) {
        result=aclrtlaunch_v9_streaming_resolve_update(
            shape->batch*pipeline_ab::kResolveCores+4*workers,stream,workspace);
    }
    return result;
}


// C6B-2 production orchestration. The caller has already enqueued Score,
// Local TopK and Global TopK on this same stream. This wrapper intentionally
// calls the existing Finalize+Candidate and Service launch helpers exactly
// once, then runs the existing Resolver with the completion-state bridge.
extern "C" uint32_t kvip_nextgen_prefetch_pipeline_launch(
    void* bindings,
    void* device_prefetch_args,
    void* streaming_workspace,
    void* stream,
    const rotating::RuntimeShape* shape,
    uint32_t workers,
    uint32_t upstream_validated) {
    if (!bindings || !device_prefetch_args || !streaming_workspace ||
        !stream || !shape || upstream_validated != 1U ||
        shape->batch != 16U ||
        (reinterpret_cast<std::uintptr_t>(bindings) % alignof(uint64_t)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(device_prefetch_args) %
            alignof(nextgen::NextgenPrefetchArgs)) != 0U ||
        (reinterpret_cast<std::uintptr_t>(streaming_workspace) %
            alignof(pipeline_ab::Args)) != 0U ||
        (workers != 1U && workers != 2U && workers != 4U) ||
        uint64_t(shape->batch) * pipeline_ab::kResolveCores + 4U * workers >
            uint64_t(shape->aicCount) * 2U) {
        return 100000;
    }

    // Exactly one FinalizePrefetch + Candidate sequence.
    uint32_t result = kvip_nextgen_finalize_and_build_prefetch_candidates(
        bindings, device_prefetch_args, stream, shape, upstream_validated);
    if (result != 0U) return result;

    // Service submits WQEs on the same stream; it does not consume CQEs.
    result = kvip_nextgen_prefetch_service_launch(
        device_prefetch_args, bindings, stream);
    if (result != 0U) return result;

    // The existing Resolver owns CompletePrefetch/DrainQueue and publishes
    // the resulting NextGen terminal state after that unique CQ drain.
    return aclrtlaunch_v9_streaming_resolve_update_nextgen(
        shape->batch * pipeline_ab::kResolveCores + 4U * workers,
        stream, streaming_workspace, device_prefetch_args);
}
