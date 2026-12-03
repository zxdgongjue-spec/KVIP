#pragma once
#include <cstdint>
#include "runtime_shape.h"

// Legacy streaming ABI lives in launch.cpp; opt-in NextGen Host helpers live in nextgen_launch.cpp.
extern "C" {
uint32_t kvip_lifetch_streaming_forward(void* bindings, void* update, void* workspace, void* stream, const rotating::RuntimeShape* shape, uint32_t workers);

// NextGen staged launch API; available only when KVIP_ENABLE_NEXTGEN_DYNAMIC=ON.
// Stage bindings are device-resident uint64 pointer arrays. All launches must
// use the same stream; the caller owns buffers, ordering and validation.
uint32_t kvip_nextgen_score_queue(void* stage_bindings, void* stream);
uint32_t kvip_nextgen_local_topk(void* stage_bindings, void* stream);
uint32_t kvip_nextgen_global_topk(void* stage_bindings, void* stream);
// P0-B validation path: FinalizeExternalTopK -> Candidate Kernel only.
// It does not submit WQEs or launch the streaming Resolver.
uint32_t kvip_nextgen_finalize_and_build_prefetch_candidates(
    void* bindings, void* device_prefetch_args, void* stream,
    const rotating::RuntimeShape* shape, uint32_t upstream_validated);
// P0-B diagnostic entry: launch Candidate Kernel only against caller-prepared
// Finalize output / Global TopK status. It does not run Finalize, submit WQEs,
// launch Resolver, or validate upstream Score/Local completion for the caller.
// The caller must establish those prerequisites on the same stream.
uint32_t kvip_nextgen_prefetch_candidates_only(
    void* device_prefetch_args, void* bindings, void* stream);

// Low-level diagnostic entry: enqueue the independent AIV WQE submit Service.
// Production callers should prefer kvip_nextgen_prefetch_pipeline_launch.
uint32_t kvip_nextgen_prefetch_service_launch(
    void* device_prefetch_args, void* finalize_bindings, void* stream);

// Production Prefetch path. Score/Local/Global must already be enqueued on
// the same stream. This wrapper enqueues Finalize, Candidate, Service, then
// the existing unique Generic LI Resolver/CQ consumer.
// streaming_workspace is a caller-owned pipeline_ab::Args device allocation.
// The call is asynchronous and performs no hidden synchronization.
uint32_t kvip_nextgen_prefetch_pipeline_launch(
    void* bindings, void* device_prefetch_args, void* streaming_workspace,
    void* stream, const rotating::RuntimeShape* shape,
    uint32_t workers, uint32_t upstream_validated);

uint32_t kvip_nextgen_finalize_and_resolve(void* bindings, void* update,
    void* workspace, void* stream, const rotating::RuntimeShape* shape,
    uint32_t workers, uint32_t prefetch_limit, uint32_t upstream_validated);

uint32_t kvip_prepare_shape(rotating::RuntimeShape* shape);
// Opt-in NextGen B16/Q4 geometry; legacy kvip_prepare_shape keeps its 210944 cap.
uint32_t kvip_nextgen_prepare_shape(rotating::RuntimeShape* shape);

// Host planner -> fixed DevicePlan ABI -> caller-owned persistent NPU buffer.
// output must have at least kvip_nextgen_device_plan_bytes() bytes. The packer
// writes a host image; stage_device_plan enqueues H2D on the supplied stream.
// The host image must remain alive and unchanged until that stream consumes it.
uint32_t kvip_nextgen_device_plan_bytes();
uint32_t kvip_nextgen_stage_status_bytes();
// P0-B caller-owned Prefetch ABI / Workspace preparation. Host/device Args
// require 64-B alignment; Workspace header/GM allocation require 128-B;
// StageLaneStatus host/device buffers require 64-B. H2D helpers enqueue on the
// supplied stream and perform no allocation or explicit device sync. Use
// page-locked Host images when genuinely asynchronous H2D is required.
uint32_t kvip_nextgen_prefetch_args_bytes();
uint32_t kvip_nextgen_prefetch_workspace_header_bytes();
int32_t kvip_nextgen_prefetch_workspace_layout(uint32_t batch,
    uint32_t history, uint32_t candidate_capacity,
    void* host_header, uint32_t header_capacity);
int32_t kvip_nextgen_init_stage_status(void* host_status,
    uint32_t status_capacity, uint32_t expected_epoch);
uint32_t kvip_nextgen_stage_prefetch_args(const void* host_args,
    void* device_args, uint32_t device_capacity, void* stream);
uint32_t kvip_nextgen_stage_prefetch_workspace_header(const void* host_header,
    void* device_workspace, uint32_t workspace_capacity, void* stream);
uint32_t kvip_nextgen_stage_global_stage_status(const void* host_status,
    void* device_status, uint32_t device_capacity, void* stream);
int32_t kvip_nextgen_pack_device_plan(const uint32_t* key_lengths,
    const uint32_t* visible, uint32_t h_cap, uint32_t adaptive,
    void* output, uint32_t capacity, uint32_t* task_count);
uint32_t kvip_nextgen_stage_device_plan(const void* host_plan,
    void* device_plan, uint32_t capacity, void* stream);

// Binding pointer-array lengths for the opt-in Score/Local/Global kernels.
uint32_t kvip_nextgen_score_binding_count();
uint32_t kvip_nextgen_local_binding_count();
uint32_t kvip_nextgen_global_binding_count();
uint32_t kvip_nextgen_finalize_binding_count();

uint32_t v9_init(void* bindings, void* stream,const rotating::RuntimeShape* shape);
uint32_t v9_li(void* bindings, void* stream,const rotating::RuntimeShape* shape);
uint32_t v9_li_cores(const rotating::RuntimeShape* shape);
uint32_t v9_batch(const rotating::RuntimeShape* shape);
uint32_t v9_history(const rotating::RuntimeShape* shape);
uint32_t v9_resident(const rotating::RuntimeShape* shape);
uint32_t v9_row_bytes(const rotating::RuntimeShape* shape);
uint32_t v9_context_bytes(const rotating::RuntimeShape* shape);
uint32_t v9_rounds(const rotating::RuntimeShape* shape);
uint32_t v9_simulation(const rotating::RuntimeShape* shape);
uint32_t v9_abi_version(const rotating::RuntimeShape* shape);
uint32_t v9_aic_count(const rotating::RuntimeShape* shape);
uint32_t v9_service_lanes(const rotating::RuntimeShape* shape);
uint32_t v9_final_workers(const rotating::RuntimeShape* shape);
uint32_t v9_final_owner_bytes(const rotating::RuntimeShape* shape);
uint32_t v9_final_replicated(const rotating::RuntimeShape* shape);
uint32_t refactor_fetch_args_bytes();
uint32_t refactor_fetch_status_bytes();
uint32_t refactor_fetch_entity_bytes();
uint32_t refactor_fetch_queue_bytes();
uint32_t refactor_fetch_pack_args(void* output, uint32_t capacity, const uint64_t* fields, uint32_t count);
}
