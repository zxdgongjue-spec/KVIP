#pragma once
#include <cstdint>
#include "runtime_shape.h"

// Stable host ABI; implementations live in launch.cpp.
extern "C" {
uint32_t kvip_lifetch_streaming_forward(void* bindings, void* update, void* workspace, void* stream, const rotating::RuntimeShape* shape, uint32_t workers);

// NextGen staged launch API; available only when KVIP_ENABLE_NEXTGEN_DYNAMIC=ON.
// Stage bindings are device-resident uint64 pointer arrays. All launches must
// use the same stream; the caller owns buffers, ordering and validation.
uint32_t kvip_nextgen_score_queue(void* stage_bindings, void* stream);
uint32_t kvip_nextgen_local_topk(void* stage_bindings, void* stream);
uint32_t kvip_nextgen_global_topk(void* stage_bindings, void* stream);
uint32_t kvip_nextgen_finalize_and_resolve(void* bindings, void* update,
    void* workspace, void* stream, const rotating::RuntimeShape* shape,
    uint32_t workers, uint32_t prefetch_limit, uint32_t upstream_validated);

uint32_t kvip_prepare_shape(rotating::RuntimeShape* shape);
// Opt-in NextGen B16/Q4 geometry; legacy kvip_prepare_shape keeps its 210944 cap.
uint32_t kvip_nextgen_prepare_shape(rotating::RuntimeShape* shape);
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
