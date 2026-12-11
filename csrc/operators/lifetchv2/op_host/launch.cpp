#include <acl/acl.h>

#include "round_schedule.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, void* gather, void* ownerState, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, void* fetch, uint32_t fetchAivs);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history, void* fetch, uint32_t fetchAivs);

namespace {
thread_local const char* launch_stage = "not submitted";
}

extern "C" const char* lifetch_v2_last_launch_stage() {
    return launch_stage;
}

extern "C" uint32_t lifetch_v2_binding_words() {
    return 32;
}

// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags on the same stream.
extern "C" int lifetch_v2_launch_model_fetch(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs) {
    launch_stage = "host argument validation";
    lifetchv2::RoundSchedule schedule;
    if ((rowSources && (!query || !weights || !scale || !pages || weightStride < 32 || !pageStride)) || tailStride < 2 || !bindings || !history || history % 128 || history > 524288 || cubeCores > 32 ||
        (!fetch || !fetchAivs || fetchAivs > 48) ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule, fetchAivs)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    launch_stage = "lifetch_v2_reset_ready";
    const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        batch, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, batch, history, fetch, fetchAivs);
    if (result != ACL_SUCCESS) {
        return result;
    }
    launch_stage = "lifetch_v2";
    return static_cast<int>(aclrtlaunch_lifetch_v2(
        cubeCores, stream, bindings, gather, ownerState, batch, batchPerRound, history, postAivs,
        query, weights, scale, pages, rowSources, weightStride, pageStride, tailStride, fetch, fetchAivs));
}
