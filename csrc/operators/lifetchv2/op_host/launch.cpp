#include <acl/acl.h>

#include "round_schedule.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, void* gather, void* ownerState, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history);

extern "C" uint32_t aclrtlaunch_lifetch_v2_bs32_w8(
    uint32_t blockDim, void* stream, void* bindings);

extern "C" uint32_t lifetch_v2_binding_words() {
    return 32;
}

// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags on the same stream.
extern "C" int lifetch_v2_launch_model(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    lifetchv2::RoundSchedule schedule;
    if ((rowSources && (!query || !weights || !scale || !pages || weightStride < 32 || !pageStride)) || tailStride < 2 || !bindings || !history || history % 128 || history > 524288 || cubeCores > 32 ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        batch, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, batch, history);
    if (result != ACL_SUCCESS) {
        return result;
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2(
        cubeCores, stream, bindings, gather, ownerState, batch, batchPerRound, history, postAivs,
        query, weights, scale, pages, rowSources, weightStride, pageStride, tailStride));
}

extern "C" int lifetch_v2_launch_service(
    void* stream, void* bindings, void* gather, void* ownerState, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    return lifetch_v2_launch_model(stream, bindings, gather, ownerState, nullptr, nullptr, nullptr,
        nullptr, nullptr, 32, 0, 2, batch, batchPerRound, history, cubeCores, postAivs);
}

extern "C" int lifetch_v2_launch_with_gather(
    void* stream, void* bindings, void* gather, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    return lifetch_v2_launch_service(stream, bindings, gather, nullptr, batch,
        batchPerRound, history, cubeCores, postAivs);
}

extern "C" int lifetch_v2_launch(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    return lifetch_v2_launch_with_gather(stream, bindings, nullptr, batch,
        batchPerRound, history, cubeCores, postAivs);
}

// Dense standalone launch with one Jetty and one template per Post lane.
extern "C" int lifetch_v2_launch_bs32_w8(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    lifetchv2::RoundSchedule schedule;
    if (!bindings || !lifetchv2::IsBs32W8Geometry(batch, batchPerRound, history, cubeCores, postAivs) ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        batch, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, batch, history);
    if (result != ACL_SUCCESS) {
        return result;
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2_bs32_w8(cubeCores, stream, bindings));
}
