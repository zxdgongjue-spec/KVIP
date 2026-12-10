#include <acl/acl.h>

#include "round_schedule.h"
#include "post_group_lpt.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs,
    uint32_t postGroupPolicy);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history);

extern "C" uint32_t aclrtlaunch_lifetch_v2_prefetch(
    uint32_t blockDim, void* stream, void* bindings, void* prefetchBindings,
    uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t postAivs);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_prefetch(
    uint32_t blockDim, void* stream, void* prefetchBindings, uint32_t rows, uint32_t history);

// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags on the same stream.
namespace {
int LaunchLifetchV2(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores,
    uint32_t postAivs, uint32_t postGroupPolicy) {
    lifetchv2::RoundSchedule schedule;
    if (!bindings || !history || history % 128 || history > 524288 ||
        cubeCores > 32 ||
        postGroupPolicy > static_cast<uint32_t>(lifetchv2::PostGroupPolicy::SecondSlotLpt) ||
        (postGroupPolicy == static_cast<uint32_t>(lifetchv2::PostGroupPolicy::SecondSlotLpt) &&
            (batch != lifetchv2::kPostGroupLptRowCount ||
             (batchPerRound != lifetchv2::kPostGroupLptGroupCount &&
              batchPerRound != lifetchv2::kPostGroupLptRowCount) ||
             postAivs != lifetchv2::kPostGroupLptGroupCount * lifetchv2::kScoreMaxQueries)) ||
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
        cubeCores, stream, bindings, batch, batchPerRound, history, postAivs,
        postGroupPolicy));
}
}  // namespace

// Backward-compatible entry point: legacy callers always retain RR.
extern "C" int lifetch_v2_launch(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    return LaunchLifetchV2(stream, bindings, batch, batchPerRound, history,
        cubeCores, postAivs,
        static_cast<uint32_t>(lifetchv2::PostGroupPolicy::RoundRobin));
}

// Explicit policy entry point used only by the Host16 Second Slot experiment.
extern "C" int lifetch_v2_launch_policy(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores,
    uint32_t postAivs, uint32_t postGroupPolicy) {
    return LaunchLifetchV2(stream, bindings, batch, batchPerRound, history,
        cubeCores, postAivs, postGroupPolicy);
}

extern "C" int lifetch_v2_prefetch_launch(
    void* stream, void* bindings, void* prefetchBindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    lifetchv2::RoundSchedule schedule;
    if (!bindings || !prefetchBindings || !history || history % 128 || history > 524288 ||
        cubeCores > 32 ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        batch, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, batch, history);
    if (result != ACL_SUCCESS) {
        return static_cast<int>(result);
    }
    result = aclrtlaunch_lifetch_v2_reset_prefetch(
        batch, stream, prefetchBindings, batch, history);
    if (result != ACL_SUCCESS) {
        return static_cast<int>(result);
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2_prefetch(
        cubeCores, stream, bindings, prefetchBindings,
        batch, batchPerRound, history, postAivs));
}
