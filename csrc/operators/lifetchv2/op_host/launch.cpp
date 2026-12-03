#include <acl/acl.h>

#include "round_schedule.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* ready, uint32_t wordsPerRound, uint32_t rounds);

// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags on the same stream.
extern "C" int lifetch_v2_launch(
    void* stream, void* bindings, void* ready, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores) {
    lifetchv2::RoundSchedule schedule;
    if (!bindings || !ready || !history || history > 524288 || cubeCores > 32 ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, schedule)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    const uint32_t rounds = schedule.RoundCount();
    const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        rounds, stream, ready, schedule.ReadyWord(1, 0) * wordsPerFlag, rounds);
    if (result != ACL_SUCCESS) {
        return result;
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2(
        cubeCores, stream, bindings, batch, batchPerRound, history));
}
