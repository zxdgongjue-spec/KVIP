#include <acl/acl.h>

#include "round_schedule.h"
#include "terminal_policy.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs);

extern "C" uint32_t aclrtlaunch_lifetch_v2_wave_plan(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs, uint64_t packedPlan);

extern "C" uint32_t aclrtlaunch_lifetch_v2_joint_plan(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs,
    uint64_t packedPlan, uint64_t owners0, uint64_t owners1);

extern "C" uint32_t aclrtlaunch_lifetch_v2_terminal_trial(
    uint32_t blockDim, void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs,
    uint64_t packedPlan, uint64_t owners0, uint64_t owners1, uint32_t mode);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history);

namespace {
// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags on the same stream.
int Launch(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs,
    uint64_t packedPlan, bool explicitOwners, uint64_t owners0, uint64_t owners1,
    uint32_t terminalMode = 0) {
    lifetchv2::RoundSchedule schedule;
    if (!bindings || !history || history % 128 || history > 524288 || cubeCores > 32) {
        return ACL_ERROR_INVALID_PARAM;
    }
    const bool valid = explicitOwners
        ? lifetchv2::MakeJointRoundSchedule(batch, batchPerRound, cubeCores, postAivs,
              schedule, packedPlan, owners0, owners1)
        : lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule, packedPlan);
    if (!valid) {
        return ACL_ERROR_INVALID_PARAM;
    }
    constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
    const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
        batch, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, batch, history);
    if (result != ACL_SUCCESS) {
        return result;
    }
    if (terminalMode) {
        return static_cast<int>(aclrtlaunch_lifetch_v2_terminal_trial(
            cubeCores, stream, bindings, batch, batchPerRound, history, postAivs,
            packedPlan, owners0, owners1, terminalMode));
    }
    if (explicitOwners) {
        return static_cast<int>(aclrtlaunch_lifetch_v2_joint_plan(
            cubeCores, stream, bindings, batch, batchPerRound, history, postAivs, packedPlan, owners0, owners1));
    }
    if (packedPlan) {
        return static_cast<int>(aclrtlaunch_lifetch_v2_wave_plan(
            cubeCores, stream, bindings, batch, batchPerRound, history, postAivs, packedPlan));
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2(
        cubeCores, stream, bindings, batch, batchPerRound, history, postAivs));
}
}  // namespace

extern "C" int lifetch_v2_launch(
    void* stream, void* bindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs) {
    return Launch(stream, bindings, batch, batchPerRound, history, cubeCores, postAivs, 0, false, 0, 0);
}

extern "C" int lifetch_v2_launch_wave_plan(
    void* stream, void* bindings, uint32_t batch, uint32_t batchPerRound,
    uint32_t history, uint32_t cubeCores, uint32_t postAivs, uint64_t packedPlan) {
    return Launch(stream, bindings, batch, batchPerRound, history, cubeCores, postAivs, packedPlan, false, 0, 0);
}

extern "C" int lifetch_v2_launch_joint_plan(
    void* stream, void* bindings, uint32_t batch, uint32_t batchPerRound,
    uint32_t history, uint32_t cubeCores, uint32_t postAivs,
    uint64_t packedPlan, uint64_t owners0, uint64_t owners1) {
    if (history != 131072) return ACL_ERROR_INVALID_PARAM;
    return Launch(stream, bindings, batch, batchPerRound, history, cubeCores, postAivs,
        packedPlan, true, owners0, owners1);
}

extern "C" int lifetch_v2_launch_terminal_trial(
    void* stream, void* bindings, uint32_t batch, uint32_t batchPerRound,
    uint32_t history, uint32_t cubeCores, uint32_t postAivs,
    uint64_t packedPlan, uint64_t owners0, uint64_t owners1, uint32_t mode) {
    if (history != 131072 || !lifetchv2::ValidTerminalTrial(mode)) return ACL_ERROR_INVALID_PARAM;
    return Launch(stream, bindings, batch, batchPerRound, history, cubeCores, postAivs,
        packedPlan, true, owners0, owners1, mode);
}
