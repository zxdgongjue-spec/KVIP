#include <acl/acl.h>

#include "round_schedule.h"

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t blockDim, void* stream, void* bindings, void* gather, void* ownerState, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, void* fetch, uint32_t fetchAivs, uint32_t firstRound, uint32_t endRound);

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blockDim, void* stream, void* bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history, void* fetch, uint32_t fetchAivs, void* exportGather, uint32_t firstRow, void* rowCountPointers);

extern "C" uint32_t lifetch_v2_binding_words() {
    return 32;
}

// Bindings and workspaces remain at fixed addresses during captured replay.
// The reset kernel is captured on the same stream, giving each invocation fresh
// ready flags. Export can reserve the same scoring geometry as the AIV baseline
// by idling its Fetch lanes, or give those lanes back to scoring.
static int LaunchModel(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs,
    bool exportOnly, uint32_t firstRound, uint32_t roundCount, void* rowCountPointers = nullptr,
    bool perRoundGather = false, void* mixArgs = nullptr, bool resetBeforeFork = false, uint32_t hybridTickets = 0) {
    lifetchv2::RoundSchedule schedule;
    if ((rowSources && (!query || !weights || !scale || !pages || weightStride < 32 || !pageStride)) || tailStride < 2 || !bindings || !history || history % 128 || history > 524288 || cubeCores > 32 ||
        (exportOnly ? (!gather || fetch || fetchAivs > 48) : (!fetch || !fetchAivs || fetchAivs > 48)) ||
        !lifetchv2::MakeRoundSchedule(batch, batchPerRound, cubeCores, postAivs, schedule, fetchAivs)) {
        return ACL_ERROR_INVALID_PARAM;
    }
    if (perRoundGather && (!rowCountPointers ||
        reinterpret_cast<uintptr_t>(rowCountPointers) % alignof(uint64_t) ||
        reinterpret_cast<uintptr_t>(gather) % alignof(uint64_t))) return ACL_ERROR_INVALID_PARAM;
    const uint32_t rounds = schedule.RoundCount();
    if (firstRound >= rounds || roundCount > rounds - firstRound) return ACL_ERROR_INVALID_PARAM;
    const uint32_t endRound = roundCount ? firstRound + roundCount : rounds;
    // A graph of ordered chunks launches one full-batch reset before its first MIX.
    // Independent ranges keep their own reset and never touch neighboring rows.
    if (!resetBeforeFork && (!rowCountPointers || firstRound == 0)) {
        const uint32_t firstRow = schedule.FirstRow(firstRound);
        const uint32_t rows = rowCountPointers ? batch : schedule.PastLastRow(endRound) - firstRow;
        constexpr uint32_t wordsPerFlag = sizeof(uint64_t) / sizeof(uint32_t);
        const uint32_t result = aclrtlaunch_lifetch_v2_reset_ready(
            rows, stream, bindings, schedule.ReadyWord(1, 0) * wordsPerFlag, rows, history, fetch, fetchAivs,
            exportOnly && !rowCountPointers ? gather : nullptr, firstRow, rowCountPointers);
        if (result != ACL_SUCCESS) return result;
    }
    return static_cast<int>(aclrtlaunch_lifetch_v2(
        cubeCores, stream, bindings, gather, ownerState, batch, batchPerRound, history, postAivs,
        query, weights, scale, pages, rowSources, weightStride, pageStride, tailStride,
        mixArgs ? mixArgs : fetch, fetchAivs, firstRound, endRound |
        (perRoundGather ? lifetchv2::kPerRoundGather : 0U) | (mixArgs ? lifetchv2::kMixCcu : 0U) |
        (hybridTickets << lifetchv2::kHybridShift)));
}

extern "C" int lifetch_v2_launch_model_fetch(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs) {
    return LaunchModel(stream, bindings, gather, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs, fetch, fetchAivs, false, 0, 0);
}

extern "C" int lifetch_v2_launch_model_export(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs) {
    return LaunchModel(stream, bindings, gather, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs, fetch, fetchAivs, true, 0, 0);
}

// Each block owns a gather binding, descriptor columns and count. ScoreBindings
// and owner/model views retain the original full-batch coordinates.
extern "C" int lifetch_v2_launch_model_export_rounds(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs,
    uint32_t firstRound, uint32_t roundCount) {
    if (!roundCount) return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, gather, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, firstRound, roundCount);
}

// Capture disjoint, consecutive round ranges on one producer stream, starting at round 0.
// The batch-length GM table holds each chunk's uint32 count address at its first row
// and zero at other rows. Keep it and all counts alive through the final consumer join.
extern "C" int lifetch_v2_launch_model_export_chunk(
    void* stream, void* bindings, void* gather, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs,
    uint32_t firstRound, uint32_t roundCount, void* rowCountPointers) {
    if (!roundCount || !rowCountPointers || reinterpret_cast<uintptr_t>(rowCountPointers) % alignof(uint64_t))
        return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, gather, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, firstRound, roundCount, rowCountPointers);
}

// One full reset and one persistent MIX. Contiguous score rounds may share a
// GET list. rowCountPointers holds its count address at the list's first row
// only. The consumer waits once per list while later rounds keep scoring.
extern "C" int lifetch_v2_launch_model_export_persistent(
    void* stream, void* bindings, void* roundGathers, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, void* rowCountPointers) {
    return LaunchModel(stream, bindings, roundGathers, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, 0, 0, rowCountPointers, true);
}

#if defined(LIFETCH_V2_MIX_CCU)
extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_mix_ccu(
    uint32_t blockDim, void* stream, void* mixArgs, void* ready);
extern "C" uint32_t aclrtlaunch_lifetch_v2_release_mix_ccu(
    uint32_t blockDim, void* stream, void* mixArgs, void* control);
extern "C" uint32_t aclrtlaunch_lifetch_v2_prefill_post(
    uint32_t blockDim, void* stream, void* mixArgs);
extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_mix_all(
    uint32_t blockDim, void* stream, void* bindings, void* rowCountPointers, void* mixArgs, void* ready,
    uint32_t rows, uint32_t rounds, uint32_t history, uint32_t wordsPerRow, uint32_t parts);

// Populate an already captured consumer-only graph, outside the timed replay.
extern "C" int lifetch_v2_prefill_post(void* stream, void* mixArgs, uint32_t groups) {
    if (!mixArgs || reinterpret_cast<uintptr_t>(mixArgs) % alignof(uint64_t) ||
        (groups != 1 && groups != 5)) return ACL_ERROR_INVALID_PARAM;
    return static_cast<int>(aclrtlaunch_lifetch_v2_prefill_post(groups, stream, mixArgs));
}

// Enqueue before the graph forks to the CCU streams on every replay.
extern "C" int lifetch_v2_reset_mix_ccu(void* stream, void* mixArgs, void* ready, uint32_t rounds) {
    if (!mixArgs || reinterpret_cast<uintptr_t>(mixArgs) % alignof(uint64_t) ||
        !ready || reinterpret_cast<uintptr_t>(ready) % 128 || !rounds || rounds > lifetchv2::kMaxBatch)
        return ACL_ERROR_INVALID_PARAM;
    return static_cast<int>(aclrtlaunch_lifetch_v2_reset_mix_ccu(rounds, stream, mixArgs, ready));
}

// This full-batch reset and the matching after_reset producer must be captured
// on the same stream, with both CCU forks between them. Each round owns a gate.
static int ResetMix(void* stream, void* bindings, void* rowCountPointers, void* mixArgs, void* ready,
    uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t cubeCores, bool hybrid) {
    if (!bindings || !rowCountPointers || !mixArgs || !ready ||
        reinterpret_cast<uintptr_t>(bindings) % alignof(uint64_t) ||
        reinterpret_cast<uintptr_t>(rowCountPointers) % alignof(uint64_t) ||
        reinterpret_cast<uintptr_t>(mixArgs) % alignof(uint64_t) || reinterpret_cast<uintptr_t>(ready) % 128 ||
        !batch || batch > lifetchv2::kMaxBatch || !batchPerRound || !history || history % 128 ||
        history > 524288 || !cubeCores || cubeCores > 32) return ACL_ERROR_INVALID_PARAM;
    const uint32_t rounds = 1 + (batch - 1) / batchPerRound;
    const uint32_t vectors = cubeCores * lifetchv2::kVectorsPerCube;
    const uint32_t words = vectors * lifetchv2::kReadyWords * (sizeof(uint64_t) / sizeof(uint32_t));
    const uint32_t parts = vectors >= 3 * batch ? 3 : vectors >= 2 * batch ? 2 : 1;
    return static_cast<int>(aclrtlaunch_lifetch_v2_reset_mix_all(batch * parts, stream, bindings,
        rowCountPointers, mixArgs, ready, batch, rounds, history, words,
        parts | (hybrid ? lifetchv2::kHybridReset : 0U)));
}

extern "C" int lifetch_v2_reset_mix_all(void* stream, void* bindings, void* rowCountPointers,
    void* mixArgs, void* ready, uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t cubeCores) {
    return ResetMix(stream, bindings, rowCountPointers, mixArgs, ready, batch, batchPerRound, history, cubeCores, false);
}

// Reset FIFO and gates in one pre-fork task, without resetting live SQ/CQ
// cursors or the second cache line of per-lease cumulative counters.
extern "C" int lifetch_v2_reset_hybrid(void* stream, void* bindings, void* fetch,
    void* mixArgs, void* ready, uint32_t batch, uint32_t leaseRows, uint32_t history, uint32_t cubeCores) {
    if (leaseRows != 4 || !lifetchv2::HybridGeometry(batch, 2, cubeCores, 16, 4, 1)) return ACL_ERROR_INVALID_PARAM;
    return ResetMix(stream, bindings, fetch, mixArgs, ready, batch, leaseRows, history, cubeCores, true);
}

extern "C" int lifetch_v2_launch_model_hybrid_after_reset(
    void* stream, void* bindings, void* hybrid, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, uint32_t tickets) {
    if (!lifetchv2::HybridGeometry(batch, batchPerRound, cubeCores, postAivs, fetchAivs, tickets) ||
        !hybrid || (reinterpret_cast<uintptr_t>(hybrid) | reinterpret_cast<uintptr_t>(fetch)) % alignof(uint64_t))
        return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, hybrid, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, false, 0, 0, nullptr, false, nullptr, true, tickets);
}

static bool ValidMix(void* args, uint32_t fetchAivs, uint32_t cubeCores, uint32_t postAivs, uint32_t batchPerRound) {
    const bool postCcu = !fetchAivs && cubeCores == 32 && postAivs == 16 && batchPerRound == 4;
    return args && !(reinterpret_cast<uintptr_t>(args) % alignof(uint64_t)) && (postCcu || fetchAivs == 2);
}

// mixArgs contains one device CcuResolveArgs per round, backed by distinct
// graph leases. Reserve two vectors for the standalone resolver or let the
// four Post groups produce the four worker lists while processing their rows.
extern "C" int lifetch_v2_launch_model_export_mix_ccu(
    void* stream, void* bindings, void* roundGathers, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, void* rowCountPointers,
    void* mixArgs) {
    if (!ValidMix(mixArgs, fetchAivs, cubeCores, postAivs, batchPerRound))
        return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, roundGathers, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, 0, 0, rowCountPointers, true, mixArgs);
}

extern "C" int lifetch_v2_launch_model_export_mix_ccu_after_reset(
    void* stream, void* bindings, void* roundGathers, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, void* rowCountPointers,
    void* mixArgs) {
    if (!ValidMix(mixArgs, fetchAivs, cubeCores, postAivs, batchPerRound))
        return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, roundGathers, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, 0, 0, rowCountPointers, true, mixArgs, true);
}

// Score two real rows at a time. The export and MIX tables have batch/4
// entries, one per four-row CCU lease. Capture reset_mix_all(..., batch,
// 4, ...) before the fork. Count pointers remain indexed by absolute row.
extern "C" int lifetch_v2_launch_model_export_mix_ccu_paired_after_reset(
    void* stream, void* bindings, void* roundGathers, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, void* rowCountPointers,
    void* mixArgs) {
    if (!lifetchv2::PairedPostGeometry(batch, batchPerRound, cubeCores, postAivs, fetchAivs) ||
        !mixArgs || reinterpret_cast<uintptr_t>(mixArgs) % alignof(uint64_t))
        return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, roundGathers, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, 0, 0, rowCountPointers, true, mixArgs, true);
}
#endif

// Diagnostic only, for a captured consumer with five prefilled Post leases.
extern "C" int lifetch_v2_release_mix_ccu(void* stream, void* mixArgs, void* control) {
#if defined(LIFETCH_V2_MIX_CCU)
    if (!mixArgs || reinterpret_cast<uintptr_t>(mixArgs) % alignof(uint64_t) ||
        !control || reinterpret_cast<uintptr_t>(control) % 64) return ACL_ERROR_INVALID_PARAM;
    return static_cast<int>(aclrtlaunch_lifetch_v2_release_mix_ccu(1, stream, mixArgs, control));
#else
    (void)stream;
    (void)mixArgs;
    (void)control;
    return ACL_ERROR_INVALID_PARAM;
#endif
}

// Both endpoints must fall between GET lists in the immutable full-batch table.
// Only the segment starting at round zero resets the shared row state and counts.
extern "C" int lifetch_v2_launch_model_export_persistent_range(
    void* stream, void* bindings, void* roundGathers, void* ownerState, void* query, void* weights,
    void* scale, void* pages, void* rowSources, uint32_t weightStride, uint32_t pageStride,
    uint32_t tailStride, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t cubeCores, uint32_t postAivs, void* fetch, uint32_t fetchAivs, void* rowCountPointers,
    uint32_t firstRound, uint32_t roundCount) {
    if (!roundCount) return ACL_ERROR_INVALID_PARAM;
    return LaunchModel(stream, bindings, roundGathers, ownerState, query, weights, scale, pages, rowSources,
        weightStride, pageStride, tailStride, batch, batchPerRound, history, cubeCores, postAivs,
        fetch, fetchAivs, true, firstRound, roundCount, rowCountPointers, true);
}
