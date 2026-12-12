#pragma once

// Each graph row owns one prefix word. Zero means the row has not
// reserved its descriptor range. The high bit carries an earlier failure.
constexpr uint32_t kGatherControlLine = 27;
constexpr uint32_t kGatherFailed = 1U << 31;

// Round bindings are immutable for the graph lifetime. Look ahead only on
// list entry, never waiting for future score or Post work to finish.
__aicore__ inline uint32_t ExportListEndRow(const lifetchv2::RoundSchedule& schedule,
    const __gm__ lifetchv2::RoundExportBinding* table, uint32_t round, uint32_t endRound) {
    const uint64_t gather = table[round].gather;
    uint32_t end = round + 1;
    while (end < endRound && table[end].gather == gather) ++end;
    return schedule.PastLastRow(end);
}

__aicore__ inline bool SplitsExportList(const __gm__ lifetchv2::RoundExportBinding* table,
    uint32_t first, uint32_t end, uint32_t rounds) {
    return (first && table[first - 1].gather == table[first].gather) ||
        (end < rounds && table[end - 1].gather == table[end].gather);
}

// The immutable table lives on the device. If a range cuts a list, fail its
// rows and publish an empty count before waking consumers waiting for it.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void FailExportList(
    __gm__ uint32_t* status, __gm__ uint32_t* misses, __gm__ uint32_t* state,
    uint32_t first, uint32_t end, __gm__ uint32_t* count, __gm__ uint64_t* ready, uint64_t tick) {
    if (AscendC::Simt::GetThreadIdx() != 0) return;
    for (uint32_t row = first; row < end; ++row) {
        asc_stcg(status + row * kPostWords, uint32_t(lifetchv2::LiduStatus::SplitExportList));
        asc_stcg(misses + row * kPostWords, 0U);
        auto plan = state + row * kStateWords + lifetchv2::kGatherPrefixLine * kPostWords;
        asc_stcg(plan + lifetchv2::ExportFirst, 0U);
        asc_stcg(plan + lifetchv2::ExportCount, 0U);
        asc_stcg(plan + lifetchv2::ExportState, uint32_t(lifetchv2::ExportFailed));
    }
    asc_stcg(count, 0U);
    if (tick) asc_stwt(ready + 1, tick);
    asc_threadfence();
    asc_stwt(ready, uint64_t{1});
    asc_threadfence();
}

__simt_callee__ inline void StoreFollowerEntry(
    __gm__ uint32_t* indices, __gm__ uint32_t* offsets, __gm__ uint32_t* output,
    uint32_t index, uint32_t token, uint32_t slot, uint32_t pageBase, uint32_t slotBase,
    uint32_t slotStep, __gm__ int32_t* pages) {
    asc_stcg(indices + index, pageBase + token / 128);
    asc_stcg(offsets + index, (token % 128) * 656);
    asc_stcg(output + index, uint32_t(V2OutputSlot(pages, slot, slotBase, slotStep)));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void ReserveFollowerRow(
    __gm__ uint32_t* previous, __gm__ uint32_t* current, __ubuf__ uint32_t* result,
    uint32_t count, uint32_t capacity, bool failed) {
    if (AscendC::Simt::GetThreadIdx() != 0) return;
    const uint32_t prefix = previous ? asc_ldcg(previous) : 1U;
    result[0] = prefix;
    if (!prefix) return;
    const uint32_t start = (prefix & ~kGatherFailed) - 1;
    const bool overflow = !(prefix & kGatherFailed) && !failed && count > capacity - start;
    const bool skip = failed || overflow || (prefix & kGatherFailed);
    result[1] = start;
    result[2] = skip;
    result[3] = overflow;
    asc_stcg(current, skip ? prefix | kGatherFailed : prefix + count);
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void WriteFollowerGather(
    __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t count,
    __gm__ uint32_t* indices, __gm__ uint32_t* offsets, __gm__ uint32_t* output,
    uint32_t pageBase, uint32_t slotBase, uint32_t slotStep, __gm__ int32_t* pages,
    __gm__ uint32_t* complete, __gm__ uint32_t* last, uint32_t finalGroups,
    __gm__ uint32_t* publishedCount, uint32_t localTotal, __gm__ uint32_t* rowPlan, uint32_t first, bool failed) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    if (count) {
        for (uint32_t i = thread; i < count; i += 256) {
            const uint32_t token = asc_ldcg(tokens + i);
            const uint32_t slot = asc_ldcg(slots + i);
            StoreFollowerEntry(indices, offsets, output, i, token, slot, pageBase, slotBase, slotStep, pages);
        }
        asc_threadfence();
        asc_syncthreads();
    }
    if (!thread) {
        if (rowPlan) {
            asc_stcg(rowPlan + lifetchv2::ExportFirst, first);
            asc_stcg(rowPlan + lifetchv2::ExportCount, count);
            asc_threadfence();
            asc_stcg(rowPlan + lifetchv2::ExportState,
                uint32_t(failed ? lifetchv2::ExportFailed : lifetchv2::ExportReady));
            asc_threadfence();
        }
        if (finalGroups == 1) {
            asc_stcg(publishedCount, localTotal);
            asc_threadfence();
        } else if (finalGroups && asc_atomic_add(complete, 1U) + 1 == finalGroups) {
            asc_threadfence();
            const uint32_t prefix = asc_ldcg(last);
            asc_stcg(publishedCount, prefix && !(prefix & kGatherFailed) ? prefix - 1 : 0U);
            asc_threadfence();
        }
    }
}

// The completion counter and the bounded cursor belong to this chunk.
// The cursor's high bit poisons the final published count on any row error.
// Reservation, writes and completion take one SIMT call per row.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void WriteUnorderedExport(
    __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t count, bool failed,
    __gm__ uint32_t* indices, __gm__ uint32_t* offsets, __gm__ uint32_t* output, uint32_t capacity,
    uint32_t pageBase, uint32_t slotBase, uint32_t step, __gm__ int32_t* pages,
    __gm__ uint32_t* control, uint32_t finalGroups, __gm__ uint32_t* publishedCount,
    __gm__ uint32_t* rowPlan, __ubuf__ uint32_t* result) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    auto cursor = control + 1;
    if (!thread) {
        uint32_t first = 0;
        bool overflow = false;
        if (failed) {
            asc_atomic_or(cursor, kGatherFailed);
        } else {
            const uint32_t limit = capacity < kGatherFailed ? capacity : kGatherFailed - 1;
            uint32_t start = asc_ldcg(cursor);
            while (!(start & kGatherFailed)) {
                if (start > limit || count > limit - start) {
                    asc_atomic_or(cursor, kGatherFailed);
                    overflow = true;
                    break;
                }
                if (!count) break;
                const uint32_t observed = asc_atomic_cas(cursor, start, start + count);
                if (observed == start) {
                    first = start;
                    break;
                }
                start = observed;
            }
            failed = overflow || (start & kGatherFailed);
        }
        result[0] = first;
        result[1] = failed;
        result[2] = overflow;
        asc_threadfence_block();
    }
    asc_syncthreads();
    const uint32_t first = result[0];
    const uint32_t written = result[1] ? 0U : count;
    for (uint32_t i = thread; i < written; i += 256) {
        StoreFollowerEntry(indices, offsets, output, first + i, asc_ldcg(tokens + i), asc_ldcg(slots + i),
                           pageBase, slotBase, step, pages);
    }
    asc_threadfence();
    asc_syncthreads();
    if (!thread) {
        asc_stcg(rowPlan + lifetchv2::ExportFirst, first);
        asc_stcg(rowPlan + lifetchv2::ExportCount, written);
        asc_threadfence();
        asc_stcg(rowPlan + lifetchv2::ExportState,
                 uint32_t(result[1] ? lifetchv2::ExportFailed : lifetchv2::ExportReady));
        asc_threadfence();
        if (finalGroups && asc_atomic_add(control, 1U) + 1 == finalGroups) {
            asc_threadfence();
            const uint32_t total = asc_ldcg(cursor);
            asc_stcg(publishedCount, total & kGatherFailed ? 0U : total);
            asc_threadfence();
        }
    }
}

__aicore__ inline uint32_t BuildFollowerRow(
    const lifetchv2::GatherBindings& gather, __gm__ uint32_t* state,
    __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t row, uint32_t rows,
    uint32_t owner, uint32_t outputBase, uint32_t step, __gm__ int32_t* pages, uint32_t count, uint32_t status,
    uint32_t finalGroups, uint32_t* localPrefix, bool exportOnly,
    AscendC::LocalTensor<uint32_t> scratch, bool unorderedRows = false) {
    using namespace AscendC;
    auto first = state + lifetchv2::kGatherPrefixLine * kPostWords;
    const uint32_t pageBase = (owner * gather.layerGroups + gather.ownerGroup) * gather.qcap;
    if (unorderedRows && !localPrefix) {
        Simt::VF_CALL<WriteUnorderedExport>(Simt::Dim3{256,1,1}, tokens, slots, count, status != 0,
            reinterpret_cast<__gm__ uint32_t*>(gather.indices), reinterpret_cast<__gm__ uint32_t*>(gather.offsets),
            reinterpret_cast<__gm__ uint32_t*>(gather.outputIndices), gather.capacity, pageBase, outputBase,
            step, pages, state + kGatherControlLine * kPostWords, finalGroups,
            reinterpret_cast<__gm__ uint32_t*>(gather.count), first + row * kStateWords,
            reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr()));
        PipeBarrier<PIPE_ALL>();
        return scratch.GetValue(2);
    }
    uint32_t at;
    bool skip, overflow;
    if (localPrefix) {
        const uint32_t prefix = *localPrefix;
        at = prefix & ~kGatherFailed;
        overflow = !(prefix & kGatherFailed) && !status && count > gather.capacity - at;
        skip = status || overflow || (prefix & kGatherFailed);
        *localPrefix = skip ? prefix | kGatherFailed : at + count;
    } else {
        auto current = first + row * kStateWords;
        auto result = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
        do {
            Simt::VF_CALL<ReserveFollowerRow>(Simt::Dim3{32,1,1},
                row ? current - kStateWords : nullptr, current, result, count, gather.capacity, status != 0);
            PipeBarrier<PIPE_ALL>();
        } while (!scratch.GetValue(0));
        overflow = scratch.GetValue(3) != 0;
        at = scratch.GetValue(1);
        skip = scratch.GetValue(2) != 0;
    }
    Simt::VF_CALL<WriteFollowerGather>(Simt::Dim3{256,1,1}, tokens, slots,
        skip ? 0U : count,
        reinterpret_cast<__gm__ uint32_t*>(gather.indices) + at,
        reinterpret_cast<__gm__ uint32_t*>(gather.offsets) + at,
        reinterpret_cast<__gm__ uint32_t*>(gather.outputIndices) + at,
        pageBase, outputBase, step, pages, state + kGatherControlLine * kPostWords,
        first + (rows - 1) * kStateWords, finalGroups, reinterpret_cast<__gm__ uint32_t*>(gather.count),
        skip ? 0U : at + count, exportOnly ? first + row * kStateWords : nullptr, at, skip);
    PipeBarrier<PIPE_ALL>();
    return overflow;
}

// Compact exports resolve a logical page once in Post, before the existing
// four-Q validation join. Never issue a GET for a failed list. In particular,
// a failure discovered *after* prefix reservation must still poison the count.
struct PreResolvedRow {
    uint32_t first{};
    uint32_t error{};
    bool skip{};
};

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void WritePreResolvedEntries(
    __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t count,
    __gm__ uint64_t* blocks, __gm__ uint32_t* packed, __gm__ uint64_t* addresses, __gm__ uint8_t* valid,
    uint64_t tableCapacity, uint32_t pageBase, uint32_t sourcePages, uint32_t slotBase, uint32_t step,
    __gm__ int32_t* pages, uint32_t resident, uint64_t outputCapacity, __ubuf__ uint32_t* result) {
    constexpr uint32_t pageTokens = 128, tokenBytes = 656;
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 256) {
        const uint32_t token = asc_ldcg(tokens + i);
        const uint32_t slot = asc_ldcg(slots + i);
        const uint32_t page = token / pageTokens;
        const uint64_t index = uint64_t(pageBase) + page;
        if (page >= sourcePages || index >= tableCapacity || slot >= resident ||
            !asc_ldcg(valid + index)) {
            asc_atomic_or(result, kGatherFailed);
            continue;
        }
        const uint64_t block = asc_ldcg(addresses + index);
        const uint64_t dst = V2OutputSlot(pages, slot, slotBase, step);
        if (!block || block > UINT64_MAX - pageTokens * tokenBytes ||
            dst >= outputCapacity || dst >= lifetchv2::kPackedSlotLimit) {
            asc_atomic_or(result, kGatherFailed);
            continue;
        }
        asc_stcg(blocks + i, block);
        asc_stcg(packed + i, (uint32_t(dst) << 7) | (token % pageTokens));
    }
    asc_threadfence();
}

__aicore__ inline PreResolvedRow PreparePreResolvedRow(
    const __gm__ lifetchv2::PreResolvedGatherBindings* desc, __gm__ uint32_t* state,
    __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t row, uint32_t owner,
    uint32_t outputBase, uint32_t step, __gm__ int32_t* pages, uint32_t resident, uint32_t count,
    uint32_t status, bool persistent, AscendC::LocalTensor<uint32_t> scratch) {
    using namespace AscendC;
    using namespace lifetchv2;
    constexpr uint32_t invalid = static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
    PreResolvedRow plan{};
    const __gm__ GatherBindings* g = &desc->output.gather;
    const uint64_t flags = desc->output.outputCapacity;
    const uint64_t group = uint64_t(owner) * g->layerGroups + g->ownerGroup;
    const uint64_t halfBytes = uint64_t(g->capacity) * sizeof(uint32_t);
    if (!persistent || (flags & kExportUnorderedRows) || !(flags & kExportPreResolved) ||
        !g->indices || g->indices % 8 || g->indices > UINT64_MAX - 2 * halfBytes ||
        g->offsets != g->indices + halfBytes || !g->outputIndices || g->outputIndices % 4 ||
        !g->capacity || g->capacity > INT32_MAX || !g->qcap || g->ownerGroup >= g->layerGroups ||
        group >= (uint64_t(INT32_MAX) + 1) / g->qcap || !step || step >= kPackedSlotLimit ||
        !desc->addresses || desc->addresses % 8 || !desc->valid || !desc->tableCapacity ||
        desc->tableCapacity > UINT32_MAX) {
        plan.error = invalid;
    }
    auto current = state + kGatherPrefixLine * kPostWords + row * kStateWords;
    auto result = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
    do {
        Simt::VF_CALL<ReserveFollowerRow>(Simt::Dim3{32,1,1},
            row ? current - kStateWords : nullptr, current, result, count, g->capacity, status || plan.error);
        PipeBarrier<PIPE_ALL>();
    } while (!scratch.GetValue(0));
    plan.first = scratch.GetValue(1);
    plan.skip = scratch.GetValue(2);
    if (scratch.GetValue(3)) plan.error = static_cast<uint32_t>(LiduStatus::GatherCapacity);
    if (!plan.skip && count) {
        // The reservation returned a non-poisoned prefix in result[0].
        // Reuse its high bit to collect validation failures across SIMT lanes.
        Simt::VF_CALL<WritePreResolvedEntries>(Simt::Dim3{256,1,1}, tokens, slots, count,
            reinterpret_cast<__gm__ uint64_t*>(g->indices) + plan.first,
            reinterpret_cast<__gm__ uint32_t*>(g->outputIndices) + plan.first,
            reinterpret_cast<__gm__ uint64_t*>(desc->addresses), reinterpret_cast<__gm__ uint8_t*>(desc->valid),
            desc->tableCapacity, uint32_t(group * g->qcap), g->qcap, outputBase, step, pages, resident,
            flags & ~kExportPreResolved, result);
        PipeBarrier<PIPE_ALL>();
        if (scratch.GetValue(0) & kGatherFailed) plan.error = invalid;
    }
    return plan;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PublishPreResolvedRow(
    __gm__ uint32_t* state, uint32_t row, uint32_t rows, uint32_t first, uint32_t count,
    bool failed, uint32_t finalGroups, __gm__ uint32_t* publishedCount) {
    if (AscendC::Simt::GetThreadIdx() != 0) return;
    auto control = state + kGatherControlLine * kPostWords;
    auto prefix = state + lifetchv2::kGatherPrefixLine * kPostWords;
    auto plan = prefix + row * kStateWords;
    if (failed) asc_atomic_or(control + 3, kGatherFailed);
    asc_stcg(plan + lifetchv2::ExportFirst, first);
    asc_stcg(plan + lifetchv2::ExportCount, failed ? 0U : count);
    asc_threadfence();
    asc_stcg(plan + lifetchv2::ExportState, uint32_t(failed ? lifetchv2::ExportFailed : lifetchv2::ExportReady));
    asc_threadfence();
    if (finalGroups && (finalGroups == 1 || asc_atomic_add(control, 1U) + 1 == finalGroups)) {
        asc_threadfence();
        const uint32_t end = asc_ldcg(prefix + (rows - 1) * kStateWords);
        asc_stcg(publishedCount, end && !(end & kGatherFailed) && !asc_ldcg(control + 3) ? end - 1 : 0U);
        asc_threadfence();
    }
}

// Each participating Q1 group signals once, after returning from its final
// descriptor call. At the last signal every group, including the count writer,
// has fenced its stores. Reuse a separate word in this round's control line.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void SignalExportRound(
    __gm__ uint32_t* arrivals, uint32_t groups, __gm__ uint64_t* ready, __ubuf__ uint32_t* stamp) {
    if (AscendC::Simt::GetThreadIdx() != 0) return;
    const bool last = groups == 1 || asc_atomic_add(arrivals, 1U) + 1 == groups;
    if (stamp) *stamp = last;
    if (last) {
        asc_threadfence();
        if (!stamp) {
            asc_stwt(ready, uint64_t{1});
            asc_threadfence();
        }
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PublishStampedRound(
    __gm__ uint64_t* ready, uint64_t tick) {
    if (AscendC::Simt::GetThreadIdx() != 0) return;
    asc_stwt(ready + 1, tick);
    asc_threadfence();
    asc_stwt(ready, uint64_t{1});
    asc_threadfence();
}

__aicore__ inline void FinishExportRound(__gm__ uint32_t* state, uint32_t finalGroups,
    __gm__ uint64_t* ready, bool traceRelease, AscendC::LocalTensor<uint32_t> scratch) {
    using namespace AscendC;
    if (ready && finalGroups) {
        auto stamp = traceRelease ? reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr()) : nullptr;
        Simt::VF_CALL<SignalExportRound>(Simt::Dim3{32,1,1},
            state + kGatherControlLine * kPostWords + 2, finalGroups, ready, stamp);
        PipeBarrier<PIPE_ALL>();
        if (stamp && scratch.GetValue(0)) {
            Simt::VF_CALL<PublishStampedRound>(Simt::Dim3{32,1,1}, ready, uint64_t(GetSystemCycle()));
            PipeBarrier<PIPE_ALL>();
        }
    }
}
