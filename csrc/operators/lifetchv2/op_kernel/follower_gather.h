#pragma once

// Each graph row owns one prefix word. Zero means the row has not
// reserved its descriptor range. The high bit carries an earlier failure.
constexpr uint32_t kGatherControlLine = 27;
constexpr uint32_t kGatherFailed = 1U << 31;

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
