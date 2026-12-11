#pragma once

#include "urma/queue_ledger.h"

// Included by score.cpp's device implementation.
constexpr uint32_t kReadyThreads = 64;
constexpr uint32_t kTopK = lifetchv2::ScoreTopK::kCount;
constexpr uint32_t kPostWords = lifetchv2::kPostLineWords;

// Four Q lanes publish private results and claim a dense row-wide miss list.
// Prefetch uses Q0 for its service path; Prefetch-OFF FinalMiss can be split
// across the four Q lanes' exclusive Jettys.
__simt_vf__ __aicore__ LAUNCH_BOUND(kReadyThreads) inline void ReadScoreReady(
    __gm__ uint64_t* flags, uint32_t producers, __ubuf__ uint64_t* clocks, bool trace, uint64_t activeMask) {
    const uint32_t producer = AscendC::Simt::GetThreadIdx();
    const bool active = producer < producers && (activeMask & (uint64_t{1} << producer));
    auto line = flags + producer * lifetchv2::kReadyWords;
    const bool ready = !active || asc_ldcg(line) != 0;
    const uint32_t mask = asc_ballot(ready);
    if (producer % 32 == 0) clocks[2 * producers + producer / 32] = mask;
    if (trace && active && ready) {
        clocks[2 * producer] = asc_ldcg(line + 1);
        clocks[2 * producer + 1] = asc_ldcg(line + 2);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void AwaitPostStage(
    __gm__ uint32_t* state, uint32_t stage, uint32_t lanes, __ubuf__ uint32_t* control) {
    const uint32_t lane = AscendC::Simt::GetThreadIdx();
    if (lane < lanes) {
        auto line = state + lane * kPostWords;
        const bool arrived = asc_ldcg(line + lifetchv2::Stage) >= stage;
        control[12 + lane] = arrived;
        if (arrived) {
            control[lane] = asc_ldcg(line + lifetchv2::Error);
            control[4 + lane] = asc_ldcg(line + lifetchv2::MissCount);
            control[8 + lane] = asc_ldcg(line + lifetchv2::CqError);
        }
    }
}

__aicore__ inline void WaitPost(__gm__ uint32_t* state, uint32_t stage, uint32_t lanes,
    AscendC::LocalTensor<uint32_t> control) {
    using namespace AscendC;
    // Return progress to scalar code on every poll. An empty SIMT polling
    // loop around a non-volatile GM read can be optimized away.
    uint32_t arrived;
    do {
        Simt::VF_CALL<AwaitPostStage>(Simt::Dim3{32,1,1}, state, stage, lanes,
            reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr()));
        PipeBarrier<PIPE_ALL>();
        arrived = 0;
        for (uint32_t lane = 0; lane < lanes; ++lane) arrived += control.GetValue(12 + lane);
    } while (arrived != lanes);
}

__aicore__ inline void PublishPost(__gm__ uint32_t* state, uint32_t stage,
    uint32_t error, uint32_t count, uint32_t cqError = 0) {
    using namespace AscendC;
    GlobalTensor<uint32_t> line;
    line.SetGlobalBuffer(state);
    line.SetValue(lifetchv2::Error, error);
    line.SetValue(lifetchv2::MissCount, count);
    line.SetValue(lifetchv2::CqError, cqError);
    line.SetValue(lifetchv2::Stage, stage);
    DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(line[0]);
}

#include "terminal_pack.h"

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PrepareV2Misses(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t length, uint32_t resident,
    __gm__ uint32_t* residentMap, __gm__ uint32_t* pendingMap,
    __ubuf__ uint32_t* input, __ubuf__ uint32_t* counter) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    const uint32_t lane = thread % 32;
    for (uint32_t base = thread - lane; base < valid; base += 512) {
        const uint32_t pos = base + lane;
        const bool active = pos < valid;
        const uint32_t token = active ? ids[pos] : 0;
        const bool validToken = active && token < length;
        uint32_t slot = validToken ? asc_ldcg(residentMap + token) : UINT32_MAX;
        if (validToken && slot >= resident) {
            const uint32_t pending = asc_ldcg(pendingMap + token);
            if (pending < resident) slot = pending;
        }
        const uint32_t invalid = asc_ballot(active && !validToken);
        if (lane == 0 && invalid) asc_atomic_or(counter + 8, 1U);
        const bool miss = validToken && slot >= resident;
        const uint32_t mask = asc_ballot(miss);
        uint32_t start = 0;
        if (lane == 0 && mask) start = asc_atomic_add(counter, __popc(mask));
        start = asc_shfl(start, 0);
        if (miss) input[start + __popc(mask & ((1U << lane) - 1))] = token;
        if (validToken) ids[pos] = miss ? token | lifetchv2::kMissTokenTag : slot;
    }
}

// Resolve output slots and validate the packed read addresses in one pass.
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void EmitV2Slots(
    __ubuf__ uint32_t* ids, uint32_t valid, __gm__ uint32_t* mapping,
    uint32_t owned, __gm__ uint32_t* tokens, __gm__ uint64_t* addresses, __ubuf__ uint32_t* status,
    uint64_t remoteBase, uint64_t maxOffset, uint32_t invalid) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < kTopK; i += 512) {
        uint32_t entry = i < valid ? ids[i] : UINT32_MAX;
        if (entry != UINT32_MAX && (entry & lifetchv2::kMissTokenTag)) {
            entry = asc_ldcg(mapping + (entry & ~lifetchv2::kMissTokenTag));
        }
        ids[i] = entry;
        if (i < owned) {
            const uint32_t token = asc_ldcg(tokens + i);
            const uint64_t address = asc_ldcg(addresses + token);
            if (address < remoteBase || address - remoteBase > maxOffset) {
                asc_atomic_or(status, invalid);
            }
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void LoadPostChunk(
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    uint32_t count, uint32_t outputBase, __ubuf__ uint32_t* slots,
    __ubuf__ uint32_t* lo, __ubuf__ uint32_t* hi) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 256) {
        const uint64_t address = asc_ldcg(addresses + asc_ldcg(tokens + i));
        slots[i] = outputBase + asc_ldcg(destinations + i);
        lo[i] = uint32_t(address);
        hi[i] = uint32_t(address >> 32);
    }
}

__aicore__ inline uint32_t RunPrefetchPostScoreChunk(
    __gm__ const lifetchv2::PrefetchBindingsExt* ext,
    __gm__ const lifetchv2::ScoreBindings* args,
    const lifetchv2::RoundSchedule& schedule,
    uint32_t group, uint32_t row, uint32_t history,
    __gm__ const uint32_t* queryLengths,
    __gm__ const uint32_t* keyLengths,
    __gm__ const uint32_t* queryEnds,
    __gm__ uint32_t* selected,
    __gm__ uint32_t* tokenToSlot,
    __gm__ uint32_t* pendingSlots,
    __gm__ uint32_t* lru,
    __gm__ uint32_t* uniqueTokens,
    __gm__ uint32_t* destinations,
    __gm__ uint32_t* slotToToken,
    __gm__ uint64_t* addresses,
    const __gm__ lifetchv2::JettyBinding* jetty,
    const __gm__ lifetchv2::UrmaEntity* entity,
    __gm__ lifetchv2::UrmaQueueState* queue,
    lifetchv2_queue_detail::QueueLedgerCursor& queueLedger,
    LocalTensor<uint32_t> workspace,
    LocalTensor<uint32_t> lo,
    LocalTensor<uint32_t> hi,
    LocalTensor<uint32_t> dest,
    LocalTensor<uint32_t> cfg,
    __gm__ uint32_t* templateWords,
    uint64_t& windowError, bool trace) {
    using namespace AscendC;
    using namespace lifetchv2;
    if (!ext || ext->magic != kPrefetchExtensionMagic ||
        ext->version != kPrefetchExtensionVersion || ext->bytes != sizeof(PrefetchBindingsExt) ||
        ext->schedulerMode > static_cast<uint32_t>(PrefetchSchedulerMode::NextGen) ||
        ext->prefetchMode != static_cast<uint32_t>(PrefetchMode::PostScoreChunk) ||
        !ext->candidateBuffer || !ext->candidateState || !ext->slotRecords || !ext->queueLedger ||
        !ext->candidateCapacity || ext->candidateCapacity > kTopK ||
        !ext->requestLimit || !ext->transportLimit ||
        !ext->windowLimit || !ext->maxEpochs || !ext->generation ||
        ext->prefetchRankStart > kTopK) {
        return static_cast<uint32_t>(LiduStatus::InvalidCandidate);
    }
    if (queue->poisoned) {
        return static_cast<uint32_t>(LiduStatus::TransportFailure);
    }

    auto state = GetPrefetchCandidateState(ext, row, history);
    state->generation = ext->generation;
    state->epoch = 0;
    state->status = 0;
    auto cursor = reinterpret_cast<__gm__ uint32_t*>(args->postState) +
        uint64_t(row) * kStateWords + kCursorLine * kPostWords;
    const uint32_t slotsReserved = PrefetchLoadU32(cursor);
    const uint32_t slotCapacity = ext->slotCapacity < args->lruCount
        ? ext->slotCapacity : args->lruCount;

    // Predict the safe allowance after reclaiming this Jetty's tracked queue
    // window. DrainQueue retires every pending batch, so post-drain SQ/CQ usage
    // is zero. This upper bound lets the rank-major scan stop at the exact
    // prefix that can be admitted; the queue is still drained only if candidates
    // were found, preserving the no-candidate fast path.
    uint32_t budgetTicks = 0;
    uint64_t stageBegin = trace ? GetSystemCycle() : 0;
    const prefetch_policy::BudgetInput scanBudgetInput{
        ext->candidateCapacity,
        slotsReserved,
        state->admittedCount,
        state->admittedCount,
        ext->candidateCapacity,
        slotCapacity,
        ext->requestLimit,
        ext->transportLimit,
        ext->windowLimit,
        entity->sq_depth,
        0,
        ext->finalFetchSqReserve,
        entity->cq_depth,
        lifetchv2_queue_detail::kQueueRequestWindow,
        0,
        0,
        ext->finalFetchCqReserve,
        queue->poisoned != 0
    };
    const auto scanBudget = prefetch_policy::ComputeBudget(scanBudgetInput);
    if (trace) budgetTicks += uint32_t(GetSystemCycle() - stageBegin);
    if (!scanBudget.valid) {
        if (trace) state->reserved[2] = budgetTicks;
        state->status = static_cast<uint32_t>(LiduStatus::QueueCapacity);
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return state->status;
    }
    if (!scanBudget.prefetchBatchAllowance || !scanBudget.tokenAllowance) {
        if (trace) state->reserved[2] = budgetTicks;
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return 0;
    }

    stageBegin = trace ? GetSystemCycle() : 0;
    const uint32_t candidateCount = BuildColdPrefetchCandidates(
        ext, row, history, args->resident, kTopK, selected,
        queryLengths, keyLengths, queryEnds, tokenToSlot, pendingSlots,
        scanBudget.tokenAllowance);
    if (trace) state->reserved[0] = uint32_t(GetSystemCycle() - stageBegin);
    if (state->invalidCount) {
        state->status = static_cast<uint32_t>(LiduStatus::InvalidCandidate);
        if (trace) state->reserved[2] = budgetTicks;
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return state->status;
    }
    if (!candidateCount) {
        if (trace) state->reserved[2] = budgetTicks;
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return 0;
    }

    // Free this Jetty's bounded CQ window before admitting another Prefetch.
    // The row's FinalMiss batch will then occupy the second reserved request slot.
    stageBegin = trace ? GetSystemCycle() : 0;
    if (queueLedger.pendingCount) {
        const uint32_t pendingCount = queueLedger.pendingCount;
        const auto previous = DrainQueue(entity, queue, pendingCount);
        if (previous.error) {
            windowError = previous.error;
            queue->poisoned = 1;
            queue->last_error = windowError;
            CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
            MarkPrefetchGroupRecords(ext, schedule.batch, history, group,
                PrefetchLedgerState::Failed);
            if (trace) {
                state->reserved[1] = uint32_t(GetSystemCycle() - stageBegin);
                state->reserved[2] = budgetTicks;
            }
            state->status = static_cast<uint32_t>(LiduStatus::TransportFailure);
            CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
            return state->status;
        }
        for (uint32_t i = 0; i < pendingCount; ++i) {
            queueLedger.RetireOldest();
        }
        MarkPrefetchGroupRecords(ext, schedule.batch, history, group,
            PrefetchLedgerState::Completed);
    }
    if (trace) state->reserved[1] = uint32_t(GetSystemCycle() - stageBegin);

    const prefetch_policy::BudgetInput budgetInput{
        candidateCount,
        slotsReserved,
        state->admittedCount,
        state->admittedCount,
        ext->candidateCapacity,
        slotCapacity,
        ext->requestLimit,
        ext->transportLimit,
        ext->windowLimit,
        entity->sq_depth,
        uint32_t(queueLedger.OutstandingSq()),
        ext->finalFetchSqReserve,
        entity->cq_depth,
        lifetchv2_queue_detail::kQueueRequestWindow,
        0,
        queueLedger.pendingCount,
        ext->finalFetchCqReserve,
        queue->poisoned != 0
    };
    stageBegin = trace ? GetSystemCycle() : 0;
    const auto budget = prefetch_policy::ComputeBudget(budgetInput);
    if (trace) state->reserved[2] = budgetTicks + uint32_t(GetSystemCycle() - stageBegin);
    if (!budget.valid) {
        state->status = static_cast<uint32_t>(LiduStatus::QueueCapacity);
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return state->status;
    }
    if (!budget.prefetchBatchAllowance || !budget.tokenAllowance) {
        state->truncatedCount += candidateCount;
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return 0;
    }

    const uint32_t allowance = budget.tokenAllowance < kTopK
        ? budget.tokenAllowance : kTopK;
    if (candidateCount > allowance) {
        state->truncatedCount += candidateCount - allowance;
    }

    // Validate every remote source and the local output range before reserving
    // slots or ringing the Prefetch doorbell. EmitV2Slots performs the same
    // address check for FinalMiss, but it runs later in the row pipeline.
    stageBegin = trace ? GetSystemCycle() : 0;
    const uint64_t outputBase = uint64_t(row) * args->outputStride;
    const uint64_t outputEnd = outputBase + args->resident;
    if (!args->tokenBytes || args->resident > args->outputStride ||
        outputEnd > entity->local_hbm_size / args->tokenBytes ||
        outputEnd > UINT32_MAX / args->tokenBytes ||
        entity->remote_host_ddr_size < args->tokenBytes) {
        if (trace) state->reserved[3] = uint32_t(GetSystemCycle() - stageBegin);
        state->status = static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return state->status;
    }
    const uint64_t remoteBase = entity->remote_host_ddr_address;
    const uint64_t maxRemoteOffset = entity->remote_host_ddr_size - args->tokenBytes;

    uint32_t slotBase = 0;
    const auto reserveResult = ReservePrefetchSlots(ext, row, history,
        args->resident, slotCapacity, ext->generation, 0, allowance,
        addresses, remoteBase, maxRemoteOffset, lru,
        tokenToSlot, pendingSlots, slotToToken,
        uniqueTokens, destinations, cursor, slotBase, stageBegin, trace);
    if (reserveResult != PrefetchSlotReserveResult::Success) {
        if (trace) state->reserved[3] = uint32_t(GetSystemCycle() - stageBegin);
        state->status = static_cast<uint32_t>(
            reserveResult == PrefetchSlotReserveResult::InvalidAddress
                ? LiduStatus::InvalidTransportAddress
                : LiduStatus::InsufficientSlots);
        CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        return state->status;
    }
    if (trace) state->reserved[3] = uint32_t(GetSystemCycle() - stageBegin);

    stageBegin = trace ? GetSystemCycle() : 0;
    GlobalTensor<uint32_t> templateGm;
    templateGm.SetGlobalBuffer(templateWords);
    DataCopy(cfg, templateGm, 32);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);

    Simt::VF_CALL<LoadPostChunk>(Simt::Dim3{256,1,1},
        uniqueTokens + slotBase, destinations + slotBase,
        addresses, allowance, uint32_t(uint64_t(row) * args->outputStride),
        reinterpret_cast<__ubuf__ uint32_t*>(dest.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(lo.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(hi.GetPhyAddr()));
    PipeBarrier<PIPE_ALL>();

    const uint64_t requestHead = queueLedger.nextSq;
    const uint64_t cqBegin = queue->cq_consumer_index;
    SubmitTerminalWqes(jetty, args->tokenBytes, dest, workspace, lo, hi,
        cfg, requestHead, allowance, true, true, nullptr);
    queueLedger.CommitBatch(requestHead + allowance);

    auto ledger = GetPrefetchQueueRecords(ext, row);
    ledger[0].sqBegin = requestHead;
    ledger[0].sqEnd = requestHead + allowance;
    ledger[0].cqBegin = cqBegin;
    ledger[0].cqEnd = cqBegin + 1;
    ledger[0].epoch = uint64_t(group) << 32;
    ledger[0].row = row;
    ledger[0].tokenBegin = slotBase;
    ledger[0].tokenCount = allowance;
    ledger[0].slotBegin = slotBase;
    ledger[0].operation = static_cast<uint32_t>(PrefetchOperation::Prefetch);
    ledger[0].state = static_cast<uint32_t>(PrefetchLedgerState::Submitted);

    auto slotRecords = GetPrefetchSlotRecords(ext, row);
    for (uint32_t i = 0; i < allowance; ++i) {
        slotRecords[i].state = static_cast<uint32_t>(PrefetchSlotState::Submitted);
    }
    state->admittedCount = allowance;
    state->status = 0;
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ledger), sizeof(*ledger));
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(slotRecords),
        uint64_t(allowance) * sizeof(PrefetchSlotRecord));
    if (trace) state->reserved[4] = uint32_t(GetSystemCycle() - stageBegin);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
    return 0;
}

__aicore__ inline void RunPost(__gm__ const lifetchv2::ScoreBindings* args,
    const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history,
    __gm__ const lifetchv2::PrefetchBindingsExt* prefetchExt,
    uint32_t postGroupPolicy) {
    using namespace AscendC;
    using namespace lifetchv2;
    const uint32_t group = lane / kQueries, q = lane % kQueries;
    const uint32_t groups = schedule.postAivs / kQueries;
    if (group >= schedule.batchPerRound) return;
    constexpr uint32_t tile = kScoreTileTokens;
    const uint64_t stride = uint64_t((history + tile - 1) / tile) * tile;

    TPipe pipe;
    ScoreTopK select;
    select.Init(pipe);
    TBuf<TPosition::VECCALC> work, postBuffer;
    pipe.InitBuffer(work, (2 * kReadyThreads + 2) * sizeof(uint64_t));
    pipe.InitBuffer(postBuffer, (4 * kTopK + 32) * sizeof(uint32_t));
    auto control = work.Get<uint32_t>();
    auto controlUb = reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr());
    auto clocks = work.Get<uint64_t>();
    auto post = postBuffer.Get<uint32_t>();
    auto lo = post, hi = post[kTopK], dest = post[2 * kTopK], cfg = post[3 * kTopK];
    auto packed = post[3 * kTopK + 32];
    auto workspace = select.MissBitmap();
    auto templateWords = reinterpret_cast<__gm__ uint32_t*>(args->templates) + lane * 32;

    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(args->scores));
    GlobalTensor<uint32_t> selected;
    selected.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->selected));
    auto queryLengths = reinterpret_cast<__gm__ const uint32_t*>(args->queryLengths);
    auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    auto queryEnds = reinterpret_cast<__gm__ const uint32_t*>(args->queryEnds);
    auto readyFlags = reinterpret_cast<__gm__ uint64_t*>(args->ready);
    auto allState = reinterpret_cast<__gm__ uint32_t*>(args->postState);
    auto trace = reinterpret_cast<__gm__ PostTrace*>(args->postTrace);
    auto jetty = reinterpret_cast<__gm__ const JettyBinding*>(args->jettys) + lane;
    auto entity = reinterpret_cast<__gm__ const UrmaEntity*>(jetty->entity);
    const auto leaderEntity = reinterpret_cast<__gm__ const UrmaEntity*>((jetty - q)->entity);
    auto queue = reinterpret_cast<__gm__ UrmaQueueState*>(jetty->queue);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint64_t initialHead = queue->sq_producer_index;
    // V1 packs one request per Jetty. V2 owns this SQ across multiple
    // requests. Keep its authoritative head on the submitting AIV; the
    // packer's SIMT GM load is not ordered with scalar queue-head stores.
    lifetchv2_queue_detail::QueueLedgerCursor queueLedger{};
    queueLedger.Init(initialHead);
    const bool prefetchEnabled = prefetchExt &&
        prefetchExt->prefetchMode != static_cast<uint32_t>(PrefetchMode::Disabled);
    uint64_t windowError = 0;
    uint32_t rowErrors[kMaxBatch]{}, rowMisses[kMaxBatch]{};
    uint32_t rowBegins[kMaxBatch]{}, rowCounts[kMaxBatch]{};
    uint32_t groupRows[kMaxBatch]{};
    uint32_t groupRowCount = 0;
    bool useSecondSlotLpt = false;
    const uint64_t plannerBegin =
        trace && postGroupPolicy == static_cast<uint32_t>(PostGroupPolicy::SecondSlotLpt)
            ? GetSystemCycle() : 0;

    if (postGroupPolicy == static_cast<uint32_t>(PostGroupPolicy::SecondSlotLpt) &&
        !prefetchEnabled && groups == kPostGroupLptGroupCount &&
        IsSecondSlotLptGeometry(schedule)) {
        uint64_t rowCosts[kPostGroupLptRowCount]{};
        bool supported = true;
        for (uint32_t row = 0; row < kPostGroupLptRowCount; ++row) {
            uint32_t visibleQ[kQueries]{};
            const uint32_t length = Shorter(keyLengths[row], history);
            if (queryLengths[row] != kQueries) {
                supported = false;
            }
            for (uint32_t query = 0; query < kQueries; ++query) {
                const uint32_t index = row * kQueries + query;
                visibleQ[query] = query < queryLengths[row]
                    ? (queryEnds ? Shorter(length, queryEnds[index]) : length)
                    : 0;
            }
            if (!EstimatePostWorkMilliTicks(visibleQ, &rowCosts[row])) {
                supported = false;
            }
        }

        uint32_t secondRows[kPostGroupLptGroupCount]{};
        if (supported && BuildSecondSlotLptMap(rowCosts, secondRows)) {
            groupRows[0] = group;
            groupRows[1] = secondRows[group];
            groupRowCount = 2;
            useSecondSlotLpt = true;
        }
    }

    // ReadyFirst preserves RR ownership and can promote one row per round.
    const bool readyFirst = !prefetchEnabled &&
        postGroupPolicy == static_cast<uint32_t>(PostGroupPolicy::ReadyFirst);
    // The fallback reproduces the original RR order across all RoundSchedule rounds.
    if (!useSecondSlotLpt) {
        for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
            const uint32_t first = schedule.FirstRow(round);
            const uint32_t n = schedule.RowCount(round);
            for (uint32_t local = group; local < n; local += groups) {
                groupRows[groupRowCount++] = first + local;
            }
        }
    }
    const uint64_t plannerTicks =
        plannerBegin ? GetSystemCycle() - plannerBegin : 0;
    if (!groupRowCount) {
        pipe.Destroy();
        return;
    }

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const uint32_t preferredBias = ScoreAlignmentBias(round);
        const uint32_t producers = scoreCores * lifetchv2::kVectorsPerCube;
        uint32_t lengths[kMaxBatch];
        uint32_t activeQ[kMaxBatch];
        WeightedScoreRow ordered[kMaxBatch];
        for (uint32_t i = 0; i < n; ++i) {
            lengths[i] = Shorter(keyLengths[first + i], history);
            activeQ[i] = Shorter(queryLengths[first + i], kQueries);
        }
        const uint64_t total = OrderWeightedScoreRows(
            schedule, round, lengths, activeQ, history, ordered);
        uint64_t cutTargets[kMaxBatch]{};
        const uint32_t bias = SelectWeightedScoreBias(
            total, scoreCores, ordered, n, preferredBias, cutTargets);
        if (readyFirst && group + groups < n) {
            // Previous full rounds have identical width and RR ownership.
            const uint32_t firstSlot = ReadyFirstSlot(round, schedule.batchPerRound, group, groups);
            const uint32_t width = ReadyFirstWidth(n, group, groups);
            auto rows = groupRows + firstSlot;
            // Each original RR head is unique. Line 4 is private to this
            // decision: Q state uses 0..3, Pack uses 20/24/28. reset_ready
            // clears all 29 lines before every captured invocation.
            auto decision = allState + rows[0] * kStateWords + kQueries * kPostWords;
            uint32_t choice = 0;
            if (!q) {
                // Test the head first. Compute additional producer masks only
                // on a stall. Repeat the bounded scan until a row is ready.
                uint64_t masks[kReadyFirstWindow]{};
                uint32_t initialized = 0;
                for (;;) {
                    if (choice == initialized) {
                        masks[choice] = PostScoreProducerMask(
                            rows[choice], ordered, cutTargets, scoreCores, bias);
                        ++initialized;
                    }
                    const uint64_t mask = masks[choice];
                    if (!mask) break;  // Empty shard set has no producer to wait for.
                    Simt::VF_CALL<ReadScoreReady>(Simt::Dim3{kReadyThreads,1,1},
                        readyFlags + schedule.ReadyWord(rows[choice], 0), producers,
                        reinterpret_cast<__ubuf__ uint64_t*>(clocks.GetPhyAddr()), false, mask);
                    PipeBarrier<PIPE_ALL>();
                    if (clocks.GetValue(2 * producers) == UINT32_MAX &&
                        clocks.GetValue(2 * producers + 1) == UINT32_MAX) break;
                    if (++choice == width) choice = 0;
                }
                // One writer, one publication. Use the existing stage handshake
                // on the dedicated line; its count word carries the offset.
                PublishPost(decision, 1, 0, choice);
            } else {
                WaitPost(decision, 1, 1, control);
                choice = control.GetValue(4);
            }
            PromoteReadyRow(rows, choice);
        }
        for (uint32_t slot = 0; slot < groupRowCount; ++slot) {
            const uint32_t row = groupRows[slot];
            if (row < first || row >= first + n) continue;
            const uint32_t local = row - first;
            const uint32_t index = row * kQueries + q;
            const uint32_t length = lengths[local];
            auto state = allState + row * kStateWords;
            auto own = state + q * kPostWords;
            auto timings = trace ? trace + index : nullptr;
            if (timings &&
                postGroupPolicy == static_cast<uint32_t>(PostGroupPolicy::SecondSlotLpt) &&
                slot == 0) {
                // Prefetch-OFF reserves this trace word for the one-time planner cost.
                timings->prefetchTicks = plannerTicks;
            }
            if (timings && readyFirst) {
                // OFF-only word 14: one-based executed slot within this group.
                timings->prefetchTicks = slot + 1;
            }
            const uint64_t active = PostScoreProducerMask(
                row, ordered, cutTargets, scoreCores, bias);
            if (active) {
                do {
                    Simt::VF_CALL<ReadScoreReady>(Simt::Dim3{kReadyThreads,1,1},
                        readyFlags + schedule.ReadyWord(row, 0), producers,
                        reinterpret_cast<__ubuf__ uint64_t*>(clocks.GetPhyAddr()), timings != nullptr, active);
                    PipeBarrier<PIPE_ALL>();
                } while (clocks.GetValue(2 * producers) != UINT32_MAX ||
                         clocks.GetValue(2 * producers + 1) != UINT32_MAX);
            }
            if (timings) {
                const uint64_t now = GetSystemCycle();
                uint64_t start = now, end = 0;
                for (uint32_t producer = 0; producer < producers; ++producer) {
                    if (!(active & (uint64_t{1} << producer))) continue;
                    const uint64_t low = clocks.GetValue(2 * producer);
                    const uint64_t high = clocks.GetValue(2 * producer + 1);
                    if (low < start) start = low;
                    if (high > end) end = high;
                }
                timings->ready = end ? end : now;
                timings->scoreBegin = start;
                timings->scoreEnd = timings->ready;
                timings->start = GetSystemCycle();
            }
            const uint32_t visible = q < queryLengths[row] ?
                (queryEnds ? Shorter(length, queryEnds[index]) : length) : 0;
            const uint32_t valid = Shorter(visible, kTopK);
            const bool topkDetail = timings && timings->topkDetail;
            uint64_t topkTicks[3]{};
            auto ids = select.Select(scores[uint64_t(index) * stride], visible, topkDetail ? topkTicks : nullptr, post.ReinterpretCast<uint16_t>());
            const auto writeBegin = topkDetail ? GetSystemCycle() : 0;
            const auto idsUb = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            const uint64_t rowBase = uint64_t(row) * kRowTopK;
            const uint64_t qBase = uint64_t(index) * kTopK;
            const uint64_t mapBase = uint64_t(row) * history;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(selected[qBase], ids, kTopK);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
            if (topkDetail) {
                PipeBarrier<PIPE_ALL>();
                timings->topkLoad = topkTicks[0];
                timings->topkSelect = topkTicks[1];
                timings->topkMerge = topkTicks[2];
                timings->topkWrite = GetSystemCycle() - writeBegin;
            }
            if (timings) timings->topkDone = GetSystemCycle();

            auto map = reinterpret_cast<__gm__ uint32_t*>(args->tokenToSlot) + mapBase;
            auto pending = reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots) + mapBase;
            auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + rowBase;
            auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + rowBase;
            auto lru = reinterpret_cast<__gm__ uint32_t*>(args->lru) + uint64_t(row) * args->lruCount;
            auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(row) * args->resident;
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) + mapBase;
            const uint64_t outputBase = uint64_t(row) * args->outputStride;
            const uint32_t tokenBytes = args->tokenBytes;
            const uint32_t capacity = args->lruCount;
            uint32_t status = 0;
            uint32_t prefetchCount = 0;
            if (prefetchEnabled) {
                PublishPost(own, TopKReady, 0, 0);
                WaitPost(state, TopKReady, kQueries, control);
                const uint64_t prefetchBegin = timings ? GetSystemCycle() : 0;
                uint32_t prefetchStatus = 0;
                if (!q) {
                    prefetchStatus = RunPrefetchPostScoreChunk(prefetchExt, args, schedule,
                        group, row, history, queryLengths, keyLengths, queryEnds,
                        reinterpret_cast<__gm__ uint32_t*>(args->selected),
                        map, pending, lru, tokens, destinations, inverse, addresses,
                        jetty, entity, queue, queueLedger, workspace, lo, hi, dest, cfg,
                        templateWords, windowError, timings != nullptr);
                }
                PublishPost(own, PrefetchComplete, prefetchStatus, 0);
                WaitPost(state, PrefetchComplete, kQueries, control);
                if (timings) timings->prefetchTicks = GetSystemCycle() - prefetchBegin;
                for (uint32_t i = 0; i < kQueries; ++i) {
                    status |= control.GetValue(i);
                }
                if (prefetchExt->candidateState) {
                    const auto prefetchState = GetPrefetchCandidateState(prefetchExt, row, history);
                    prefetchCount = prefetchState->admittedCount;
                }
            }

            Duplicate(control, 0U, 16);
            PipeBarrier<PIPE_ALL>();
            auto workers = Simt::Dim3{512,1,1};
            if (!status) {
                Simt::VF_CALL<PrepareV2Misses>(workers, idsUb, valid, visible, args->resident, map,
                    pending, reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), controlUb);
                PipeBarrier<PIPE_ALL>();
                status |= control.GetValue(8);
            }
            if (outputBase + args->resident > UINT32_MAX) status |= 1U;
            const uint32_t misses = status ? 0 : control.GetValue(0);
            uint32_t unique = 0;
            {
                Duplicate(control, 0U, 16);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<PackUniqueLocal>(workers,
                    reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), misses, q, pending,
                    reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr()), controlUb,
                    state + kCursorLine * kPostWords, lru, capacity, tokens, destinations,
                    templateWords, reinterpret_cast<__ubuf__ uint32_t*>(cfg.GetPhyAddr()), state);
                PipeBarrier<PIPE_ALL>();
                unique = control.GetValue(13);
                status |= control.GetValue(8);
            }
            // Pack published a dense row-wide list. The Q that discovered a
            // miss no longer determines which Jetty sends or commits it.
            if (unique > capacity || unique > kQueries * kTopK) {
                status |= static_cast<uint32_t>(LiduStatus::InsufficientSlots);
                unique = 0;
            }
            if (prefetchCount > unique) {
                status |= static_cast<uint32_t>(LiduStatus::InsufficientSlots);
            }
            const uint32_t finalCount = unique > prefetchCount ? unique - prefetchCount : 0;
            const uint32_t begin = unique * q / kQueries;
            const uint32_t count = unique * (q + 1) / kQueries - begin;
            rowBegins[row] = begin;
            rowCounts[row] = count;
            const uint32_t localFinalBegin = begin > prefetchCount ? begin : prefetchCount;
            const uint32_t localEnd = begin + count;
            const uint32_t localFinalCount = localEnd > localFinalBegin
                ? localEnd - localFinalBegin : 0;
            const bool parallelFinalWqe = !prefetchEnabled;
            const bool ownsFinalWqe = parallelFinalWqe || !q;
            const uint32_t submitBegin = parallelFinalWqe ? localFinalBegin : prefetchCount;
            const uint32_t submitCount = parallelFinalWqe ? localFinalCount : finalCount;
            const auto* validationEntity = parallelFinalWqe ? entity : leaderEntity;
            if (!status && ownsFinalWqe && queue->poisoned) {
                status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
            }
            if (!status && ownsFinalWqe && submitCount) {
                const uint32_t depth = entity->sq_depth;
                const uint64_t used = queueLedger.OutstandingSq();
                const uint64_t outputEnd = outputBase + args->resident;
                const auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
                if (depth < 2 || (depth & (depth - 1)) ||
                    entity->cq_depth <= lifetchv2_queue_detail::kQueueRequestWindow || used >= depth) {
                    status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                } else if (submitCount >= depth - used && queueLedger.pendingCount) {
                    // Reclaim this Jetty's own bounded SQ window before submitting
                    // the next FinalMiss slice.
                    const uint32_t pendingCount = queueLedger.pendingCount;
                    const auto sqCompletion = DrainQueue(entity, queue, pendingCount);
                    if (sqCompletion.error) {
                        windowError = sqCompletion.error;
                        queue->poisoned = 1;
                        queue->last_error = windowError;
                        status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
                        if (prefetchEnabled && !q && prefetchExt->candidateState &&
                            prefetchExt->slotRecords && prefetchExt->queueLedger &&
                            prefetchExt->maxEpochs) {
                            MarkPrefetchGroupRecords(prefetchExt, schedule.batch, history, group,
                                PrefetchLedgerState::Failed);
                        }
                    } else {
                        for (uint32_t i = 0; i < pendingCount; ++i) {
                            queueLedger.RetireOldest();
                        }
                        if (prefetchEnabled && !q && prefetchExt->candidateState &&
                            prefetchExt->slotRecords && prefetchExt->queueLedger &&
                            prefetchExt->maxEpochs) {
                            MarkPrefetchGroupRecords(prefetchExt, schedule.batch, history, group,
                                PrefetchLedgerState::Completed);
                        }
                        const uint64_t reclaimed = queueLedger.OutstandingSq();
                        if (reclaimed >= depth || submitCount >= depth - reclaimed) {
                            status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                        }
                    }
                } else if (submitCount >= depth - used) {
                    status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                } else if (!tokenBytes || args->resident > args->outputStride ||
                           outputEnd > entity->local_hbm_size / tokenBytes ||
                           outputEnd > UINT32_MAX / tokenBytes || entity->remote_host_ddr_size < tokenBytes) {
                    status = invalid;
                }
            }
            // PackUniqueLocal publishes temporary reservations through pendingSlots.
            // It does not commit the authoritative tokenToSlot/slotToToken mapping.
            // Final Mapping Commit is deferred until successful CQ completion.
            if (!status) {
                Duplicate(control[8], 0U, 8);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<EmitV2Slots>(workers, idsUb, valid, pending,
                    count, tokens + begin, addresses, controlUb + 8,
                    validationEntity->remote_host_ddr_address,
                    validationEntity->remote_host_ddr_size >= tokenBytes ? validationEntity->remote_host_ddr_size - tokenBytes : 0,
                    static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress));
                PipeBarrier<PIPE_ALL>();
                status = control.GetValue(8);
                GlobalTensor<uint32_t> slots;
                slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
                DataCopy(slots[qBase], ids, kTopK);
                PipeBarrier<PIPE_ALL>();
            }
            if (timings) timings->liduDone = GetSystemCycle();
            // Do not overwrite a victim if any of this row's queues or addresses
            // are invalid. All four lanes validate before any rings its doorbell.
            PublishPost(own, Validated, status, count);
            WaitPost(state, Validated, kQueries, control);
            for (uint32_t i = 0; i < kQueries; ++i) status |= control.GetValue(i);
            // Prefetch keeps the Q0 leader path. With Prefetch OFF, each Q lane
            // submits its disjoint FinalMiss slice through its exclusive Jetty.
            uint64_t firstWqe = 0, loadTicks = 0, submitTicks = 0;
            if (!status && ownsFinalWqe && submitCount) {
                if (parallelFinalWqe && q) {
                    GlobalTensor<uint32_t> templateGm;
                    templateGm.SetGlobalBuffer(templateWords);
                    DataCopy(cfg, templateGm, 32);
                    SetFlag<HardEvent::MTE2_S>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_S>(EVENT_ID0);
                }
                const bool stageOnly = queueLedger.ShouldStage();
                const uint64_t requestHead = queueLedger.nextSq;
                uint32_t sent = 0;
                while (sent < submitCount) {
                    const uint32_t chunk = Shorter(submitCount - sent, kTopK);
                    const uint64_t loadBegin = timings ? GetSystemCycle() : 0;
                    Simt::VF_CALL<LoadPostChunk>(Simt::Dim3{256,1,1},
                        tokens + submitBegin + sent, destinations + submitBegin + sent,
                        addresses, chunk, uint32_t(outputBase),
                        reinterpret_cast<__ubuf__ uint32_t*>(dest.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(lo.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(hi.GetPhyAddr()));
                    PipeBarrier<PIPE_ALL>();
                    const uint64_t submitBeginTicks = timings ? GetSystemCycle() : 0;
                    if (timings) loadTicks += submitBeginTicks - loadBegin;
                    SubmitTerminalWqes(jetty, tokenBytes, dest, workspace, lo, hi,
                        cfg, requestHead + sent, chunk, sent + chunk == submitCount,
                        !stageOnly, timings ? &firstWqe : nullptr);
                    if (timings) submitTicks += GetSystemCycle() - submitBeginTicks;
                    sent += chunk;
                }
                if (stageOnly) {
                    const auto stagedCompletion = DrainQueue(entity, queue, 1);
                    if (stagedCompletion.error) {
                        windowError = stagedCompletion.error;
                        queue->poisoned = 1;
                        queue->last_error = windowError;
                        status = static_cast<uint32_t>(LiduStatus::TransportFailure);
                    } else {
                        queueLedger.RetireOldest();
                        PublishStagedWqes(entity, queue, requestHead, submitCount,
                            timings ? &firstWqe : nullptr);
                    }
                }
                if (!status) {
                    queueLedger.CommitBatch(requestHead + submitCount);
                }
            }
            if (timings) {
                timings->postDone = GetSystemCycle();
                timings->firstWqe = firstWqe;
                GlobalTensor<uint32_t> line;
                line.SetGlobalBuffer(own);
                line.SetValue(TraceLoadTicks, uint32_t(loadTicks));
                line.SetValue(TraceSubmitTicks, uint32_t(submitTicks));
            }
            rowErrors[row] = status;
            rowMisses[row] = !q && !status ? unique : 0;
            PublishPost(own, Posted, status, rowMisses[row]);
            // Prefetch-OFF Q lanes own disjoint Jettys and row-local buffers.
            // Let each lane enter its next row as soon as its own WQEs are posted;
            // the group-level last-row barrier below still joins all lanes before
            // their independent CQ drains. Keep the row barrier for Prefetch's Q0
            // leader path, whose service state is shared by the four Q lanes.
            if (prefetchEnabled) {
                WaitPost(state, Posted, kQueries, control);
            }
        }
    }

    // Each Post group owns an independent Jetty/SQ/CQ. Wait only for this
    // group's final row before draining it; a global barrier here serializes
    // unrelated Jetty completion and status progress across groups.
    const uint32_t lastRow = groupRows[groupRowCount - 1];
    WaitPost(allState + lastRow * kStateWords, Posted, kQueries, control);
    const auto completion = windowError ? CqDrainResult{windowError, 0, 0} :
        DrainQueue(entity, queue, queueLedger.pendingCount);
    if (prefetchEnabled && !q && prefetchExt->candidateState &&
        prefetchExt->slotRecords && prefetchExt->queueLedger && prefetchExt->maxEpochs) {
        MarkPrefetchGroupRecords(prefetchExt, schedule.batch, history, group,
            completion.error ? PrefetchLedgerState::Failed : PrefetchLedgerState::Completed);
    }
    const uint64_t cqDone = trace ? GetSystemCycle() : 0;
    if (completion.error) {
        queue->poisoned = 1;
        queue->last_error = completion.error;
    }
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    GlobalTensor<uint32_t> statusOut, countOut;
    statusOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->rowStatus));
    countOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->missCounts));
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        for (uint32_t slot = 0; slot < groupRowCount; ++slot) {
            const uint32_t row = groupRows[slot];
            if (row < first || row >= first + n) continue;
            const uint32_t index = row * kQueries + q;
            auto state = allState + row * kStateWords;
            PublishPost(state + q * kPostWords, Completed, rowErrors[row], rowMisses[row], uint32_t(completion.error));
            WaitPost(state, Completed, kQueries, control);
            uint32_t status = 0, total = 0;
            for (uint32_t i = 0; i < kQueries; ++i) {
                status |= control.GetValue(i);
                const uint32_t count = control.GetValue(4 + i);
                total += count;
                if (count && control.GetValue(8 + i)) status |= static_cast<uint32_t>(LiduStatus::TransportFailure);
            }
            // CQ status is now visible to every Q lane.
            // Only successful rows may publish authoritative mappings.
            if (!status && rowCounts[row]) {
                const uint64_t mapBase = uint64_t(row) * history;
                const uint64_t rowBase = uint64_t(row) * kRowTopK;
                auto map = reinterpret_cast<__gm__ uint32_t*>(
                    args->tokenToSlot) + mapBase;
                auto inverse = reinterpret_cast<__gm__ uint32_t*>(
                    args->slotToToken) + uint64_t(row) * args->resident;
                auto tokens = reinterpret_cast<__gm__ uint32_t*>(
                    args->uniqueTokens) + rowBase;
                auto destinations = reinterpret_cast<__gm__ uint32_t*>(
                    args->destinations) + rowBase;

                const uint32_t begin = rowBegins[row];
                const uint32_t count = rowCounts[row];
                const auto threads = Simt::Dim3{kLiduThreads,1,1};

                Simt::VF_CALL<ClearLiduVictims>(
                    threads, map, inverse, destinations + begin, count, history);
                PipeBarrier<PIPE_ALL>();

                Simt::VF_CALL<InstallLiduSlots>(
                    threads, map, inverse,
                    tokens + begin, destinations + begin, count);
                PipeBarrier<PIPE_ALL>();
            }

            // Do not publish final RowStatus until all four Q lanes
            // have completed their Mapping Commit.
            PublishPost(state + q * kPostWords, MappingCommitted,
                status, rowMisses[row], uint32_t(completion.error));
            WaitPost(state, MappingCommitted, kQueries, control);
            if (prefetchEnabled && !q && prefetchExt->candidateState && prefetchExt->slotRecords) {
                FinalizePrefetchRow(prefetchExt, row, history, status);
            }

            if (trace) {
                trace[index].cqDone = cqDone;
                trace[index].commitDone = GetSystemCycle();
                CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace + index), sizeof(*trace));
            }
            if (!q) {
                statusOut.SetValue(row * 32, status);
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(statusOut[row * 32]);
                countOut.SetValue(row * 32, status ? 0 : total);
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(countOut[row * 32]);
            }
        }
    }
    pipe.Destroy();
}
