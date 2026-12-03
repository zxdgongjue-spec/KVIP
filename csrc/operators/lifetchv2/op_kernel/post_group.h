#pragma once

// Included by score.cpp's device implementation.
constexpr uint32_t kReadyThreads = 64;
constexpr uint32_t kTopK = lifetchv2::ScoreTopK::kCount;
constexpr uint32_t kPostWords = lifetchv2::kPostLineWords;

// As in V1 terminal/parallel_post.h, four Q lanes publish private results,
// claim misses by lowest query index, and only the winning lane emits WQEs.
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

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void MarkHits(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t length, uint32_t resident, __gm__ uint32_t* map,
    __gm__ uint32_t* claims, __gm__ uint32_t* hitSlots, __ubuf__ uint32_t* error) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < valid; i += 512) {
        const uint32_t token = ids[i];
        if (token == lifetchv2::kUnmapped) continue;
        if (token >= length) {
            asc_atomic_or(error, 1U);
            continue;
        }
        const uint32_t slot = lifetchv2::ResidentHit(asc_ldcg(map + token), resident);
        if (slot < resident) {
            asc_atomic_or(hitSlots + slot / 32, 1U << (slot % 32));
            ids[i] = slot;
        } else {
            asc_atomic_max(claims + token, UINT32_MAX);
            ids[i] = token | lifetchv2::kMissTokenTag;
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ClaimMisses(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t q, __gm__ uint32_t* claims) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < valid; i += 512) {
        const uint32_t id = ids[i];
        if (id != lifetchv2::kUnmapped && (id & lifetchv2::kMissTokenTag)) {
            asc_atomic_min(claims + (id & ~lifetchv2::kMissTokenTag), q);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void CompactOwnedMisses(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t q, __gm__ uint32_t* claims,
    __gm__ uint32_t* tokens, __ubuf__ uint32_t* count) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < valid; i += 512) {
        const uint32_t id = ids[i];
        if (id == lifetchv2::kUnmapped || !(id & lifetchv2::kMissTokenTag)) continue;
        const uint32_t token = id & ~lifetchv2::kMissTokenTag;
        if (asc_ldcg(claims + token) == q) {
            asc_stcg(tokens + asc_atomic_add(count, 1U), token);
        }
    }
    asc_threadfence();
}

// One ordered LRU traversal assigns disjoint slots to the four compact lists.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void AssignGroupSlots(
    __gm__ uint32_t* lru, uint32_t lruCount, uint32_t resident, __gm__ uint32_t* hitSlots,
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint32_t* claims,
    __ubuf__ uint32_t* control) {
    const uint32_t lane = AscendC::Simt::GetThreadIdx();
    uint32_t counts[4];
    uint32_t total = 0, assigned = 0;
    for (uint32_t q = 0; q < 4; ++q) {
        counts[q] = control[4 + q];
        total += counts[q];
    }
    for (uint32_t first = 0; first < lruCount && assigned < total; first += 32) {
        const uint32_t i = first + lane;
        const uint32_t slot = i < lruCount ? asc_ldcg(lru + i) : lifetchv2::kUnmapped;
        bool available = slot < resident && !(asc_ldcg(hitSlots + slot / 32) & (1U << (slot % 32)));
        if (!asc_ballot(available)) continue;
        for (uint32_t earlier = 0; earlier < 32; ++earlier) {
            const uint32_t previous = asc_shfl(slot, earlier);
            available &= earlier >= lane || slot != previous;
        }
        const uint32_t mask = asc_ballot(available);
        uint32_t ordinal = assigned + __popc(mask & ((1U << lane) - 1));
        if (available && ordinal < total) {
            uint32_t owner = 0;
            while (ordinal >= counts[owner]) ordinal -= counts[owner++];
            const uint32_t index = owner * kTopK + ordinal;
            asc_atomic_or(hitSlots + slot / 32, 1U << (slot % 32));
            asc_stcg(destinations + index, slot);
            asc_stcg(claims + asc_ldcg(tokens + index), slot);
        }
        asc_syncthreads();
        asc_threadfence();
        assigned += __popc(mask);
    }
    if (!lane) control[0] = assigned < total ?
        static_cast<uint32_t>(lifetchv2::LiduStatus::InsufficientSlots) : 0;
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void EmitQuerySlots(
    __ubuf__ uint32_t* ids, uint32_t valid, __gm__ uint32_t* slots, __gm__ uint32_t* claims) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < kTopK; i += 512) {
        uint32_t entry = i < valid ? ids[i] : lifetchv2::kUnmapped;
        if (entry != lifetchv2::kUnmapped && (entry & lifetchv2::kMissTokenTag)) {
            entry = asc_ldcg(claims + (entry & ~lifetchv2::kMissTokenTag));
        }
        asc_stcg(slots + i, entry);
    }
    asc_threadfence();
}

__aicore__ inline void RunPost(__gm__ const lifetchv2::ScoreBindings* args,
    const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history) {
    using namespace AscendC;
    using namespace lifetchv2;
    const uint32_t group = lane / kQueries, q = lane % kQueries;
    const uint32_t groups = schedule.postAivs / kQueries;
    if (group >= schedule.batchPerRound) return;
    constexpr uint32_t bank = kWqeBank;
    constexpr uint32_t tile = kScoreTileTokens;
    const uint64_t stride = uint64_t((history + tile - 1) / tile) * tile;

    TPipe pipe;
    ScoreTopK select;
    select.Init(pipe);
    TBuf<TPosition::VECCALC> work, postBuffer;
    pipe.InitBuffer(work, (2 * kReadyThreads + 2) * sizeof(uint64_t));
    pipe.InitBuffer(postBuffer, (3 * bank + bank * kWordsPerWqe + 32) * sizeof(uint32_t));
    auto control = work.Get<uint32_t>();
    auto controlUb = reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr());
    auto clocks = work.Get<uint64_t>();
    auto post = postBuffer.Get<uint32_t>();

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
    auto queue = reinterpret_cast<__gm__ UrmaQueueState*>(jetty->queue);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint64_t initialHead = queue->sq_producer_index;
    uint32_t pendingCompletions = 0;
    uint32_t rowErrors[kMaxBatch]{}, rowMisses[kMaxBatch]{};

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        uint32_t lengths[kMaxBatch];
        ScoreRow ordered[kMaxBatch];
        for (uint32_t i = 0; i < n; ++i) lengths[i] = Shorter(keyLengths[first + i], history);
        const uint64_t total = OrderScoreRows(schedule, round, lengths, ordered);
        for (uint32_t local = group; local < n; local += groups) {
            const uint32_t row = first + local, index = row * kQueries + q;
            const uint32_t length = lengths[local];
            auto state = allState + row * kQueries * kPostWords;
            auto own = state + q * kPostWords;
            auto timings = trace ? trace + index : nullptr;
            uint32_t rank = 0;
            while (ordered[rank].row != row) ++rank;
            // Match the scorer's snapped boundaries, including empty shards.
            uint64_t active = 0;
            uint32_t previous = 0;
            for (uint32_t core = 0; core < schedule.scoreCores; ++core) {
                const uint32_t next = ScoreBoundary(total, schedule.scoreCores, core + 1, ordered[rank]);
                if (previous != next) active |= uint64_t{3} << (2 * core);
                previous = next;
            }
            const uint32_t producers = schedule.FirstPostVector();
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
            auto ids = select.Select(scores[uint64_t(index) * stride], visible, topkDetail ? topkTicks : nullptr);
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
            auto claims = reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots) + mapBase;
            auto hits = reinterpret_cast<__gm__ uint32_t*>(args->hitSlots) + uint64_t(row) * ((args->resident + 255) / 256 * 8);
            auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens);
            auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations);
            Duplicate(control, 0U, 16);
            PipeBarrier<PIPE_ALL>();
            auto workers = Simt::Dim3{512,1,1};
            Simt::VF_CALL<MarkHits>(workers, idsUb, valid, visible, args->resident, map, claims, hits, controlUb);
            PipeBarrier<PIPE_ALL>();
            const uint32_t classifyError = control.GetValue(0);
            PublishPost(own, Classified, classifyError, 0);
            WaitPost(state, Classified, kQueries, control);
            uint32_t status = 0;
            for (uint32_t i = 0; i < kQueries; ++i) status |= control.GetValue(i);
            if (!status) {
                Simt::VF_CALL<ClaimMisses>(workers, idsUb, valid, q, claims);
                PipeBarrier<PIPE_ALL>();
            }
            PublishPost(own, Claimed, status, 0);
            WaitPost(state, Claimed, kQueries, control);
            if (!status) {
                Duplicate(control, 0U, 8);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<CompactOwnedMisses>(workers, idsUb, valid, q, claims, tokens + qBase, controlUb);
                PipeBarrier<PIPE_ALL>();
            }
            const uint32_t count = status ? 0 : control.GetValue(0);
            PublishPost(own, Compacted, status, count);
            if (q == 0) {
                WaitPost(state, Compacted, kQueries, control);
                if (!status) {
                    auto lru = reinterpret_cast<__gm__ uint32_t*>(args->lru) + uint64_t(row) * args->lruCount;
                    Simt::VF_CALL<AssignGroupSlots>(Simt::Dim3{32,1,1}, lru, args->lruCount, args->resident,
                        hits, tokens + rowBase, destinations + rowBase, claims, controlUb);
                    PipeBarrier<PIPE_ALL>();
                    status = control.GetValue(0);
                }
                PublishPost(own, Assigned, status, count);
            } else {
                WaitPost(state, Assigned, 1, control);
                status = control.GetValue(0);
            }
            if (!status) {
                auto slots = reinterpret_cast<__gm__ uint32_t*>(args->outputSlots) + qBase;
                Simt::VF_CALL<EmitQuerySlots>(workers, idsUb, valid, slots, claims);
                PipeBarrier<PIPE_ALL>();
            }
            if (timings) timings->liduDone = GetSystemCycle();
            tokens += qBase;
            destinations += qBase;
            if (!status && queue->poisoned) {
                status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
            }
            const uint64_t outputBase = uint64_t(row) * args->outputStride;
            const uint32_t tokenBytes = args->tokenBytes;
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) + mapBase;
            if (!status && count) {
                const uint32_t depth = entity->sq_depth;
                const uint64_t used = queue->sq_producer_index - initialHead;
                const uint64_t outputEnd = outputBase + args->resident;
                const auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
                if (depth < 2 || (depth & (depth - 1)) || used >= depth ||
                    count >= depth - used || pendingCompletions + 1 >= entity->cq_depth) {
                    status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                } else if (!tokenBytes || args->resident > args->outputStride ||
                           outputEnd > entity->local_hbm_size / tokenBytes ||
                           outputEnd > UINT32_MAX / tokenBytes || entity->remote_host_ddr_size < tokenBytes) {
                    status = invalid;
                } else {
                    Duplicate(control[8], 0U, 8);
                    PipeBarrier<PIPE_ALL>();
                    Simt::VF_CALL<lifetchv2::ValidateReadSources>(Simt::Dim3{256, 1, 1},
                        tokens, addresses, reinterpret_cast<__ubuf__ uint32_t*>(control[12].GetPhyAddr()),
                        count, entity->remote_host_ddr_address, entity->remote_host_ddr_size - tokenBytes, invalid);
                    PipeBarrier<PIPE_ALL>();
                    status = control.GetValue(12);
                }
            }
            // Do not overwrite a victim if any of this row's queues or addresses
            // are invalid. All four lanes validate before any rings its doorbell.
            PublishPost(own, Validated, status, count);
            WaitPost(state, Validated, kQueries, control);
            for (uint32_t i = 0; i < kQueries; ++i) status |= control.GetValue(i);
            if (!status && count) {
                PostReadBatch(entity, queue, jetty->registeredAddressDelta,
                    entity->local_hbm_address, tokenBytes, tokens, destinations, addresses,
                    uint32_t(outputBase), post, post[bank], post[2 * bank], post[3 * bank],
                    post[3 * bank + bank * kWordsPerWqe], count);
                ++pendingCompletions;
            }
            if (timings) timings->postDone = GetSystemCycle();
            rowErrors[row] = status;
            rowMisses[row] = status ? 0 : count;
            PublishPost(own, Posted, status, rowMisses[row]);
            WaitPost(state, Posted, kQueries, control);
        }
    }

    // All groups finish submission before the single terminal drain per Jetty.
    for (uint32_t g = 0; g < groups && g < schedule.batchPerRound; ++g) {
        uint32_t round = schedule.RoundCount() - 1;
        if (g >= schedule.RowCount(round)) --round;
        const uint32_t last = g + (schedule.RowCount(round) - 1 - g) / groups * groups;
        const uint32_t row = schedule.FirstRow(round) + last;
        WaitPost(allState + row * kQueries * kPostWords, Posted, kQueries, control);
    }
    const auto completion = DrainQueue(entity, queue, pendingCompletions);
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
        for (uint32_t local = group; local < n; local += groups) {
            const uint32_t row = first + local, index = row * kQueries + q;
            auto state = allState + row * kQueries * kPostWords;
            PublishPost(state + q * kPostWords, Completed, rowErrors[row], rowMisses[row], completion.error != 0);
            WaitPost(state, Completed, kQueries, control);
            uint32_t status = 0, total = 0;
            for (uint32_t i = 0; i < kQueries; ++i) {
                status |= control.GetValue(i);
                const uint32_t count = control.GetValue(4 + i);
                total += count;
                if (count && control.GetValue(8 + i)) status |= static_cast<uint32_t>(LiduStatus::TransportFailure);
            }
            const uint32_t count = rowMisses[row];
            if (!status && count) {
                const uint64_t base = uint64_t(index) * kTopK;
                auto map = reinterpret_cast<__gm__ uint32_t*>(args->tokenToSlot) + uint64_t(row) * history;
                auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(row) * args->resident;
                auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + base;
                auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + base;
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims>(threads, map, inverse, destinations, count, history);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots>(threads, map, inverse, tokens, destinations, count);
                PipeBarrier<PIPE_ALL>();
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
