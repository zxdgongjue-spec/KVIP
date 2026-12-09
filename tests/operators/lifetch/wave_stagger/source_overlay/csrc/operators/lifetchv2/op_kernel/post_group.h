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

#include "terminal_pack.h"

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PrepareV2Misses(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t length, uint32_t resident,
    __gm__ uint32_t* residentMap, __ubuf__ uint32_t* input,
    __ubuf__ uint32_t* counter) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    const uint32_t lane = thread % 32;
    for (uint32_t base = thread - lane; base < valid; base += 512) {
        const uint32_t pos = base + lane;
        const bool active = pos < valid;
        const uint32_t token = active ? ids[pos] : 0;
        const bool validToken = active && token < length;
        const uint32_t slot = validToken ? asc_ldcg(residentMap + token) : UINT32_MAX;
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

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void ValidatePostPacket(
    __gm__ uint32_t* tokens, __gm__ uint64_t* addresses, uint32_t count,
    __ubuf__ uint32_t* status, uint64_t remoteBase, uint64_t maxOffset, uint32_t invalid) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 256) {
        const uint64_t address = asc_ldcg(addresses + asc_ldcg(tokens + i));
        if (address < remoteBase || address - remoteBase > maxOffset) {
            asc_atomic_or(status, invalid);
        }
    }
}

__aicore__ inline void PreparePostPacket(const __gm__ lifetchv2::JettyBinding* jetty,
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    uint32_t tokenBytes, uint32_t count, uint32_t outputBase, LocalTensor<uint32_t> dest,
    LocalTensor<uint32_t> workspace, LocalTensor<uint32_t> lo, LocalTensor<uint32_t> hi,
    LocalTensor<uint32_t> cfg, uint64_t head, bool complete, bool publish, bool trace,
    uint64_t& firstWqe, uint64_t& loadTicks, uint64_t& submitTicks) {
    const uint64_t loadBegin = trace ? GetSystemCycle() : 0;
    Simt::VF_CALL<LoadPostChunk>(Simt::Dim3{256,1,1}, tokens, destinations, addresses, count, outputBase,
        reinterpret_cast<__ubuf__ uint32_t*>(dest.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(lo.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(hi.GetPhyAddr()));
    PipeBarrier<PIPE_ALL>();
    const uint64_t submitBegin = trace ? GetSystemCycle() : 0;
    if (trace) loadTicks += submitBegin - loadBegin;
    lifetchv2::SubmitTerminalWqes(jetty, tokenBytes, dest, workspace, lo, hi, cfg, head,
        count, complete, publish, trace ? &firstWqe : nullptr);
    if (trace) submitTicks += GetSystemCycle() - submitBegin;
}

template<bool ExplicitOwners>
__aicore__ inline void WaitAllPosted(const lifetchv2::RoundSchedule& schedule, uint32_t finalGroups,
    __gm__ uint32_t* allState, LocalTensor<uint32_t> control) {
    for (uint32_t g = 0; g < finalGroups && (ExplicitOwners || g < schedule.batchPerRound); ++g) {
        const uint32_t row = schedule.LastPostRow(g, ExplicitOwners);
        if (row < schedule.batch) {
            WaitPost(allState + row * kStateWords, lifetchv2::Posted, kQueries, control);
        }
    }
}

template<bool ExplicitOwners, bool TerminalTrial>
__aicore__ inline void RunPost(__gm__ const lifetchv2::ScoreBindings* args,
    const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history,
    uint32_t terminalMode) {
    using namespace AscendC;
    using namespace lifetchv2;
    static_assert(kQueries == kTerminalSenderCount);
    const uint32_t group = lane / kQueries, q = lane % kQueries;
    const uint32_t finalGroups = schedule.PostGroups(schedule.RoundCount() - 1);
    if (group >= finalGroups || (!ExplicitOwners && group >= schedule.batchPerRound)) return;
    if (ExplicitOwners && schedule.LastPostRow(group, true) == schedule.batch) return;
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
    uint64_t nextHead = initialHead;
    constexpr uint32_t requestWindow = 2;
    uint64_t completionHeads[requestWindow]{};
    uint64_t retiredHead = initialHead, windowError = 0;
    uint32_t pendingCompletions = 0, oldestRequest = 0;
    uint32_t rowErrors[kMaxBatch]{}, rowMisses[kMaxBatch]{};
    const bool earlyCq = TerminalTrial && (terminalMode & kTerminalEarlyCq);
    const uint32_t packetCap = TerminalTrial ? (terminalMode >> kTerminalPacketShift) : 0;

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        const uint32_t groups = schedule.PostGroups(round);
        if (!ExplicitOwners && group >= groups) continue;
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const bool splitPackets = packetCap && round + 1 == schedule.RoundCount();
        const uint32_t bias = ScoreAlignmentBias(round);
        const uint32_t producers = scoreCores * lifetchv2::kVectorsPerCube;
        uint32_t lengths[kMaxBatch];
        ScoreRow ordered[kMaxBatch];
        for (uint32_t i = 0; i < n; ++i) lengths[i] = Shorter(keyLengths[first + i], history);
        const uint64_t total = OrderScoreRows(schedule, round, lengths, ordered);
        for (uint32_t local = ExplicitOwners ? 0 : group; local < n; local += ExplicitOwners ? 1 : groups) {
            const uint32_t row = first + local;
            if (ExplicitOwners && schedule.ExplicitPostOwner(row) != group) continue;
            const uint32_t index = row * kQueries + q;
            const uint32_t length = lengths[local];
            auto state = allState + row * kStateWords;
            auto own = state + q * kPostWords;
            auto timings = trace ? trace + index : nullptr;
            uint32_t rank = 0;
            while (ordered[rank].row != row) ++rank;
            // Match the scorer's snapped boundaries, including empty shards.
            uint64_t active = 0;
            uint32_t previous = 0;
            for (uint32_t core = 0; core < scoreCores; ++core) {
                const uint32_t next = ScoreBoundary(total, scoreCores, core + 1, ordered[rank], bias);
                if (previous != next) active |= uint64_t{3} << (2 * core);
                previous = next;
            }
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
                if (ExplicitOwners && !timings->topkDetail) {
                    timings->reserved = uint64_t(GetBlockIdx()) + 1;
                }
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
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) + mapBase;
            const uint64_t outputBase = uint64_t(row) * args->outputStride;
            const uint32_t tokenBytes = args->tokenBytes;
            const uint32_t capacity = args->lruCount;
            Duplicate(control, 0U, 16);
            PipeBarrier<PIPE_ALL>();
            auto workers = Simt::Dim3{512,1,1};
            Simt::VF_CALL<PrepareV2Misses>(workers, idsUb, valid, visible, args->resident, map,
                reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), controlUb);
            PipeBarrier<PIPE_ALL>();
            uint32_t status = control.GetValue(8);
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
            const uint32_t begin = unique * q / kQueries;
            const uint32_t count = unique * (q + 1) / kQueries - begin;
            uint32_t sendCount = !q ? unique : 0;
            uint32_t largestPacket = 0, packetCount = 0;
            if (splitPackets) {
                sendCount = 0;
                for (TerminalPacketIterator packets{unique, packetCap}; packets.HasNext();) {
                    const auto packet = packets.Next();
                    if (packet.sender != q) continue;
                    sendCount += packet.count;
                    if (packet.count > largestPacket) largestPacket = packet.count;
                    ++packetCount;
                }
            }
            if (!status && (sendCount || !q) && queue->poisoned) {
                status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
            }
            const auto invalidAddress = static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
            if (!status && sendCount) {
                const uint32_t depth = entity->sq_depth;
                const uint64_t used = nextHead - retiredHead;
                const uint64_t outputEnd = outputBase + args->resident;
                if (depth < 2 || (depth & (depth - 1)) || entity->cq_depth <= requestWindow ||
                    used >= depth || sendCount >= depth - used) {
                    status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                } else if (!tokenBytes || args->resident > args->outputStride ||
                           outputEnd > entity->local_hbm_size / tokenBytes ||
                           outputEnd > UINT32_MAX / tokenBytes || entity->remote_host_ddr_size < tokenBytes) {
                    status = invalidAddress;
                }
            }
            // PackUniqueLocal already joins mapping publication across the Q lanes.
            // Output slots are scratch until all lanes validate and submit.
            if (!status) {
                Duplicate(control[8], 0U, 8);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<EmitV2Slots>(workers, idsUb, valid, pending,
                    splitPackets ? 0 : count, tokens + begin, addresses, controlUb + 8,
                    leaderEntity->remote_host_ddr_address,
                    leaderEntity->remote_host_ddr_size >= tokenBytes ? leaderEntity->remote_host_ddr_size - tokenBytes : 0,
                    invalidAddress);
                PipeBarrier<PIPE_ALL>();
                if (splitPackets && sendCount) {
                    if (q) {
                        // The original packer only prepares the leader's
                        // template. Other senders load their own bound SQ.
                        GlobalTensor<uint32_t> boundTemplate;
                        boundTemplate.SetGlobalBuffer(templateWords);
                        DataCopy(cfg, boundTemplate, 32);
                        PipeBarrier<PIPE_ALL>();
                    }
                    for (TerminalPacketIterator packets{unique, packetCap}; packets.HasNext();) {
                        const auto packet = packets.Next();
                        if (packet.sender != q) continue;
                        Simt::VF_CALL<ValidatePostPacket>(Simt::Dim3{256,1,1}, tokens + packet.begin,
                            addresses, packet.count, controlUb + 8, entity->remote_host_ddr_address,
                            entity->remote_host_ddr_size - tokenBytes, invalidAddress);
                        PipeBarrier<PIPE_ALL>();
                    }
                }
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
            // The leader sends the dense list. Each lane installs its own
            // slice after validation; final status is gated on leader CQ.
            auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(row) * args->resident;
            uint64_t firstWqe = 0, loadTicks = 0, submitTicks = 0;
            if (!status && q && count) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims>(threads, map, inverse, destinations + begin, count, history);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots>(threads, map, inverse, tokens + begin, destinations + begin, count);
                PipeBarrier<PIPE_ALL>();
            }
            if (!status && sendCount) {
                const bool stageOnly = pendingCompletions == requestWindow;
                const uint64_t requestHead = nextHead;
                uint32_t sent = 0;
                auto doorbell = reinterpret_cast<__gm__ uint32_t*>(entity->sq_db_va);
                if (splitPackets) {
                    for (TerminalPacketIterator packets{unique, packetCap}; packets.HasNext();) {
                        const auto packet = packets.Next();
                        if (packet.sender != q) continue;
                        PreparePostPacket(jetty, tokens + packet.begin, destinations + packet.begin,
                            addresses, tokenBytes, packet.count, uint32_t(outputBase), dest, workspace,
                            lo, hi, cfg, requestHead + sent, sent + packet.count == sendCount,
                            false, timings != nullptr, firstWqe, loadTicks, submitTicks);
                        sent += packet.count;
                        if (!stageOnly) {
                            RingPost(queue, doorbell, requestHead + sent, timings ? &firstWqe : nullptr);
                        }
                    }
                } else {
                    while (sent < sendCount) {
                        const uint32_t chunk = Shorter(sendCount - sent, kTopK);
                        PreparePostPacket(jetty, tokens + sent, destinations + sent, addresses,
                            tokenBytes, chunk, uint32_t(outputBase), dest, workspace, lo, hi,
                            cfg, requestHead + sent, sent + chunk == sendCount,
                            !stageOnly, timings != nullptr, firstWqe, loadTicks, submitTicks);
                        sent += chunk;
                    }
                }
                if (stageOnly) {
                    const auto completion = DrainQueue(entity, queue, 1);
                    if (completion.error) {
                        windowError = completion.error;
                        queue->poisoned = 1;
                        queue->last_error = windowError;
                        status = static_cast<uint32_t>(LiduStatus::TransportFailure);
                    } else {
                        retiredHead = completionHeads[oldestRequest];
                        oldestRequest = (oldestRequest + 1) % requestWindow;
                        --pendingCompletions;
                        if (splitPackets) {
                            uint64_t tail = requestHead;
                            for (TerminalPacketIterator packets{unique, packetCap}; packets.HasNext();) {
                                const auto packet = packets.Next();
                                if (packet.sender != q) continue;
                                tail += packet.count;
                                RingPost(queue, doorbell, tail, timings ? &firstWqe : nullptr);
                            }
                        } else {
                            PublishStagedWqes(entity, queue, requestHead, sendCount, timings ? &firstWqe : nullptr);
                        }
                    }
                }
                if (!status) {
                    nextHead = requestHead + sendCount;
                    completionHeads[(oldestRequest + pendingCompletions) % requestWindow] = nextHead;
                    ++pendingCompletions;
                }
            }
            if (timings) {
                timings->postDone = GetSystemCycle();
                timings->firstWqe = firstWqe;
                if (TerminalTrial && !topkDetail) {
                    timings->reserved = TerminalTraceWord(GetBlockIdx(), status ? 0 : sendCount,
                        status ? 0 : largestPacket, status ? 0 : packetCount);
                }
                GlobalTensor<uint32_t> line;
                line.SetGlobalBuffer(own);
                line.SetValue(TraceLoadTicks, uint32_t(loadTicks));
                line.SetValue(TraceSubmitTicks, uint32_t(submitTicks));
            }
            if (!status && !q && count) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims>(threads, map, inverse, destinations + begin, count, history);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots>(threads, map, inverse, tokens + begin, destinations + begin, count);
                PipeBarrier<PIPE_ALL>();
            }
            rowErrors[row] = status;
            rowMisses[row] = status ? 0 : sendCount;
            PublishPost(own, Posted, status, rowMisses[row]);
            WaitPost(state, Posted, kQueries, control);
        }
    }

    // A trial group has finished its own Posted rendezvous and can drain its
    // private SQ immediately. Keep the all-groups fence before final status.
    if (!earlyCq) WaitAllPosted<ExplicitOwners>(schedule, finalGroups, allState, control);
    const auto completion = windowError ? CqDrainResult{windowError, 0, 0} :
        DrainQueue(entity, queue, pendingCompletions);
    const uint64_t cqDone = trace ? GetSystemCycle() : 0;
    if (completion.error) {
        queue->poisoned = 1;
        queue->last_error = completion.error;
    }
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    if (earlyCq) WaitAllPosted<ExplicitOwners>(schedule, finalGroups, allState, control);
    GlobalTensor<uint32_t> statusOut, countOut;
    statusOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->rowStatus));
    countOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->missCounts));
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        const uint32_t groups = schedule.PostGroups(round);
        if (!ExplicitOwners && group >= groups) continue;
        for (uint32_t local = ExplicitOwners ? 0 : group; local < n; local += ExplicitOwners ? 1 : groups) {
            const uint32_t row = first + local;
            if (ExplicitOwners && schedule.ExplicitPostOwner(row) != group) continue;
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
