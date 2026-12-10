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
__simt_callee__ inline uint64_t V2OutputSlot(__gm__ int32_t* pages, uint32_t slot,
    uint32_t base, uint32_t step) {
    constexpr uint32_t pageTokens = 128;
    if (!pages) return uint64_t(base) + uint64_t(slot) * step;
    const int32_t page = asc_ldcg(pages + slot / pageTokens);
    return page < 0 ? UINT64_MAX : (uint64_t(page) * pageTokens + slot % pageTokens) * step;
}
#include "follower_gather.h"

// Same ABC ring addressing as V1's DirectTailSlot.
struct TailRange {
    uint32_t begin, end, capacity;
};

__simt_callee__ inline uint32_t V2TailSlot(uint32_t token, uint32_t resident, TailRange tail) {
    if (token >= tail.begin && token < tail.end && token - tail.begin < tail.capacity) {
        return resident + token % tail.capacity;
    }
    return UINT32_MAX;
}

template<typename Slot>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PrepareV2Misses(
    __ubuf__ uint32_t* ids, uint32_t valid, uint32_t length, uint32_t resident, uint32_t mapLength,
    __gm__ Slot* residentMap, __gm__ uint32_t* lruBitmap, TailRange tail, __ubuf__ uint32_t* input,
    __ubuf__ uint32_t* counter) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    const uint32_t lane = thread % 32;
    for (uint32_t base = thread - lane; base < valid; base += 512) {
        const uint32_t pos = base + lane;
        const bool active = pos < valid;
        const uint32_t token = active ? ids[pos] : 0;
        const uint32_t abcSlot = active && token < length ? V2TailSlot(token, resident, tail) : UINT32_MAX;
        const bool validToken = active && token < length && (token < mapLength || abcSlot != UINT32_MAX);
        const uint32_t slot = validToken && abcSlot == UINT32_MAX ? asc_ldcg(residentMap + token) : abcSlot;
        const uint32_t invalid = asc_ballot(active && !validToken);
        if (lane == 0 && invalid) asc_atomic_or(counter + 8, 1U);
        const bool miss = validToken && abcSlot == UINT32_MAX && (slot >= resident ||
            (lruBitmap && (asc_ldcg(lruBitmap + slot / 32) & (1U << (slot % 32)))));
        const uint32_t mask = asc_ballot(miss);
        uint32_t start = 0;
        if (lane == 0 && mask) start = asc_atomic_add(counter, __popc(mask));
        start = asc_shfl(start, 0);
        if (miss) input[start + __popc(mask & ((1U << lane) - 1))] = token;
        if (validToken) ids[pos] = miss ? token | lifetchv2::kMissTokenTag : slot;
    }
}

// Adapt V1's protected-slot bitmap: keep the candidate prefix and add
// slots that neither belong to it nor hold a selected resident token.
template<typename Slot>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ExtendV2Lru(
    __gm__ uint32_t* selected, const __gm__ uint32_t* modelRows, uint32_t row,
    __gm__ Slot* map, uint32_t history,
    __gm__ uint32_t* lru, uint32_t capacity, uint32_t resident, uint32_t unique, TailRange tail,
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint32_t* pending,
    __ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* status) {
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    const uint32_t words = (resident + 31) / 32;
    for (uint32_t word = thread; word < words; word += 512) bitmap[word] = 0;
    asc_syncthreads();
    for (uint32_t i = thread; i < capacity; i += 512) {
        const uint32_t slot = asc_ldcg(lru + i);
        if (slot < resident) asc_atomic_or(bitmap + slot / 32, 1U << (slot % 32));
    }
    for (uint32_t i = thread; i < lifetchv2::kRowTopK; i += 512) {
        const uint64_t index = modelRows ? uint64_t(modelRows[row * 4 + i / kTopK]) * kTopK + i % kTopK :
            uint64_t(row) * lifetchv2::kRowTopK + i;
        const uint32_t token = asc_ldcg(selected + index);
        const uint32_t slot = token < history && V2TailSlot(token, resident, tail) == UINT32_MAX ?
            asc_ldcg(map + token) : UINT32_MAX;
        if (slot < resident) asc_atomic_or(bitmap + slot / 32, 1U << (slot % 32));
    }
    asc_syncthreads();
    if (thread == 0) {
        uint32_t ordinal = capacity;
        for (uint32_t word = 0; word < words && ordinal < unique; ++word) {
            uint32_t available = ~bitmap[word];
            while (available && ordinal < unique) {
                const uint32_t slot = word * 32 + uint32_t(__ffs(int32_t(available)) - 1);
                if (slot >= resident) break;
                const uint32_t token = asc_ldcg(tokens + ordinal);
                asc_stcg(destinations + ordinal, slot);
                asc_stcg(pending + token, slot);
                ++ordinal;
                available &= available - 1;
            }
        }
        *status = ordinal == unique ? 0U : static_cast<uint32_t>(lifetchv2::LiduStatus::InsufficientSlots);
        asc_threadfence();
    }
}

__simt_callee__ inline uint64_t V2DdrAddress(__gm__ uint64_t* addresses, uint32_t token,
    uint32_t ddrTokenStride) {
    if (!ddrTokenStride) return asc_ldcg(addresses + token);
    constexpr uint32_t pageTokens = 128;
    const uint64_t base = asc_ldcg(addresses + token / pageTokens);
    return base ? base + uint64_t(token % pageTokens) * ddrTokenStride : 0;
}

// Resolve output slots and validate the packed read addresses in one pass.
template<bool Interleaved>
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void EmitV2Slots(
    __ubuf__ uint32_t* ids, uint32_t valid, __gm__ uint32_t* mapping,
    uint32_t owned, __gm__ uint32_t* tokens, __gm__ uint64_t* addresses, __ubuf__ uint32_t* status,
    uint64_t remoteBase, uint64_t maxOffset, uint32_t invalid,
    __ubuf__ uint32_t* sfa, uint32_t width, uint32_t lane,
    __gm__ int32_t* pages, __gm__ uint32_t* destinations, uint32_t step, uint64_t outputCapacity, uint32_t ddrTokenStride) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < kTopK; i += 512) {
        uint32_t entry = i < valid ? ids[i] : UINT32_MAX;
        if (entry != UINT32_MAX && (entry & lifetchv2::kMissTokenTag)) {
            entry = asc_ldcg(mapping + (entry & ~lifetchv2::kMissTokenTag));
        }
        ids[i] = entry;
        if constexpr (Interleaved) sfa[i] = entry == UINT32_MAX ? entry : entry * width + lane;
        if (i < owned) {
            const uint32_t token = asc_ldcg(tokens + i);
            const uint64_t address = V2DdrAddress(addresses, token, ddrTokenStride);
            if (!address || address < remoteBase || address - remoteBase > maxOffset ||
                (pages && V2OutputSlot(pages, asc_ldcg(destinations + i), 0, step) >= outputCapacity)) {
                asc_atomic_or(status, invalid);
            }
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void LoadPostChunk(
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    uint32_t count, uint32_t outputBase, uint32_t slotStep, __gm__ int32_t* pages, __ubuf__ uint32_t* slots,
    __ubuf__ uint32_t* lo, __ubuf__ uint32_t* hi, uint32_t ddrTokenStride) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 256) {
        const uint64_t address = V2DdrAddress(addresses, asc_ldcg(tokens + i), ddrTokenStride);
        slots[i] = uint32_t(V2OutputSlot(pages, asc_ldcg(destinations + i), outputBase, slotStep));
        lo[i] = uint32_t(address);
        hi[i] = uint32_t(address >> 32);
    }
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PublishServiceStatus(
    __gm__ uint32_t* status, uint32_t value) {
    if (!AscendC::Simt::GetThreadIdx()) asc_stcg(status, value);
}

__aicore__ inline void WriteServiceSlots(const __gm__ lifetchv2::OwnerStateLayout* layout,
    uint64_t base, AscendC::LocalTensor<uint32_t> slots, AscendC::LocalTensor<uint32_t> converted) {
    AscendC::GlobalTensor<uint32_t> dst;
    dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(layout->lruOutput) + base);
    AscendC::DataCopy(dst, slots, kTopK);
    if (layout->sfaOutput) {
        dst.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(layout->sfaOutput) + base);
        AscendC::DataCopy(dst, converted, kTopK);
    }
}

__aicore__ inline uint64_t DrainPostRequest(
    __gm__ const lifetchv2::UrmaEntity* entity, __gm__ lifetchv2::UrmaQueueState* queue,
    __gm__ lifetchv2::PostTrace* receipt) {
    const auto completion = DrainQueue(entity, queue, 1);
    if (receipt) {
        receipt->requestCq = AscendC::GetSystemCycle();
        lifetchv2::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(receipt), sizeof(*receipt));
    }
    if (completion.error) {
        queue->poisoned = 1;
        queue->last_error = completion.error;
    }
    return completion.error;
}

template<typename Slot>
__aicore__ inline void RunPost(__gm__ const lifetchv2::ScoreBindings* args,
    const __gm__ lifetchv2::GatherBindings* gather,
    const __gm__ lifetchv2::OwnerStateLayout* ownerState,
    const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history, uint32_t tailStride, const __gm__ uint32_t* sources) {
    using namespace AscendC;
    using namespace lifetchv2;
    const uint32_t group = lane / kQueries, q = lane % kQueries;
    const uint32_t groups = schedule.postAivs / kQueries;
    if (group >= schedule.batchPerRound) return;
    lifetchv2::GatherBindings gatherConfig{};
    uint32_t localGatherPrefix = 0;
    const uint32_t activeGroups = Shorter(groups, schedule.batchPerRound);
    if (gather && q == 1) {
        gatherConfig = {gather->indices, gather->offsets, gather->outputIndices, gather->count,
            gather->capacity, gather->layerGroups, gather->ownerGroup, gather->qcap};
    }
    const uint32_t mapStride = ownerState ? (ownerState->tokenStride & ~kCompactTokenMap) : history;
    const uint32_t mapLength = ownerState ? ownerState->tokenCapacity : history;
    const uint32_t inverseStride = ownerState ? ownerState->slotStride : args->resident;
    const uint32_t addressStride = ownerState ? (ownerState->addressStride & ~(kPagedTarget | kPagedDdr)) : history;
    const auto paged = ownerState && (ownerState->addressStride & kPagedTarget) ?
        reinterpret_cast<__gm__ const PagedOwnerStateLayout*>(ownerState) : nullptr;
    const uint32_t ddrTokenStride = ownerState && (ownerState->addressStride & kPagedDdr) ?
        uint32_t(reinterpret_cast<__gm__ const PagedOwnerStateLayout*>(ownerState)->ddrTokenStride) : 0;
    const auto pageTable = paged ? reinterpret_cast<__gm__ int32_t*>(paged->blockTable) : nullptr;
    const auto entries = paged ? reinterpret_cast<__gm__ const int32_t*>(paged->entries) : nullptr;
    const auto sourceRows = paged && sources ? sources + schedule.batch : nullptr;
    uint32_t decodeRows[kMaxBatch];
    for (uint32_t row = 0; row < schedule.batch; ++row) {
        const uint32_t original = sourceRows ? sourceRows[row] >> 16 : 0;
        decodeRows[row] = original ? original - 1 : row;
    }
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
    const auto modelRows = ownerState ?
        reinterpret_cast<__gm__ const uint32_t*>(ownerState->modelRows) : nullptr;
    auto selectedBase = reinterpret_cast<__gm__ uint32_t*>(modelRows ?
        ownerState->logicalOutput : args->selected);
    GlobalTensor<uint32_t> selected;
    selected.SetGlobalBuffer(selectedBase);
    uint64_t modelBases[kMaxBatch]{};
    auto queryLengths = reinterpret_cast<__gm__ const uint32_t*>(args->queryLengths);
    auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    auto queryEnds = reinterpret_cast<__gm__ const uint32_t*>(args->queryEnds);
    const auto rowOwners = reinterpret_cast<__gm__ const uint32_t*>(args->rowOwners);
    const auto tailBounds = reinterpret_cast<__gm__ const uint32_t*>(args->tailBounds);
    auto readyFlags = reinterpret_cast<__gm__ uint64_t*>(args->ready);
    auto allState = reinterpret_cast<__gm__ uint32_t*>(args->postState);
    auto trace = reinterpret_cast<__gm__ PostTrace*>(args->postTrace);
    auto jetty = reinterpret_cast<__gm__ const JettyBinding*>(args->jettys) + lane;
    auto entity = reinterpret_cast<__gm__ const UrmaEntity*>(jetty->entity);
    const auto leaderEntity = reinterpret_cast<__gm__ const UrmaEntity*>((jetty - q)->entity);
    auto queue = reinterpret_cast<__gm__ UrmaQueueState*>(jetty->queue);
    if (!q) CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint64_t initialHead = q ? 0 : queue->sq_producer_index;
    bool queueInitialized = q || queue->initialized;
    // V1 packs one request per Jetty. V2 owns this SQ across multiple
    // requests. Keep its authoritative head on the submitting AIV; the
    // packer's SIMT GM load is not ordered with scalar queue-head stores.
    uint64_t nextHead = initialHead;
    uint64_t retiredHead = initialHead, windowError = 0;
    uint32_t pendingRow = kMaxBatch;
    uint32_t rowErrors[kMaxBatch]{}, rowMisses[kMaxBatch]{};

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const uint32_t bias = ScoreAlignmentBias(round);
        const uint32_t producers = scoreCores * lifetchv2::kVectorsPerCube;
        uint32_t lengths[kMaxBatch];
        ScoreRow ordered[kMaxBatch];
        for (uint32_t i = 0; i < n; ++i) lengths[i] = Shorter(keyLengths[first + i], history);
        const uint64_t total = OrderScoreRows(schedule, round, lengths, ordered);
        for (uint32_t local = group; local < n; local += groups) {
            const uint32_t row = first + local, index = row * kQueries + q;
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
                timings->start = GetSystemCycle();
            }
            const uint32_t visible = q < queryLengths[row] ?
                (queryEnds ? Shorter(length, queryEnds[index]) : length) : 0;
            const uint32_t valid = Shorter(visible, kTopK);
            const uint64_t qBase = uint64_t(index) * kTopK;
            const uint64_t selectedBaseOffset = modelRows ? uint64_t(modelRows[index]) * kTopK : qBase;
            if (modelRows) modelBases[row] = selectedBaseOffset;
            const bool topkDetail = timings && timings->topkDetail;
            uint64_t topkTicks[3]{};
            auto ids = select.Select(scores[uint64_t(index) * stride], visible, topkDetail ? topkTicks : nullptr, post.ReinterpretCast<uint16_t>());
            const auto writeBegin = topkDetail ? GetSystemCycle() : 0;
            const auto idsUb = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
            const uint64_t rowBase = uint64_t(row) * kRowTopK;
            const uint64_t mapBase = uint64_t(row) * history;
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(selected[selectedBaseOffset], ids, kTopK);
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

            const uint32_t owner = rowOwners ? rowOwners[row] : row;
            const uint32_t tableRow = ownerState ? owner : row;
            auto map = reinterpret_cast<__gm__ Slot*>(args->tokenToSlot) + uint64_t(tableRow) * mapStride;
            auto pending = reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots) + mapBase;
            auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + rowBase;
            auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + rowBase;
            auto lru = reinterpret_cast<__gm__ uint32_t*>(args->lru) + uint64_t(decodeRows[row]) * args->lruCount;
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) +
                uint64_t(tableRow) * addressStride;
            const uint32_t slotStep = args->outputSlotStep ? uint32_t(args->outputSlotStep) : 1U;
            const auto pages = pageTable ? pageTable + uint64_t(decodeRows[row]) * paged->blockStride : nullptr;
            const bool residentRow = entries && entries[decodeRows[row]] == -1;
            const uint64_t outputBase = pages ? 0 : uint64_t(owner) * args->outputStride * slotStep;
            TailRange tail{};
            if (!residentRow && tailBounds && queryLengths[row]) {
                tail = {tailBounds[decodeRows[row] * tailStride], tailBounds[decodeRows[row] * tailStride + 1],
                        args->outputStride > args->resident ? args->outputStride - args->resident : 0U};
            }
            const uint32_t tokenBytes = args->tokenBytes;
            const uint32_t capacity = args->lruCount;
            const auto bitmap = args->lruBitmap ?
                reinterpret_cast<__gm__ uint32_t*>(args->lruBitmap) +
                    uint64_t(decodeRows[row]) * ((args->resident + 31) / 32) : nullptr;
            Duplicate(control, 0U, 16);
            PipeBarrier<PIPE_ALL>();
            auto workers = Simt::Dim3{512,1,1};
            if (!residentRow) Simt::VF_CALL<PrepareV2Misses<Slot>>(workers, idsUb, valid, visible, args->resident, mapLength, map, bitmap, tail,
                reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), controlUb);
            PipeBarrier<PIPE_ALL>();
            uint32_t status = control.GetValue(8);
            const uint64_t outputEnd = outputBase + uint64_t(tail.begin < tail.end ? args->outputStride : args->resident) * slotStep;
            if (!pages && (outputEnd > UINT32_MAX || (tail.begin < tail.end &&
                    (!tail.capacity || !tokenBytes || outputEnd > leaderEntity->local_hbm_size / tokenBytes)))) {
                status |= static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
            }
            const uint32_t misses = status ? 0 : control.GetValue(0);
            uint32_t unique = 0;
            {
                Duplicate(control, 0U, 16);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<PackUniqueLocal>(workers,
                    reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), misses, q, pending,
                    reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr()), controlUb,
                    state + kCursorLine * kPostWords, lru, capacity, args->resident, tokens, destinations,
                    templateWords, reinterpret_cast<__ubuf__ uint32_t*>(cfg.GetPhyAddr()), state);
                PipeBarrier<PIPE_ALL>();
                unique = control.GetValue(13);
                status |= control.GetValue(8);
            }
            // Pack published a dense row-wide list. The Q that discovered a
            // miss no longer determines which Jetty sends or commits it.
            if (unique > capacity) {
                if (!q) {
                    Simt::VF_CALL<ExtendV2Lru<Slot>>(workers,
                        selectedBase, modelRows, row, map, mapLength,
                        lru, capacity, args->resident, unique, tail, tokens, destinations, pending,
                        reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), controlUb + 8);
                    PipeBarrier<PIPE_ALL>();
                    PublishPost(own, SlotsExpanded, control.GetValue(8), 0);
                } else {
                    WaitPost(state, SlotsExpanded, 1, control);
                    status |= control.GetValue(0);
                }
                if (!q) status |= control.GetValue(8);
            }
            const uint32_t begin = unique * q / kQueries;
            const uint32_t count = unique * (q + 1) / kQueries - begin;
            if (!status && !q && queue->poisoned) {
                status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
            }
            if (!status && !q && unique) {
                const uint32_t depth = entity->sq_depth;
                const uint64_t used = nextHead - retiredHead;
                const auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
                if (depth < 2 || (depth & (depth - 1)) || entity->cq_depth < 2 ||
                    used >= depth || unique >= depth - used) {
                    status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
                } else if (!tokenBytes || args->resident > args->outputStride ||
                           (!pages && (outputEnd > entity->local_hbm_size / tokenBytes ||
                           outputEnd > UINT32_MAX / tokenBytes)) || entity->remote_host_ddr_size < tokenBytes) {
                    status = invalid;
                }
            }
            // PackUniqueLocal already joins mapping publication across the Q lanes.
            // Output slots are scratch until all lanes validate and submit.
            if (!status) {
                Duplicate(control[8], 0U, 8);
                PipeBarrier<PIPE_ALL>();
                const uint64_t remoteBase = leaderEntity->remote_host_ddr_address;
                const uint64_t remoteSize = leaderEntity->remote_host_ddr_size;
                const uint64_t maxOffset = remoteSize >= tokenBytes ? remoteSize - tokenBytes : 0;
                constexpr auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
                const uint64_t outputCapacity = tokenBytes ?
                    (leaderEntity->local_hbm_size < UINT32_MAX ? leaderEntity->local_hbm_size : UINT32_MAX) / tokenBytes : 0;
                if (modelRows && ownerState->sfaOutput) {
                    Simt::VF_CALL<EmitV2Slots<true>>(workers, idsUb, valid, pending,
                        count, tokens + begin, addresses, controlUb + 8, remoteBase, maxOffset, invalid,
                        reinterpret_cast<__ubuf__ uint32_t*>(post.GetPhyAddr()), ownerState->sfaWidth, ownerState->sfaLane,
                        pages, destinations + begin, slotStep, outputCapacity, ddrTokenStride);
                } else {
                    Simt::VF_CALL<EmitV2Slots<false>>(workers, idsUb, valid, pending,
                        count, tokens + begin, addresses, controlUb + 8, remoteBase, maxOffset, invalid,
                        nullptr, 0U, 0U, pages, destinations + begin, slotStep, outputCapacity, ddrTokenStride);
                }
                PipeBarrier<PIPE_ALL>();
                status = control.GetValue(8);
                if (modelRows) {
                    // WaitPost drains these stores before this lane reuses UB.
                    WriteServiceSlots(ownerState, selectedBaseOffset, ids, post);
                } else {
                    GlobalTensor<uint32_t> slots;
                    slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
                    DataCopy(slots[qBase], ids, kTopK);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            if (timings) timings->liduDone = GetSystemCycle();
            // Do not overwrite a victim if any of this row's queues or addresses
            // are invalid. All four lanes validate before any rings its doorbell.
            PublishPost(own, Validated, status, count);
            WaitPost(state, Validated, kQueries, control);
            for (uint32_t i = 0; i < kQueries; ++i) status |= control.GetValue(i);
            // The leader sends the dense list. Each lane installs its own
            // slice after validation; final status is gated on leader CQ.
            auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(tableRow) * inverseStride;
            uint64_t firstWqe = 0, loadTicks = 0, submitTicks = 0;
            const bool installFollowerSlots = !status && q && count;
            // Descriptor conversion reads the validated plan. Start it alongside
            // the leader's WQE construction before installing this lane's map slice.
            if (gather && q == 1) {
                const auto start = trace ? GetSystemCycle() : 0;
                const bool finalRow = local + groups >= n &&
                    (round + 1 == schedule.RoundCount() || group >= schedule.RowCount(round + 1));
                const uint32_t finalGroups = finalRow ? activeGroups : 0U;
                if (BuildFollowerRow(gatherConfig, allState, tokens, destinations, row, schedule.batch,
                    owner, uint32_t(outputBase), slotStep, pages, unique, status, finalGroups,
                    activeGroups == 1 ? &localGatherPrefix : nullptr, control)) {
                    status |= static_cast<uint32_t>(LiduStatus::GatherCapacity);
                }
                if (trace) {
                    GlobalTensor<uint64_t> phase;
                    phase.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(own));
                    phase.SetValue(4, start);
                    phase.SetValue(5, GetSystemCycle());
                }
            }
            if (installFollowerSlots) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims<Slot>>(threads, map, inverse, destinations + begin, count, mapLength, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots<Slot>>(threads, map, inverse, tokens + begin, destinations + begin, count,
                    args->resident, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
            }
            const bool waitPreviousRound = !q && round && local == group;
            const bool stageOnly = waitPreviousRound || pendingRow != kMaxBatch;
            const uint64_t requestHead = nextHead;
            if (!status && !q && unique) {
                // Ordinary AIV Get shares these cursors and resets them on first use.
                if (!queueInitialized) {
                    queue->magic = kQueueMagic;
                    queue->initialized = 1;
                    queueInitialized = true;
                }
                uint32_t sent = 0;
                while (sent < unique) {
                    const uint32_t chunk = Shorter(unique - sent, kTopK);
                    const uint64_t loadBegin = timings ? GetSystemCycle() : 0;
                    Simt::VF_CALL<LoadPostChunk>(Simt::Dim3{256,1,1}, tokens + sent, destinations + sent,
                        addresses, chunk, uint32_t(outputBase), slotStep, pages,
                        reinterpret_cast<__ubuf__ uint32_t*>(dest.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(lo.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(hi.GetPhyAddr()), ddrTokenStride);
                    PipeBarrier<PIPE_ALL>();
                    const uint64_t submitBegin = timings ? GetSystemCycle() : 0;
                    if (timings) loadTicks += submitBegin - loadBegin;
                    SubmitTerminalWqes(jetty, tokenBytes, dest, workspace, lo, hi,
                        cfg, requestHead + sent, chunk, sent + chunk == unique,
                        !stageOnly, timings ? &firstWqe : nullptr);
                    if (timings) submitTicks += GetSystemCycle() - submitBegin;
                    sent += chunk;
                }
            }
            const uint64_t stagedAt = timings && !q && !status && unique && stageOnly ? GetSystemCycle() : 0;
            // Staged SQ writes are invisible to the NIC until the doorbell.
            if (!q && pendingRow != kMaxBatch && (waitPreviousRound || (!status && unique))) {
                windowError = DrainPostRequest(entity, queue, trace ? trace + pendingRow * kQueries : nullptr);
                pendingRow = kMaxBatch;
                if (!windowError) retiredHead = nextHead;
            }
            if (waitPreviousRound) {
                const uint32_t prev = schedule.FirstRow(round - 1);
                const uint32_t prevCount = schedule.RowCount(round - 1);
                const uint32_t last = prev + group + (prevCount - 1 - group) / groups * groups;
                PublishPost(allState + last * kStateWords, RoundDrained, rowErrors[last], rowMisses[last],
                            uint32_t(windowError));
                for (uint32_t g = 0; g < groups && g < prevCount; ++g) {
                    const uint32_t peer = prev + g + (prevCount - 1 - g) / groups * groups;
                    WaitPost(allState + peer * kStateWords, RoundDrained, 1, control);
                }
            }
            if (!q && windowError && !status) status = static_cast<uint32_t>(LiduStatus::TransportFailure);
            if (!status && !q && unique) {
                if (stageOnly) {
                    PublishStagedWqes(entity, queue, requestHead, unique, timings ? &firstWqe : nullptr);
                }
                nextHead = requestHead + unique;
                pendingRow = row;
            }
            if (timings) {
                timings->postDone = GetSystemCycle();
                timings->firstWqe = firstWqe;
                timings->requestCq = 0;
                GlobalTensor<uint32_t> line;
                line.SetGlobalBuffer(own);
                line.SetValue(TraceLoadTicks, uint32_t(loadTicks));
                line.SetValue(TraceSubmitTicks, uint32_t(submitTicks));
                line.SetValue(TraceStagedLow, uint32_t(stagedAt));
                line.SetValue(TraceStagedHigh, uint32_t(stagedAt >> 32));
            }
            if (!status && !q && count) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims<Slot>>(threads, map, inverse, destinations + begin, count, mapLength, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots<Slot>>(threads, map, inverse, tokens + begin, destinations + begin, count,
                    args->resident, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
            }
            PublishPost(own, Posted, status, !q && !status ? unique : 0);
            WaitPost(state, Posted, kQueries, control);
            rowErrors[row] = control.GetValue(0) | control.GetValue(1) |
                control.GetValue(2) | control.GetValue(3);
            // The leader owns all WQEs for this request.
            rowMisses[row] = control.GetValue(4);
        }
        // Leaders without a next-round row must still publish this receipt.
        if (!q && group < n && (round + 1 == schedule.RoundCount() || group >= schedule.RowCount(round + 1))) {
            if (pendingRow != kMaxBatch) {
                windowError = DrainPostRequest(entity, queue, trace ? trace + pendingRow * kQueries : nullptr);
                pendingRow = kMaxBatch;
                if (!windowError) retiredHead = nextHead;
            }
            const uint32_t last = first + group + (n - 1 - group) / groups * groups;
            PublishPost(allState + last * kStateWords, RoundDrained, rowErrors[last], rowMisses[last],
                        uint32_t(windowError));
        }
    }

    const uint64_t cqDone = trace ? GetSystemCycle() : 0;
    if (!q) CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    auto groupCompletion = allState + group * kStateWords;
    uint32_t cqError = uint32_t(windowError);
    if (!q && !cqError && queue->poisoned) cqError = uint32_t(queue->last_error);
    if (!q) {
        PublishPost(groupCompletion, Completed, rowErrors[group], rowMisses[group], cqError);
    } else {
        WaitPost(groupCompletion, Completed, 1, control);
        cqError = control.GetValue(8);
    }
    GlobalTensor<uint32_t> statusOut, countOut;
    statusOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->rowStatus));
    countOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->missCounts));
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        for (uint32_t local = group; local < n; local += groups) {
            const uint32_t row = first + local, index = row * kQueries + q;
            const uint32_t total = rowMisses[row];
            uint32_t status = rowErrors[row];
            if (total && cqError) status |= static_cast<uint32_t>(LiduStatus::TransportFailure);
            if (!q && row != group) {
                PublishPost(allState + row * kStateWords, Completed, rowErrors[row], total, cqError);
            }
            if (modelRows) {
                if (status) {
                    Duplicate(post, UINT32_MAX, kTopK);
                    PipeBarrier<PIPE_ALL>();
                    WriteServiceSlots(ownerState, modelBases[row], post, post);
                    PipeBarrier<PIPE_ALL>();
                }
                if (!q) {
                    Simt::VF_CALL<PublishServiceStatus>(Simt::Dim3{32,1,1},
                        reinterpret_cast<__gm__ uint32_t*>(ownerState->statusOutput) + decodeRows[row],
                        status | (((total && cqError) || (rowErrors[row] & 0xffU) ==
                            static_cast<uint32_t>(LiduStatus::TransportFailure)) ?
                            ((cqError & 0x7fU) << 9) | (cqError & 0xffff0000U) : 0U));
                    PipeBarrier<PIPE_ALL>();
                }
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
