#pragma once

// Included by score.cpp's device implementation.
constexpr uint32_t kReadyThreads = 64;
constexpr uint32_t kTopK = lifetchv2::ScoreTopK::kCount;
constexpr uint32_t kPostWords = lifetchv2::kPostLineWords;

// As in V1 terminal/parallel_post.h, four Q lanes publish private results,
// claim misses by lowest query index, then publish a row-wide read plan.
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
#include "post_fifo_plan.h"
__simt_callee__ inline uint64_t V2OutputSlot(__gm__ int32_t* pages, uint32_t slot,
    uint32_t base, uint32_t step) {
    constexpr uint32_t pageTokens = 128;
    if (!pages) return uint64_t(base) + uint64_t(slot) * step;
    const int32_t page = asc_ldcg(pages + slot / pageTokens);
    return page < 0 ? UINT64_MAX : (uint64_t(page) * pageTokens + slot % pageTokens) * step;
}
#include "follower_gather.h"
#if defined(LIFETCH_V2_MIX_CCU)
#include "post_ccu.h"
#endif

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

// PrepareV2Misses already requires token < row length. Only an export
// table shorter than that row needs another page check for its packed misses.
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ValidateExportPages(
    __gm__ uint32_t* tokens, uint32_t count, uint32_t sourcePages,
    __ubuf__ uint32_t* status, uint32_t invalid) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 512) {
        if (asc_ldcg(tokens + i) / 128 >= sourcePages) asc_atomic_or(status, invalid);
    }
    asc_threadfence();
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

// Reserve FIFO position and descriptor range together. Striped READs have
// independent contiguous address tables on the Fetch lanes.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void PushFetchPlan(
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    uint32_t count, uint32_t outputBase, uint32_t slotStep, __gm__ int32_t* pages,
    uint32_t ddrTokenStride, const __gm__ lifetchv2::FetchBindings* fetch,
    uint32_t lanes, uint32_t rows, __ubuf__ uint32_t* reservation) {
    using namespace lifetchv2;
    const uint32_t thread = AscendC::Simt::GetThreadIdx();
    if (!thread) {
        *reservation = asc_atomic_add(reinterpret_cast<__gm__ uint32_t*>(fetch->tail),
                                      (1U << kFetchOffsetBits) + count);
    }
    asc_syncthreads();
    const uint32_t first = *reservation & kFetchOffsetMask;
    const uint32_t ticket = *reservation >> kFetchOffsetBits;
    auto remote = reinterpret_cast<__gm__ uint64_t*>(fetch->remote);
    auto output = reinterpret_cast<__gm__ uint32_t*>(fetch->slots);
    auto indices = reinterpret_cast<__gm__ uint32_t*>(fetch->indices);
    auto offsets = reinterpret_cast<__gm__ uint32_t*>(fetch->offsets);
    for (uint32_t i = thread; i < count; i += 256) {
        const uint32_t ordinal = first + i;
        const uint32_t index = ordinal / lanes;
        const uint32_t position = (ordinal % lanes) * fetch->laneStride + index;
        asc_stcg(remote + position, V2DdrAddress(addresses, asc_ldcg(tokens + i), ddrTokenStride));
        asc_stcg(output + position, uint32_t(V2OutputSlot(pages, asc_ldcg(destinations + i), outputBase, slotStep)));
        asc_stcg(indices + position, index);
        asc_stcg(offsets + position, 0U);
    }
    asc_threadfence();
    asc_syncthreads();
    if (!thread) {
        auto entry = reinterpret_cast<__gm__ uint32_t*>(fetch->fifo) + ticket * kPostWords;
        // A single store publishes both the end and EOF bit. Zero is empty.
        asc_stcg(entry, (first + count + 1) | (uint32_t(ticket + 1 == rows) << 31));
        asc_threadfence();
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

struct PostGatherConfig {
    lifetchv2::GatherBindings binding{};
    uint64_t outputCapacity{}, checkedSlots{}, groupLimit{};
    uint32_t sourcePages{}, layerGroups{}, ownerGroup{};
    bool unorderedRows{}, preResolved{}, fastPublish{}, aligned{};
};

__aicore__ inline PostGatherConfig ReadPostGather(const __gm__ lifetchv2::GatherBindings* gather,
    bool exportOnly, uint32_t query, uint32_t tokenBytes, const __gm__ KvafBatchGetDirectUrmaEntity* entity) {
    using namespace lifetchv2;
    PostGatherConfig config{};
    if (gather && query == 1) {
        config.binding = {gather->indices, gather->offsets, gather->outputIndices, gather->count,
            gather->capacity, gather->layerGroups, gather->ownerGroup, gather->qcap};
    }
    const auto exported = reinterpret_cast<__gm__ const ExportGatherBindings*>(gather);
    const uint64_t outputWord = exportOnly ? exported->outputCapacity : 0;
    config.unorderedRows = (outputWord & kExportUnorderedRows) != 0;
    config.preResolved = (outputWord & kExportPreResolved) != 0;
    config.fastPublish = (outputWord & kExportFastPublish) != 0;
    config.aligned = (outputWord & kExportAligned) != 0;
    config.outputCapacity = exportOnly ? outputWord &
        ~(kExportUnorderedRows | kExportPreResolved | kExportFastPublish | kExportAligned) :
        (tokenBytes ? entity->local_hbm_size / tokenBytes : 0);
    const uint64_t addressableSlots = exportOnly ? uint64_t(INT32_MAX) + 1 :
        (tokenBytes ? UINT32_MAX / tokenBytes : 0);
    config.checkedSlots = config.outputCapacity < addressableSlots ? config.outputCapacity : addressableSlots;
    config.sourcePages = exportOnly ? gather->qcap : UINT32_MAX;
    config.layerGroups = exportOnly ? gather->layerGroups : 0;
    config.ownerGroup = exportOnly ? gather->ownerGroup : 0;
    config.groupLimit = exportOnly && config.sourcePages ? (uint64_t(INT32_MAX) + 1) / config.sourcePages : 0;
    return config;
}

template<typename Slot, bool FifoOnly = false>
__aicore__ inline void RunPost(__gm__ const lifetchv2::ScoreBindings* args,
    const __gm__ lifetchv2::GatherBindings* gather,
    const __gm__ lifetchv2::OwnerStateLayout* ownerState,
    const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history, uint32_t tailStride,
    const __gm__ uint32_t* sources, const __gm__ lifetchv2::FetchBindings* fetch,
    uint32_t firstRound, uint32_t endRound, const __gm__ lifetchv2::RoundExportBinding* roundExports,
    GM_ADDR postCcuArgs) {
    using namespace AscendC;
    using namespace lifetchv2;
    const uint32_t group = lane / kQueries, q = lane % kQueries;
    const uint32_t groups = FifoOnly ? 4U : schedule.postAivs / kQueries;
    if (group >= schedule.batch) return;
    if constexpr (FifoOnly) {
        // Prune the service, gather and CCU code even without call-site
        // constant propagation. FIFO publishing and validation stay shared.
        ownerState = nullptr;
        gather = nullptr;
        roundExports = nullptr;
        postCcuArgs = nullptr;
    }
    // Paired Post is a full-batch operation. Its compact table has no
    // entries for the interior round boundaries. Persistent ranges use
    // the original one-entry-per-round ABI.
    const auto leases = schedule.PostLeases(postCcuArgs != nullptr);
    if (roundExports && !leases.paired && SplitsExportList(roundExports, firstRound, endRound, schedule.RoundCount())) {
        if (!lane) {
            auto status = reinterpret_cast<__gm__ uint32_t*>(args->rowStatus);
            auto misses = reinterpret_cast<__gm__ uint32_t*>(args->missCounts);
            auto state = reinterpret_cast<__gm__ uint32_t*>(args->postState);
            for (uint32_t round = firstRound; round < endRound;) {
                const uint32_t listEnd = ExportListEndRow(schedule, roundExports, round, endRound);
                auto desc = reinterpret_cast<__gm__ const GatherBindings*>(roundExports[round].gather);
                auto ready = reinterpret_cast<__gm__ uint64_t*>(roundExports[round].ready);
                Simt::VF_CALL<FailExportList>(Simt::Dim3{32,1,1}, status, misses, state,
                    schedule.FirstRow(round), listEnd, reinterpret_cast<__gm__ uint32_t*>(desc->count), ready,
                    args->postTrace ? uint64_t(GetSystemCycle()) : uint64_t{0});
                PipeBarrier<PIPE_ALL>();
                round = 1 + (listEnd - 1) / schedule.batchPerRound;
            }
        }
        return;
    }
    uint32_t localGatherPrefix = 0;
    const uint32_t firstRow = schedule.FirstRow(firstRound);
    const uint32_t endRow = schedule.PastLastRow(endRound);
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
    constexpr uint32_t tile = kScoreTileTokens;
    const uint64_t stride = uint64_t((history + tile - 1) / tile) * tile;

    TPipe pipe;
    ScoreTopK select;
    select.Init(pipe);
    TBuf<TPosition::VECCALC> work, postBuffer;
    pipe.InitBuffer(work, (2 * kReadyThreads + 2) * sizeof(uint64_t));
    // TopK stages a full score chunk here before LIDU reuses the buffer.
    constexpr uint32_t scoreChunkBytes = ScoreTopK::kChunk * sizeof(uint16_t);
    constexpr uint32_t postScratchBytes = 3 * kTopK * sizeof(uint32_t);
    pipe.InitBuffer(postBuffer, scoreChunkBytes > postScratchBytes ? scoreChunkBytes : postScratchBytes);
    auto control = work.Get<uint32_t>();
    auto controlUb = reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr());
    auto clocks = work.Get<uint64_t>();
    auto post = postBuffer.Get<uint32_t>();
    auto packed = post[2 * kTopK];
    auto workspace = select.MissBitmap();

    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(args->scores));
    const auto modelRows = ownerState ?
        reinterpret_cast<__gm__ const uint32_t*>(ownerState->modelRows) : nullptr;
    auto selectedBase = reinterpret_cast<__gm__ uint32_t*>(modelRows ?
        ownerState->logicalOutput : args->selected);
    GlobalTensor<uint32_t> selected;
    selected.SetGlobalBuffer(selectedBase);
    auto queryLengths = reinterpret_cast<__gm__ const uint32_t*>(args->queryLengths);
    auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    auto queryEnds = reinterpret_cast<__gm__ const uint32_t*>(args->queryEnds);
    const auto rowOwners = reinterpret_cast<__gm__ const uint32_t*>(args->rowOwners);
    const auto tailBounds = reinterpret_cast<__gm__ const uint32_t*>(args->tailBounds);
    auto readyFlags = reinterpret_cast<__gm__ uint64_t*>(args->ready);
    auto allState = reinterpret_cast<__gm__ uint32_t*>(args->postState);
    auto trace = reinterpret_cast<__gm__ PostTrace*>(args->postTrace);
    const bool exportOnly = !FifoOnly && !fetch;
    const auto leaderEntity = fetch ?
        reinterpret_cast<__gm__ const KvafBatchGetDirectUrmaEntity*>(fetch->entities) : nullptr;
    const uint32_t tokenBytes = args->tokenBytes;
    const uint64_t remoteBase = exportOnly ? 0 : leaderEntity->remote_host_ddr_address;
    const uint64_t remoteSize = exportOnly ? UINT64_MAX : leaderEntity->remote_host_ddr_size;
    const uint64_t maxOffset = remoteSize >= tokenBytes ? remoteSize - tokenBytes : 0;
    uint32_t listFirst = firstRow, listEnd = roundExports ? firstRow : endRow;
    __gm__ uint64_t* roundReady = nullptr;
    PostGatherConfig plan{};
    if (!roundExports) plan = ReadPostGather(gather, exportOnly, q, tokenBytes, leaderEntity);
    GlobalTensor<uint32_t> statusOut, countOut;
    statusOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->rowStatus));
    countOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->missCounts));

    // FIFO groups 0/1 own the two even-round rows, 2/3 the odd-round rows.
    // There is no per-round export state to advance on the skipped rounds.
    const uint32_t startRound = FifoOnly ? group / 2 : firstRound;
    for (uint32_t round = startRound; round < endRound; round += FifoOnly ? 2U : 1U) {
        const uint32_t first = FifoOnly ? round * 2 : schedule.FirstRow(round);
        const uint32_t n = FifoOnly ? 2U : schedule.RowCount(round);
        const uint32_t list = leases.Index(round);
        bool stripe = false;
        uint32_t planQuery = q;
#if defined(LIFETCH_V2_MIX_CCU)
        const auto ccu = postCcuArgs ?
            reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(postCcuArgs) + list : nullptr;
        stripe = ccu && ccu->pipeline_prime_waves == 1;
        const bool early = stripe && lifetch_stripe::EarlyPostTag(ccu->sequence);
        const bool staged = early && lifetch_stripe::StagedPostTag(ccu->sequence) &&
                            ccu->worker_count == 7 && leases.Rows(n) == 4 && groups == 4 && roundExports;
        const bool directLocal = staged && ccu->sequence ==
            (lifetch_stripe::orderTag | lifetch_stripe::stagedLocal);
        // Only BuildFollowerRow consumes Q1's private binding copy. The
        // striped path reads the live binding directly in the SIMT call.
        if (early) planQuery = 0;
#endif
        // Advance even on rounds skipped by this Post group. Its first assigned
        // row may be in a later round of the same list. Keep the prefix and the
        // list's completion counters alive across all its constituent rounds.
        if (roundExports && first == listEnd) {
            listFirst = first;
            // Each direct Post lease owns exactly one gate. Even a duplicate
            // binding must fail and release both leases independently.
            listEnd = postCcuArgs ? first + leases.Rows(n) : ExportListEndRow(schedule, roundExports, round, endRound);
            gather = reinterpret_cast<__gm__ const GatherBindings*>(roundExports[list].gather);
            plan = ReadPostGather(gather, exportOnly, planQuery, tokenBytes, leaderEntity);
            roundReady = reinterpret_cast<__gm__ uint64_t*>(roundExports[list].ready);
            localGatherPrefix = 0;
        }
        const uint32_t firstLocal = FifoOnly ? group % 2 : (group + groups - first % groups) % groups;
        if (firstLocal >= n) continue;
        const uint32_t listRows = listEnd - listFirst;
        const uint32_t activeGroups = Shorter(groups, listRows);
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const uint32_t bias = ScoreAlignmentBias(round);
        const uint32_t shift = ScoreCoreShift(round, scoreCores);
        const uint32_t producers = scoreCores * lifetchv2::kVectorsPerCube;
#if defined(LIFETCH_V2_MIX_CCU)
        const bool fastPublish = stripe && plan.fastPublish && !plan.unorderedRows &&
            !plan.preResolved && (ccu->worker_count == 6 || ccu->worker_count == 7);
        uint64_t prevCarry = 0, nextCarry = 0;
        bool badCarry = false;
        if (ccu && plan.aligned && !directLocal) {
            // The ordinary eager launch only exports gather columns. Never
            // read the extension there or on the seven-word legacy binding.
            const auto aligned = reinterpret_cast<const __gm__ AlignedGatherBindings*>(gather);
            prevCarry = aligned->prevCarry;
            nextCarry = aligned->nextCarry;
            const bool seven = ccu->worker_count == 7;
            const uint64_t bytes = (seven ? kExportCarryWords7 : kExportCarryWords) * sizeof(uint64_t);
            const uint64_t limit = UINT64_MAX - bytes;
            const bool validNext = !(nextCarry & 63) && nextCarry <= limit;
            const bool overlap = prevCarry && nextCarry &&
                (prevCarry < nextCarry ? nextCarry - prevCarry : prevCarry - nextCarry) < bytes;
            badCarry = !fastPublish || (seven ? !lifetch_stripe::AlignedPostTag(ccu->sequence) :
                ccu->worker_count != 6) || !exportOnly || listRows != 4 || groups != 4 ||
                (prevCarry & 63) || prevCarry > limit || !validNext ||
                bool(prevCarry) != (list != leases.Index(firstRound)) ||
                bool(nextCarry) != (list + 1 < leases.Index(endRound)) ||
                overlap;
            if (badCarry) {
                // Do not dereference a failed input. Propagate the error to
                // the following list when the output line itself is valid.
                prevCarry = 0;
                if (!validNext) nextCarry = 0;
            }
        }
#endif
        uint32_t lengths[FifoOnly ? 2 : kMaxBatch];
        ScoreRow ordered[FifoOnly ? 1 : kMaxBatch];
        for (uint32_t i = 0; i < n; ++i) lengths[i] = Shorter(keyLengths[first + i], history);
        // A staged lease assigns a single row per group. Avoid rebuilding
        // and sorting a full score plan on each of the 16 Post lanes.
        const uint64_t total = FifoOnly ? PostRowPrefix<2>(first, firstLocal, lengths, ordered[0]) :
#if defined(LIFETCH_V2_MIX_CCU)
            staged ? (leases.paired ? PostRowPrefix<2>(first, firstLocal, lengths, ordered[0]) :
                      PostRowPrefix4(first, firstLocal, lengths, ordered[0])) :
#endif
            OrderScoreRows(schedule, round, lengths, ordered);
        for (uint32_t local = firstLocal; local < n; local += groups) {
            const uint32_t row = first + local, index = row * kQueries + q;
            const uint32_t length = lengths[local];
            auto state = allState + row * kStateWords;
            auto own = state + q * kPostWords;
            auto timings = trace ? trace + index : nullptr;
            uint32_t rank = 0;
            if constexpr (!FifoOnly) {
                while (ordered[rank].row != row) ++rank;
            }
            // Match the scorer's snapped boundaries, including empty shards.
            uint64_t active = (FifoOnly || stripe) ? ScoreActiveMask(total, scoreCores, ordered[rank], bias, shift) : 0;
            uint32_t previous = 0;
            for (uint32_t core = 0; !FifoOnly && !stripe && core < scoreCores; ++core) {
                const uint32_t next = ScoreBoundary(total, scoreCores, core + 1, ordered[rank], bias);
                if (previous != next) {
                    const uint32_t physical = (core + scoreCores - shift) % scoreCores;
                    active |= uint64_t{3} << (2 * physical);
                }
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

            const uint32_t original = sourceRows ? sourceRows[row] >> 16 : 0;
            const uint32_t decodeRow = original ? original - 1 : row;
            const uint32_t owner = rowOwners ? rowOwners[row] : row;
            const uint32_t tableRow = ownerState ? owner : row;
            auto map = reinterpret_cast<__gm__ Slot*>(args->tokenToSlot) + uint64_t(tableRow) * mapStride;
            auto pending = reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots) + mapBase;
            auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + rowBase;
            auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + rowBase;
            auto lru = reinterpret_cast<__gm__ uint32_t*>(args->lru) + uint64_t(decodeRow) * args->lruCount;
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) +
                uint64_t(tableRow) * addressStride;
            const uint32_t slotStep = args->outputSlotStep ? uint32_t(args->outputSlotStep) : 1U;
            const auto pages = pageTable ? pageTable + uint64_t(decodeRow) * paged->blockStride : nullptr;
            const bool residentRow = entries && entries[decodeRow] == -1;
            const uint64_t outputBase = pages ? 0 : uint64_t(owner) * args->outputStride * slotStep;
            TailRange tail{};
            if (!residentRow && tailBounds && queryLengths[row]) {
                tail = {tailBounds[decodeRow * tailStride], tailBounds[decodeRow * tailStride + 1],
                        args->outputStride > args->resident ? args->outputStride - args->resident : 0U};
            }
            const uint32_t capacity = args->lruCount;
            const auto bitmap = args->lruBitmap ?
                reinterpret_cast<__gm__ uint32_t*>(args->lruBitmap) +
                    uint64_t(decodeRow) * ((args->resident + 31) / 32) : nullptr;
            Duplicate(control, 0U, 16);
            PipeBarrier<PIPE_ALL>();
            auto workers = Simt::Dim3{512,1,1};
            if (!residentRow) Simt::VF_CALL<PrepareV2Misses<Slot>>(workers, idsUb, valid, visible, args->resident, mapLength, map, bitmap, tail,
                reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), controlUb);
            PipeBarrier<PIPE_ALL>();
            uint32_t status = control.GetValue(8);
            const uint64_t outputEnd = outputBase + uint64_t(tail.begin < tail.end ? args->outputStride : args->resident) * slotStep;
            if (!pages && (outputEnd > UINT32_MAX || (tail.begin < tail.end &&
                    (!tail.capacity || !tokenBytes || outputEnd > plan.outputCapacity)))) {
                status |= static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
            }
            const uint32_t misses = status ? 0 : control.GetValue(0);
            uint32_t unique = 0;
#if defined(LIFETCH_V2_MIX_CCU)
            // topk_.Select is complete. The dense token vector occupies
            // post[4096..6144), disjoint from this lane's slot scratch.
            static_assert(post_pack::tokenOffset == 2 * kTopK);
            static_assert((ScoreTopK::kChunk + kTopK) * sizeof(uint16_t) >= 2 * kTopK * sizeof(uint64_t));
            const bool packAddresses = staged && fastPublish && (plan.aligned != directLocal) && !badCarry &&
                exportOnly && !modelRows && !pages && !ddrTokenStride && !status && tokenBytes == 656 &&
                plan.sourcePages >= (length + 127) / 128;
            bool usedPacked = false;
#endif
            {
                Duplicate(control, 0U, 16);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<PackUniqueLocal>(workers,
                    reinterpret_cast<__ubuf__ uint32_t*>(workspace.GetPhyAddr()), misses, q, pending,
                    reinterpret_cast<__ubuf__ uint32_t*>(packed.GetPhyAddr()), controlUb,
                    state + kCursorLine * kPostWords, lru, capacity, args->resident, tokens, destinations,
                    state
#if defined(LIFETCH_V2_MIX_CCU)
                    , packAddresses ? ccu : nullptr, gather, addresses, owner, outputBase, slotStep,
                    reinterpret_cast<__ubuf__ uint32_t*>(post.GetPhyAddr())
#endif
                    );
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
            uint32_t begin = unique * q / kQueries;
            uint32_t count = unique * (q + 1) / kQueries - begin;
            if (!status && !q && unique &&
                (!tokenBytes || args->resident > args->outputStride ||
                 (!pages && outputEnd > plan.checkedSlots) || remoteSize < tokenBytes)) {
                status = static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
            }
            // The external table groups 128-token pages by owner and layer. All
            // three descriptor columns are signed int32 at the KVAF boundary.
            if (exportOnly && !status && unique) {
                const uint64_t group = uint64_t(owner) * plan.layerGroups + plan.ownerGroup;
                if (tokenBytes != 656 || plan.ownerGroup >= plan.layerGroups || group >= plan.groupLimit) {
                    status = static_cast<uint32_t>(LiduStatus::InvalidTransportAddress);
                }
            }
            // PackUniqueLocal already joins mapping publication across the Q lanes.
            // Output slots are scratch until all lanes validate and submit.
            const bool directFifo = FifoOnly && post_fifo::Direct(bitmap != nullptr, unique, capacity);
            bool deferredSlots = false;
            bool parallelPost = false;
#if defined(LIFETCH_V2_MIX_CCU)
            uint32_t stripeFirst = 0;
            if ((leases.paired && (!staged || ccu->sequence ==
                    (lifetch_stripe::orderTag | lifetch_stripe::rotate128))) ||
                (staged && plan.aligned == directLocal) ||
                (early && (!fastPublish || badCarry || !exportOnly || modelRows || pages || ddrTokenStride ||
                          !roundExports || ccu->worker_count != 7)))
                status |= uint32_t(LiduStatus::InvalidTransportAddress);
#endif
            if (!status) {
                Duplicate(control[8], 0U, 8);
                PipeBarrier<PIPE_ALL>();
                constexpr auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
                uint32_t addressCount = count;
                if (exportOnly && count && plan.sourcePages < (length + 127) / 128) {
                    Simt::VF_CALL<ValidateExportPages>(workers, tokens + begin, count, plan.sourcePages, controlUb + 8, invalid);
                    PipeBarrier<PIPE_ALL>();
                    if (control.GetValue(8)) addressCount = 0;
                }
#if defined(LIFETCH_V2_MIX_CCU)
                if (early) {
                    static_assert(kTopK * 4 == kFetchRequestsPerRow && kMissTokenTag == (1U << 31));
                    if (addressCount != count) {
                        status = invalid;
                    } else if (SplitsExportList(roundExports, list, list + 1, leases.Index(endRound))) {
                        status = uint32_t(LiduStatus::SplitExportList);
                    } else {
                        // Slot emission moves into the descriptor interval in
                        // this arm. All 16 Post lanes still join Validated.
                        parallelPost = true;
                        if (timings) {
                            const uint64_t start = GetSystemCycle();
                            timings->liduDone = start;
                            timings->reserved[0] = start;
                        }
                        if (packAddresses && unique <= capacity) {
                            usedPacked = true;
                            Simt::VF_CALL<post_ccu::EmitPacked>(workers, ccu, gather,
                                allState + listFirst * kStateWords, row - listFirst, owner, unique, q,
                                controlUb, prevCarry, nextCarry, idsUb, valid, pending,
                                reinterpret_cast<__ubuf__ uint64_t*>(workspace.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint32_t*>(post.GetPhyAddr()));
                        } else {
                            // ExtendV2Lru can replace a slot and reuse the merge buffer.
                            Simt::VF_CALL<post_ccu::EmitAndStripe>(workers, ccu, gather,
                                allState + listFirst * kStateWords, tokens, destinations, row - listFirst,
                                listRows, owner, uint32_t(outputBase), slotStep, pages, unique, q, controlUb,
                                prevCarry, nextCarry, idsUb, valid, pending, addresses, maxOffset);
                        }
                    }
                } else
#endif
                if (modelRows && ownerState->sfaOutput) {
                    Simt::VF_CALL<EmitV2Slots<true>>(workers, idsUb, valid, pending,
                        addressCount, tokens + begin, addresses, controlUb + 8, remoteBase, maxOffset, invalid,
                        reinterpret_cast<__ubuf__ uint32_t*>(post.GetPhyAddr()), ownerState->sfaWidth, ownerState->sfaLane,
                        pages, destinations + begin, slotStep, plan.checkedSlots, ddrTokenStride);
                } else {
                    Simt::VF_CALL<EmitV2Slots<false>>(workers, idsUb, valid, pending,
                        addressCount, tokens + begin, addresses, controlUb + 8, remoteBase, maxOffset, invalid,
                        nullptr, 0U, 0U, pages, destinations + begin, slotStep, plan.checkedSlots, ddrTokenStride);
                }
                PipeBarrier<PIPE_ALL>();
                status |= control.GetValue(8);
                if (parallelPost) {
#if defined(LIFETCH_V2_MIX_CCU)
                    if (timings) timings->reserved[1] = GetSystemCycle();
                    if (!status) stripeFirst = control.GetValue(9);
#endif
                } else if (modelRows) {
                    // WaitPost drains these stores before this lane reuses UB.
                    WriteServiceSlots(ownerState, selectedBaseOffset, ids, post);
                } else if (directFifo) {
                    deferredSlots = true;
                } else {
                    GlobalTensor<uint32_t> slots;
                    slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
                    DataCopy(slots[qBase], ids, kTopK);
                    PipeBarrier<PIPE_ALL>();
                }
            }
            if (timings && !parallelPost) timings->liduDone = GetSystemCycle();
#if defined(LIFETCH_V2_MIX_CCU)
            // The control packs one row on Q2. Striped Post instead shares
            // both the gather and the CCU writes across the existing Q lanes.
            if (badCarry) status |= uint32_t(LiduStatus::InvalidTransportAddress);
            if (!parallelPost && ccu && (stripe || q == 2) && !status) {
                if (timings) timings->reserved[0] = GetSystemCycle();
                if (SplitsExportList(roundExports, list, list + 1, leases.Index(endRound))) {
                    status = uint32_t(LiduStatus::SplitExportList);
                } else if (stripe) {
                    Simt::VF_CALL<post_ccu::GatherAndStripe>(Simt::Dim3{256,1,1}, ccu, gather,
                        allState + listFirst * kStateWords, tokens, destinations, row - listFirst,
                        listRows, owner, uint32_t(outputBase), slotStep, pages, unique, q, controlUb,
                        prevCarry, nextCarry);
                    PipeBarrier<PIPE_ALL>();
                    status |= control.GetValue(8);
                    if (!status) stripeFirst = control.GetValue(9);
                } else {
                    status |= WritePostCcuRow(ccu, gather, tokens, destinations, row - listFirst, listRows,
                        owner, uint32_t(outputBase), slotStep, pages, unique, control);
                }
                if (timings) timings->reserved[1] = GetSystemCycle();
            }
#endif
            // Q1 pre-resolves this row while the other Qs complete their own
            // checks. Resolve errors participate in the original validation
            // barrier before any Q installs cache state or publishes a count.
            PreResolvedRow prepared{};
            uint64_t prepareBegin = 0;
            if (plan.preResolved && q == 1) {
                if (trace) prepareBegin = GetSystemCycle();
                prepared = PreparePreResolvedRow(reinterpret_cast<const __gm__ PreResolvedGatherBindings*>(gather),
                    allState + listFirst * kStateWords, tokens, destinations, row - listFirst, owner,
                    uint32_t(outputBase), slotStep, pages, args->resident, unique, status, roundExports != nullptr, control);
                status |= prepared.error;
            }
            // Every lane validates its assigned addresses before the row
            // becomes available to Fetch.
            PublishPost(own, Validated, status, count);
            if (deferredSlots) {
                // The FIFO reads tokens and destinations, never outputSlots.
                // Expose this vote before the independent 8 KiB copy. The
                // first PIPE_ALL in WaitPost drains MTE3 before reusing ids.
                GlobalTensor<uint32_t> slots;
                slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
                DataCopy(slots[qBase], ids, kTopK);
            }
#if defined(LIFETCH_V2_MIX_CCU)
            if (staged) {
                // Vote before polling the row. No designated Q1 and no
                // second release from the legacy follower below.
                Simt::VF_CALL<post_ccu::FastCommit>(Simt::Dim3{64,1,1}, ccu,
                    allState + listFirst * kStateWords, roundReady, row - listFirst, q, unique, status,
                    controlUb, trace ? uint64_t(GetSystemCycle()) : uint64_t{0}, nextCarry, uint32_t(usedPacked));
                PipeBarrier<PIPE_ALL>();
                if (trace && control.GetValue(0)) {
                    Simt::VF_CALL<post_ccu::FastStamp>(Simt::Dim3{32,1,1}, ccu, roundReady,
                        uint64_t(GetSystemCycle()), control.GetValue(0));
                    PipeBarrier<PIPE_ALL>();
                }
            }
#endif
            WaitPost(state, Validated, kQueries, control);
            for (uint32_t i = 0; i < kQueries; ++i) status |= control.GetValue(i);
            // Keep validation and stripe packing four-way. Only the map writes
            // after this join may be redistributed.
            if (directFifo) post_fifo::InstallSlice(q, unique, begin, count);
#if defined(LIFETCH_V2_MIX_CCU)
            // Only the old publication reserves Q1. With a distributed
            // election, keep the balanced four-way slices computed above.
            if (fastPublish && !staged) post_ccu::InstallSlice(q, unique, begin, count);
#endif
            auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(tableRow) * inverseStride;
            const bool installFollowerSlots = !status && q && count;
            // Descriptor conversion reads the validated plan. Start it alongside
            // the leader's HBM plan writes before installing this lane's map slice.
            if (gather && q == 1) {
                const auto start = plan.preResolved ? prepareBegin :
                    (trace ? (stripe ? timings->reserved[0] : GetSystemCycle()) : 0);
                const bool finalRow = row + groups >= listEnd;
                const uint32_t finalGroups = finalRow ? activeGroups : 0U;
                // Prefixes and completion are local to this independent CCU list.
                // Advancing the state base keeps each row's public Post record global.
                auto blockState = allState + listFirst * kStateWords;
                if (plan.preResolved) {
                    Simt::VF_CALL<PublishPreResolvedRow>(Simt::Dim3{32,1,1}, blockState, row - listFirst,
                        listRows, prepared.first, unique, prepared.skip || status != 0, finalGroups,
                        reinterpret_cast<__gm__ uint32_t*>(plan.binding.count));
                    PipeBarrier<PIPE_ALL>();
                } else if (!stripe && BuildFollowerRow(plan.binding, blockState, tokens, destinations, row - listFirst, listRows,
                    owner, uint32_t(outputBase), slotStep, pages, unique, status, finalGroups,
                    activeGroups == 1 ? &localGatherPrefix : nullptr, exportOnly, control, plan.unorderedRows)) {
                    status |= static_cast<uint32_t>(LiduStatus::GatherCapacity);
                }
#if defined(LIFETCH_V2_MIX_CCU)
                if (staged) {
                    // The row vote and, for the elected lane, publication
                    // have already completed. Keep Q1's independent trace.
                } else if (ccu) {
                    FinishPostCcu(ccu, blockState, listRows, roundReady, trace != nullptr, control,
                        stripe, row - listFirst, stripeFirst, unique, status, fastPublish, prevCarry, nextCarry);
                } else
#endif
                {
                    FinishExportRound(blockState, finalGroups, roundReady, trace != nullptr, control);
                }
                if (trace) {
                    GlobalTensor<uint64_t> phase;
                    phase.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(own));
                    phase.SetValue(4, start);
                    phase.SetValue(5, GetSystemCycle());
                }
            }
            // The CCU reads descriptor pairs, never the scratch outputSlots.
            // Q1 can release the header before copying these 8 KiB. Drain the
            // copy before Posted, before reusing the TopK buffer on any lane.
            if (parallelPost && !status) {
                GlobalTensor<uint32_t> slots;
                slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
                DataCopy(slots[qBase], ids, kTopK);
                PipeBarrier<PIPE_ALL>();
            }
            if (installFollowerSlots) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims<Slot>>(threads, map, inverse, destinations + begin, count, mapLength, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots<Slot>>(threads, map, inverse, tokens + begin, destinations + begin, count,
                    args->resident, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
            }
            if (!q && !exportOnly) {
                Simt::VF_CALL<PushFetchPlan>(Simt::Dim3{256,1,1}, tokens, destinations,
                    addresses, status ? 0U : unique, uint32_t(outputBase), slotStep, pages, ddrTokenStride,
                    fetch, schedule.fetchAivs, schedule.batch, controlUb + 16);
                PipeBarrier<PIPE_ALL>();
            }
            if (!status && !q && count) {
                const auto threads = Simt::Dim3{kLiduThreads,1,1};
                Simt::VF_CALL<ClearLiduVictims<Slot>>(threads, map, inverse, destinations + begin, count, mapLength, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
                Simt::VF_CALL<InstallLiduSlots<Slot>>(threads, map, inverse, tokens + begin, destinations + begin, count,
                    args->resident, bitmap != nullptr);
                PipeBarrier<PIPE_ALL>();
            }
            if (timings) {
                timings->postDone = GetSystemCycle();
            }
            // In the plain FIFO path Validated contains every possible
            // error. The next row owns separate maps and scratch. The MIX
            // join covers all map writers before the result can be consumed.
            if (!directFifo) {
                PublishPost(own, Posted, status, !q && !status ? unique : 0);
                WaitPost(state, Posted, kQueries, control);
                status = control.GetValue(0) | control.GetValue(1) |
                    control.GetValue(2) | control.GetValue(3);
            }
            if (modelRows && status) {
                Duplicate(post, UINT32_MAX, kTopK);
                PipeBarrier<PIPE_ALL>();
                WriteServiceSlots(ownerState, selectedBaseOffset, post, post);
                PipeBarrier<PIPE_ALL>();
            }
            if (!q) {
                if (modelRows) {
                    Simt::VF_CALL<PublishServiceStatus>(Simt::Dim3{32,1,1},
                        reinterpret_cast<__gm__ uint32_t*>(ownerState->statusOutput) + decodeRow, status);
                    PipeBarrier<PIPE_ALL>();
                }
                statusOut.SetValue(row * 32, status);
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(statusOut[row * 32]);
                countOut.SetValue(row * 32, status ? 0 : (directFifo ? unique : control.GetValue(4)));
                DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(countOut[row * 32]);
            }
        }
    }

    if (trace) {
        auto receipts = fetch ? reinterpret_cast<__gm__ uint32_t*>(fetch->completion) : nullptr;
        for (uint32_t core = 0; receipts && core < schedule.fetchAivs; ++core) {
            WaitPost(receipts + core * kPostWords, Completed, 1, control);
        }
        const uint64_t cqDone = GetSystemCycle();
        const uint32_t firstLocal = (group + groups - firstRow % groups) % groups;
        for (uint32_t row = firstRow + firstLocal; row < endRow; row += groups) {
            auto timing = trace + row * kQueries + q;
            timing->cqDone = exportOnly ? 0 : cqDone;
            timing->commitDone = GetSystemCycle();
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(timing), sizeof(PostTrace));
        }
    }
    pipe.Destroy();
}
