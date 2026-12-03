#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "round_schedule.h"
#include "score_bindings.h"

struct QLITilingData {
    uint32_t bSize, tSize, gSize, s1Size, s2Size, sparseCount, usedCoreNum, blockSize;
    uint32_t maxBlockNumPerBatch, sparseMode, keyStride0, keyDequantScaleStride0;
};

#include "arch35/quant_lightning_indexer_kernel_arch35.h"
#include "score_topk.h"
#include "lidu.h"
#include "urma/post.h"

namespace {
constexpr uint32_t kQueries = 4;

__aicore__ inline uint32_t Shorter(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

constexpr uint32_t kReadyThreads = 64;

__simt_vf__ __aicore__ LAUNCH_BOUND(kReadyThreads) inline void ReadScoreReady(
    __gm__ uint64_t* flags, uint32_t producers, __ubuf__ uint64_t* clocks, bool trace) {
    const uint32_t producer = AscendC::Simt::GetThreadIdx();
    constexpr uint32_t warpWidth = 32;
    const bool active = producer < producers;
    auto line = flags + producer * lifetchv2::kReadyWords;
    const bool ready = !active || asc_ldcg(line) != 0;
    const uint32_t mask = asc_ballot(ready);
    if (producer % warpWidth == 0) {
        clocks[2 * producers + producer / warpWidth] = mask;
    }
    if (trace && active && ready) {
        clocks[2 * producer] = asc_ldcg(line + 1);
        clocks[2 * producer + 1] = asc_ldcg(line + 2);
    }
}

__aicore__ inline void RunPost(
    __gm__ const lifetchv2::ScoreBindings* args, const lifetchv2::RoundSchedule& schedule, uint32_t lane, uint32_t history) {
    using namespace AscendC;
    constexpr uint32_t tile = lifetchv2::kScoreTileTokens;
    constexpr uint32_t topk = lifetchv2::ScoreTopK::kCount;
    const uint64_t scoreStride = uint64_t((history + tile - 1) / tile) * tile;
    const auto queryLengths = reinterpret_cast<__gm__ const uint32_t*>(args->queryLengths);
    const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    const auto queryEnds = reinterpret_cast<__gm__ const uint32_t*>(args->queryEnds);
    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(args->scores));
    auto readyFlags = reinterpret_cast<__gm__ uint64_t*>(args->ready);
    GlobalTensor<uint32_t> output;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->selected));
    TPipe pipe;
    lifetchv2::ScoreTopK select;
    select.Init(pipe);
    TBuf<TPosition::VECCALC> controlBuffer, postBuffer, selectedBuffer;
    constexpr uint32_t bank = lifetchv2::kWqeBank;
    pipe.InitBuffer(postBuffer, (3 * bank + bank * lifetchv2::kWordsPerWqe + 32) * sizeof(uint32_t));
    auto post = postBuffer.Get<uint32_t>();
    auto jetty = reinterpret_cast<__gm__ const lifetchv2::JettyBinding*>(args->jettys) + lane;
    auto entity = reinterpret_cast<__gm__ const lifetchv2::UrmaEntity*>(jetty->entity);
    auto queue = reinterpret_cast<__gm__ lifetchv2::UrmaQueueState*>(jetty->queue);
    lifetchv2::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint64_t initialHead = queue->sq_producer_index;
    uint32_t pendingCompletions = 0;
    auto trace = reinterpret_cast<__gm__ lifetchv2::PostTrace*>(args->postTrace);
    uint32_t rowMisses[lifetchv2::kMaxBatch]{};
    uint32_t rowErrors[lifetchv2::kMaxBatch]{};
    const uint32_t hitPairs = (args->resident + 31) / 32 * 16;
    const uint32_t missWords = (history + 255) / 256 * 8;
    pipe.InitBuffer(controlBuffer, 32);
    pipe.InitBuffer(selectedBuffer, lifetchv2::kRowTopK * sizeof(uint32_t));
    auto selected = selectedBuffer.Get<uint32_t>();
    auto selectedAddress = reinterpret_cast<__ubuf__ uint32_t*>(selected.GetPhyAddr());
    auto hits = select.HitTags();
    auto misses = select.MissBitmap();
    auto control = controlBuffer.Get<uint32_t>();
    const uint32_t scoreVectors = schedule.FirstPostVector();
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        if (lane >= schedule.RowCount(round)) {
            break;
        }
        auto clocks = selected.ReinterpretCast<uint64_t>();
        // Return the masks to scalar code on each poll. An empty loop
        // around a non-volatile SIMT load can be eliminated by the compiler.
        do {
            Simt::VF_CALL<ReadScoreReady>(Simt::Dim3{kReadyThreads, 1, 1},
                readyFlags + schedule.ReadyWord(round, 0), scoreVectors,
                reinterpret_cast<__ubuf__ uint64_t*>(clocks.GetPhyAddr()), trace != nullptr);
            PipeBarrier<PIPE_ALL>();
        } while (clocks.GetValue(2 * scoreVectors) != UINT32_MAX ||
                 clocks.GetValue(2 * scoreVectors + 1) != UINT32_MAX);
        const uint32_t row = schedule.FirstRow(round) + lane;
        if (trace) {
            trace[row].ready = GetSystemCycle();
            uint64_t scoreBegin = UINT64_MAX, scoreEnd = 0;
            for (uint32_t producer = 0; producer < scoreVectors; ++producer) {
                const uint64_t begin = clocks.GetValue(2 * producer);
                const uint64_t end = clocks.GetValue(2 * producer + 1);
                if (begin && begin < scoreBegin) scoreBegin = begin;
                if (end > scoreEnd) scoreEnd = end;
            }
            trace[row].scoreBegin = scoreEnd ? scoreBegin : 0;
            trace[row].scoreEnd = scoreEnd;
        }
        const uint32_t length = Shorter(keyLengths[row], history);
        const bool topkDetail = trace && trace[row].topkDetail;
        uint64_t topkTicks[3]{};
        uint32_t validCounts[kQueries]{};
        bool hasVisible = false;
        for (uint32_t query = 0; query < kQueries; ++query) {
            const uint32_t index = row * kQueries + query;
            const uint32_t valid = query < queryLengths[row] ?
                (queryEnds ? Shorter(length, queryEnds[index]) : length) : 0;
            validCounts[query] = Shorter(valid, topk);
            hasVisible |= valid != 0;
            auto indices = select.Select(scores[uint64_t(index) * scoreStride], valid, topkDetail ? topkTicks : nullptr);
            // Retain all four selections in UB. The GM copy is the public
            // token output, and LIDU consumes the same UB row in place.
            DataCopy(selected[query * topk], indices, topk);
            PipeBarrier<PIPE_V>();
        }
        const uint64_t selectedBase = uint64_t(row) * lifetchv2::kRowTopK;
        const uint64_t mapBase = uint64_t(row) * history;
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint64_t writeBegin = topkDetail ? GetSystemCycle() : 0;
        DataCopy(output[selectedBase], selected, lifetchv2::kRowTopK);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        if (topkDetail) {
            PipeBarrier<PIPE_ALL>();
            trace[row].topkLoad = topkTicks[0];
            trace[row].topkSelect = topkTicks[1];
            trace[row].topkMerge = topkTicks[2];
            trace[row].topkWrite = GetSystemCycle() - writeBegin;
        }
        if (trace) trace[row].topkDone = GetSystemCycle();
        auto map = reinterpret_cast<__gm__ uint32_t*>(args->tokenToSlot) + mapBase;
        auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + selectedBase;
        auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + selectedBase;
        auto pending = reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots) + mapBase;
        GlobalTensor<uint32_t> lru;
        lru.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->lru) + uint64_t(row) * args->lruCount);
        uint32_t status = args->resident > lifetchv2::ScoreTopK::kMaxResident
            ? static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidCandidate) : 0;
        uint32_t count = 0;
        uint64_t classifyDone = 0;
        if (!status && hasVisible) {
            Duplicate(hits, uint16_t{0}, hitPairs);
            Duplicate(misses, 0U, missWords);
            Duplicate(control, 0U, 8);
            PipeBarrier<PIPE_ALL>();
            for (uint32_t q = 0; q < kQueries; ++q) {
                control.SetValue(lifetchv2::kValidCountOffset + q, validCounts[q]);
            }
            SetFlag<HardEvent::S_V>(EVENT_ID0);
            WaitFlag<HardEvent::S_V>(EVENT_ID0);
            Simt::VF_CALL<lifetchv2::CollectLidu>(Simt::Dim3{lifetchv2::kLiduThreads, 1, 1},
                selectedAddress, map, reinterpret_cast<__ubuf__ uint8_t*>(hits.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(misses.GetPhyAddr()), tokens,
                reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr()), length, args->resident);
            PipeBarrier<PIPE_ALL>();
            if (trace) classifyDone = GetSystemCycle();
            status = control.GetValue(1);
            count = control.GetValue(0);
            if (!status && count) {
                // The miss bitmap is dead. Stage LRU entries in the same UB
                // storage so each warp can skip protected slots without GM loads.
                uint32_t assigned = 0;
                for (uint32_t first = 0; first < args->lruCount && assigned < count;
                     first += lifetchv2::kLruTile) {
                    const uint32_t entries = Shorter(args->lruCount - first, lifetchv2::kLruTile);
                    const DataCopyExtParams copy{1, entries * uint32_t(sizeof(uint32_t)), 0, 0, 0};
                    const DataCopyPadExtParams<uint32_t> pad{true, 0, 0, 0};
                    DataCopyPad(misses, lru[first], copy, pad);
                    SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
                    Simt::VF_CALL<lifetchv2::AssignLiduSlots>(Simt::Dim3{32, 1, 1},
                        reinterpret_cast<__ubuf__ const uint32_t*>(misses.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint8_t*>(hits.GetPhyAddr()), tokens, destinations,
                        pending, reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr()), entries,
                        args->resident);
                    PipeBarrier<PIPE_ALL>();
                    assigned = control.GetValue(lifetchv2::kAssignedCountOffset);
                }
                if (assigned < count) status = static_cast<uint32_t>(lifetchv2::LiduStatus::InsufficientSlots);
            }
        }
        if (trace) {
            const uint64_t liduDone = GetSystemCycle();
            trace[row].classifyDone = classifyDone ? classifyDone : liduDone;
            trace[row].liduDone = liduDone;
        }
        if (!status && queue->poisoned) {
            status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
        }
        if (!status && count) {
            const uint32_t depth = entity->sq_depth;
            const uint64_t used = queue->sq_producer_index - initialHead;
            const uint64_t outputBase = uint64_t(row) * args->outputStride;
            const uint64_t outputEnd = outputBase + args->resident;
            const uint32_t tokenBytes = args->tokenBytes;
            const auto invalid = static_cast<uint32_t>(lifetchv2::LiduStatus::InvalidTransportAddress);
            auto addresses = reinterpret_cast<__gm__ uint64_t*>(args->addresses) + mapBase;
            if (depth < 2 || (depth & (depth - 1)) || used >= depth ||
                count >= depth - used || pendingCompletions + 1 >= entity->cq_depth) {
                status = static_cast<uint32_t>(lifetchv2::LiduStatus::QueueCapacity);
            } else if (!tokenBytes || args->resident > args->outputStride ||
                       outputEnd > entity->local_hbm_size / tokenBytes ||
                       outputEnd > UINT32_MAX / tokenBytes || entity->remote_host_ddr_size < tokenBytes) {
                status = invalid;
            } else {
                Simt::VF_CALL<lifetchv2::ValidateReadSources>(Simt::Dim3{256, 1, 1},
                    tokens, addresses, reinterpret_cast<__ubuf__ uint32_t*>(control[1].GetPhyAddr()),
                    count, entity->remote_host_ddr_address, entity->remote_host_ddr_size - tokenBytes, invalid);
                PipeBarrier<PIPE_ALL>();
                status = control.GetValue(1);
                if (!status) {
                    lifetchv2::PostReadBatch(entity, queue, jetty->registeredAddressDelta,
                        entity->local_hbm_address, tokenBytes, tokens, destinations, addresses,
                        uint32_t(outputBase), post, post[bank], post[2 * bank], post[3 * bank],
                        post[3 * bank + bank * lifetchv2::kWordsPerWqe], count);
                    ++pendingCompletions;
                }
            }
        }
        if (trace) trace[row].postDone = GetSystemCycle();
        if (!status) {
            if (hasVisible) {
                Simt::VF_CALL<lifetchv2::FillLiduOutputs>(Simt::Dim3{lifetchv2::kLiduThreads, 1, 1},
                    selectedAddress, pending, reinterpret_cast<__ubuf__ uint32_t*>(control.GetPhyAddr()));
            }
            GlobalTensor<uint32_t> slots;
            slots.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->outputSlots));
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            DataCopy(slots[selectedBase], selected, lifetchv2::kRowTopK);
            SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
        }
        if (trace) trace[row].outputDone = GetSystemCycle();
        rowMisses[round] = status ? 0 : count;
        rowErrors[round] = status;
    }

    const auto completion = lifetchv2::DrainQueue(entity, queue, pendingCompletions);
    const uint64_t cqDone = trace ? GetSystemCycle() : 0;
    if (completion.error) {
        queue->poisoned = 1;
        queue->last_error = completion.error;
    }
    lifetchv2::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    GlobalTensor<uint32_t> statusOut, countOut;
    statusOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->rowStatus));
    countOut.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->missCounts));
    for (uint32_t round = 0; round < schedule.RoundCount() && lane < schedule.RowCount(round); ++round) {
        const uint32_t row = schedule.FirstRow(round) + lane;
        uint32_t status = rowErrors[round];
        const uint32_t count = rowMisses[round];
        if (count && completion.error) {
            status = static_cast<uint32_t>(lifetchv2::LiduStatus::TransportFailure);
        }
        if (count && !status) {
            const uint64_t base = uint64_t(row) * lifetchv2::kRowTopK;
            auto map = reinterpret_cast<__gm__ uint32_t*>(args->tokenToSlot) + uint64_t(row) * history;
            auto inverse = reinterpret_cast<__gm__ uint32_t*>(args->slotToToken) + uint64_t(row) * args->resident;
            auto tokens = reinterpret_cast<__gm__ uint32_t*>(args->uniqueTokens) + base;
            auto destinations = reinterpret_cast<__gm__ uint32_t*>(args->destinations) + base;
            const auto threads = Simt::Dim3{lifetchv2::kLiduThreads, 1, 1};
            Simt::VF_CALL<lifetchv2::ClearLiduVictims>(threads, map, inverse, destinations, count, history);
            PipeBarrier<PIPE_ALL>();
            Simt::VF_CALL<lifetchv2::InstallLiduSlots>(threads, map, inverse, tokens, destinations, count);
            PipeBarrier<PIPE_ALL>();
        }
        if (trace) {
            trace[row].cqDone = cqDone;
            trace[row].commitDone = GetSystemCycle();
            lifetchv2::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace + row), sizeof(*trace));
        }
        // Separate cache lines avoid scalar writeback collisions between post AIVs.
        statusOut.SetValue(row * 32, status);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(statusOut[row * 32]);
        countOut.SetValue(row * 32, status ? 0 : count);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(countOut[row * 32]);
    }
    pipe.Destroy();
}
}  // namespace
#endif

extern "C" __global__ __aicore__ void lifetch_v2(
    GM_ADDR bindings, uint32_t batch, uint32_t batchPerRound, uint32_t history) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    lifetchv2::RoundSchedule schedule;
    if (!lifetchv2::MakeRoundSchedule(batch, batchPerRound, GetBlockNum(), schedule)) {
        return;
    }
    const uint32_t block = GetBlockIdx();
    uint32_t core = block;
    if ASCEND_IS_AIV {
        core /= lifetchv2::kVectorsPerCube;
    }
    auto args = reinterpret_cast<__gm__ const lifetchv2::ScoreBindings*>(bindings);
    if (core >= schedule.scoreCores) {
        if ASCEND_IS_AIV {
            const uint32_t lane = block - schedule.FirstPostVector();
            if (lane < schedule.batchPerRound) {
                RunPost(args, schedule, lane, history);
            }
        }
        return;
    }
    const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    constexpr uint32_t heads = 32, topk = lifetchv2::ScoreTopK::kCount;
    constexpr uint32_t tile = lifetchv2::kScoreTileTokens;
    const QLITilingData tiling{batch, batch * kQueries, heads, kQueries, history, topk,
        schedule.scoreCores, tile, (history + tile - 1) / tile, 0, tile * 128, tile};
    using Type = QLICommon::QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
        QLICommon::LI_LAYOUT::BSND, QLICommon::LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t>;
    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> score;
    score.Init(reinterpret_cast<GM_ADDR>(args->query), reinterpret_cast<GM_ADDR>(args->key),
        reinterpret_cast<GM_ADDR>(args->weights), reinterpret_cast<GM_ADDR>(args->queryScale),
        reinterpret_cast<GM_ADDR>(args->keyScale), reinterpret_cast<GM_ADDR>(args->queryLengths),
        reinterpret_cast<GM_ADDR>(args->keyLengths), reinterpret_cast<GM_ADDR>(args->blockTable),
        reinterpret_cast<GM_ADDR>(args->scores), &tiling, &pipe);

    // One zero-initialized line per round and scoring AIV. Only its owner
    // writes it, after the range loop has drained all HBM score writes.
    GlobalTensor<uint64_t> ready;
    if ASCEND_IS_AIV {
        ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->ready));
    }

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        uint64_t scoreBegin = 0;
        if ASCEND_IS_AIV {
            if (args->postTrace) scoreBegin = GetSystemCycle();
        }
        uint32_t lengths[lifetchv2::kMaxBatch];
        lifetchv2::ScoreRow rows[lifetchv2::kMaxBatch];
        const uint32_t count = schedule.RowCount(round);
        const uint32_t first = schedule.FirstRow(round);
        for (uint32_t i = 0; i < count; ++i) {
            lengths[i] = Shorter(keyLengths[first + i], history);
        }
        const uint64_t total = lifetchv2::OrderScoreRows(schedule, round, lengths, rows);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t begin = lifetchv2::ScoreBoundary(total, schedule.scoreCores, core, rows[i]);
            const uint32_t end = lifetchv2::ScoreBoundary(total, schedule.scoreCores, core + 1, rows[i]);
            if (begin != end) {
                score.ScoreRange(rows[i].row, begin, end);
            }
        }
        if ASCEND_IS_AIV {
            const uint32_t word = schedule.ReadyWord(round, block);
            if (args->postTrace) {
                ready.SetValue(word + 1, scoreBegin);
                ready.SetValue(word + 2, GetSystemCycle());
            }
            ready.SetValue(word, 1);
            DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready[word]);
        }
    }
    pipe.Destroy();
#endif
}

extern "C" __global__ __aicore__ void lifetch_v2_reset_ready(
    GM_ADDR ready, uint32_t wordsPerRound, uint32_t rounds) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t round = GetBlockIdx();
        if (round >= rounds) return;
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, wordsPerRound * sizeof(uint32_t));
        auto zeros = buffer.Get<uint32_t>();
        Duplicate(zeros, 0U, wordsPerRound);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<uint32_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ready));
        DataCopy(output[round * wordsPerRound], zeros, wordsPerRound);
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}
