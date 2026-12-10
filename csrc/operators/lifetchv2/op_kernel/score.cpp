#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "round_schedule.h"
#include "score_bindings.h"
#include "simt_api/device_functions.h"
#define KVIP_KVAF_LIVE_DESCRIPTORS
#include "kvaf_batch_get_device.h"
#ifndef KVIP_KVAF_HAS_LIVE_DESCRIPTORS
#error "Apply the KVIP KVAF device patches with scripts/build.py --prepare-only"
#endif

struct QLITilingData {
    uint32_t bSize, tSize, gSize, s1Size, s2Size, blockSize;
    uint32_t maxBlockNumPerBatch, sparseMode, keyStride0, keyDequantScaleStride0;
};

#include "arch35/quant_lightning_indexer_kernel_arch35.h"
#include "score_topk.h"
#include "lidu.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_atomic_functions.h"

namespace {
constexpr uint32_t kQueries = 4;

__aicore__ inline uint32_t Shorter(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

#include "post_group.h"
#include "fetch_group.h"
}  // namespace
#endif

extern "C" __global__ __aicore__ void lifetch_v2(
    GM_ADDR bindings, GM_ADDR gather, GM_ADDR ownerState, uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t postAivs, GM_ADDR modelQuery,
    GM_ADDR modelWeights, GM_ADDR modelScale, GM_ADDR modelPages, GM_ADDR rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, GM_ADDR fetchBindings, uint32_t fetchAivs) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    lifetchv2::RoundSchedule schedule;
    if (!lifetchv2::MakeRoundSchedule(batch, batchPerRound, GetBlockNum(), postAivs, schedule, fetchAivs)) {
        return;
    }
    const uint32_t block = GetBlockIdx();
    uint32_t core = block;
    if ASCEND_IS_AIV {
        core /= lifetchv2::kVectorsPerCube;
    }
    auto args = reinterpret_cast<__gm__ const lifetchv2::ScoreBindings*>(bindings);
    const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    const auto sources = reinterpret_cast<__gm__ const uint32_t*>(rowSources);
    if (core >= schedule.scoreCores) {
        if ASCEND_IS_AIV {
            const auto fetch = reinterpret_cast<__gm__ const lifetchv2::FetchBindings*>(fetchBindings);
            if (block >= schedule.FirstFetchVector()) {
                const uint32_t lane = block - schedule.FirstFetchVector();
                if (lane < fetchAivs) RunFetch(args, fetch, fetchAivs, lane);
            } else if (block >= schedule.FirstPostVector()) {
                const auto owners = reinterpret_cast<__gm__ const lifetchv2::OwnerStateLayout*>(ownerState);
                const auto descriptors = reinterpret_cast<__gm__ const lifetchv2::GatherBindings*>(gather);
                const uint32_t lane = block - schedule.FirstPostVector();
                if (owners && (owners->tokenStride & lifetchv2::kCompactTokenMap)) {
                    RunPost<int16_t>(args, descriptors, owners, schedule, lane, history, tailStride, sources, fetch);
                } else {
                    RunPost<uint32_t>(args, descriptors, owners, schedule, lane, history, tailStride, sources, fetch);
                }
            }
        }
        return;
    }
    constexpr uint32_t heads = 32;
    constexpr uint32_t tile = lifetchv2::kScoreTileTokens;
    const QLITilingData tiling{batch, batch * kQueries, heads, kQueries, history, tile,
        (history + tile - 1) / tile, 0, tile * 128, tile};
    using Type = QLICommon::QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
        QLICommon::LI_LAYOUT::BSND, QLICommon::LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t>;
    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> score;
    score.Init(sources ? modelQuery : reinterpret_cast<GM_ADDR>(args->query), reinterpret_cast<GM_ADDR>(args->key),
        sources ? modelWeights : reinterpret_cast<GM_ADDR>(args->weights),
        sources ? modelScale : reinterpret_cast<GM_ADDR>(args->queryScale),
        reinterpret_cast<GM_ADDR>(args->keyScale), reinterpret_cast<GM_ADDR>(args->queryLengths),
        reinterpret_cast<GM_ADDR>(args->keyLengths),
        sources ? modelPages : reinterpret_cast<GM_ADDR>(args->blockTable),
        reinterpret_cast<GM_ADDR>(args->scores), &tiling, &pipe);

    // Publish each nonempty row shard after ScoreRange drains its HBM writes.
    GlobalTensor<uint64_t> ready;
    if ASCEND_IS_AIV {
        ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->ready));
    }

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t scoreCores = schedule.scoreCores;
        uint32_t lengths[lifetchv2::kMaxBatch];
        lifetchv2::ScoreRow rows[lifetchv2::kMaxBatch];
        const uint32_t count = schedule.RowCount(round);
        const uint32_t first = schedule.FirstRow(round);
        for (uint32_t i = 0; i < count; ++i) {
            lengths[i] = Shorter(keyLengths[first + i], history);
        }
        const uint32_t maxTiles = lifetchv2::MaxScoreTiles(count, lengths);
        for (uint32_t wave = 0, start = 0; start < maxTiles; ++wave) {
            const uint32_t width = lifetchv2::ScoreWaveTiles(maxTiles - start);
            const uint32_t alignment = width == lifetchv2::kScoreChunkTiles ?
                lifetchv2::kScoreAlignmentTiles / 2 : lifetchv2::kScoreAlignmentTiles;
            const uint32_t bias = lifetchv2::ScoreAlignmentBias(round + wave, alignment);
            const uint64_t total = lifetchv2::OrderScoreRows(schedule, round, lengths, rows, start, width);
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t begin = start + lifetchv2::ScoreBoundary(total, scoreCores, core, rows[i], bias, alignment);
                const uint32_t end = start + lifetchv2::ScoreBoundary(total, scoreCores, core + 1, rows[i], bias, alignment);
                if (begin == end) continue;
                const uint32_t row = rows[i].row;
                const uint32_t word = schedule.ReadyWord(row, block);
                uint64_t scoreBegin = 0;
                if ASCEND_IS_AIV {
                    if (args->postTrace) {
                        scoreBegin = ready.GetValue(word + 1);
                        if (!scoreBegin) scoreBegin = GetSystemCycle();
                    }
                }
                const uint32_t queryStart = sources ? sources[row] : row * kQueries;
                const uint64_t pageBase = sources ? uint64_t(sources[batch + row] & 0xffffU) * pageStride :
                    uint64_t(row) * tiling.maxBlockNumPerBatch;
                score.ScoreRange(row, begin, end, queryStart, pageBase, weightStride, ready, word, scoreBegin);
                if ASCEND_IS_AIV {
                    if (args->postTrace) {
                        const uint64_t tick = GetSystemCycle();
                        ready.SetValue(word + 1, scoreBegin);
                        ready.SetValue(word + 2, tick);
                        if (end <= lifetchv2::kScoreChunkTiles) ready.SetValue(word + 3, tick);
                    }
                    const uint32_t chunk = (end - 1) / lifetchv2::kScoreChunkTiles;
                    ready.SetValue(word, ready.GetValue(word) | (uint64_t{1} << chunk));
                    DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready[word]);
                }
            }
            start += width;
        }
    }
    pipe.Destroy();

#endif
}

extern "C" __global__ __aicore__ void lifetch_v2_reset_ready(
    GM_ADDR bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history, GM_ADDR fetchBindings, uint32_t fetchAivs) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t row = GetBlockIdx();
        if (row >= rows) return;
        const auto args = reinterpret_cast<__gm__ const lifetchv2::ScoreBindings*>(bindings);
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        constexpr uint32_t stateWords = kStateWords;
        constexpr uint32_t zeroWords = 4096;
        pipe.InitBuffer(buffer, zeroWords * sizeof(uint32_t));
        auto zeros = buffer.Get<uint32_t>();
        Duplicate(zeros, 0U, zeroWords);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        GlobalTensor<uint32_t> output;
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->ready));
        DataCopy(output[row * wordsPerRow], zeros, wordsPerRow);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->postState));
        DataCopy(output[row * stateWords], zeros, stateWords);
        if (fetchBindings) {
            const auto fetch = reinterpret_cast<__gm__ const lifetchv2::FetchBindings*>(fetchBindings);
            output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(fetch->fifo));
            DataCopy(output[row * kPostWords], zeros, kPostWords);
            if (!row) {
                output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(fetch->tail));
                DataCopy(output, zeros, kPostWords);
                output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(fetch->completion));
                DataCopy(output, zeros, fetchAivs * kPostWords);
            }
        }
        PipeBarrier<PIPE_ALL>();
        Duplicate(zeros, UINT32_MAX, zeroWords);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots));
        for (uint32_t offset = 0; offset < history; offset += zeroWords) {
            const uint32_t count = Shorter(history - offset, zeroWords);
            DataCopy(output[uint64_t(row) * history + offset], zeros, count);
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}
