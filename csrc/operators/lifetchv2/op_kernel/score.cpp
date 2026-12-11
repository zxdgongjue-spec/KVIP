#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "round_schedule.h"
#include "score_bindings.h"
#include "post_group_lpt.h"
#include "post_group_ready.h"
#include "prefetch_contract.h"

struct QLITilingData {
    uint32_t bSize, tSize, gSize, s1Size, s2Size, blockSize;
    uint32_t maxBlockNumPerBatch, sparseMode, keyStride0, keyDequantScaleStride0;
};

#include "arch35/quant_lightning_indexer_kernel_arch35.h"
#include "score_topk.h"
#include "lidu.h"
#include "urma/post.h"
#include "prefetch_runtime.h"

namespace {
constexpr uint32_t kQueries = 4;

__aicore__ inline uint32_t Shorter(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

#include "post_group.h"
}  // namespace
#endif

#if defined(__CCE_AICORE__)
namespace {

__aicore__ inline void RunLifetchV2Core(
    GM_ADDR bindings, GM_ADDR prefetchBindings,
    uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t postAivs,
    uint32_t postGroupPolicy) {
    using namespace AscendC;
    lifetchv2::RoundSchedule schedule;
    if (!lifetchv2::MakeRoundSchedule(batch, batchPerRound, GetBlockNum(), postAivs, schedule)) {
        return;
    }
    const uint32_t block = GetBlockIdx();
    uint32_t core = block;
    if ASCEND_IS_AIV {
        core /= lifetchv2::kVectorsPerCube;
    }
    auto args = reinterpret_cast<__gm__ const lifetchv2::ScoreBindings*>(bindings);
    auto prefetchExt = prefetchBindings
        ? reinterpret_cast<__gm__ const lifetchv2::PrefetchBindingsExt*>(prefetchBindings)
        : nullptr;
    const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
    const auto queryLengths = reinterpret_cast<__gm__ const uint32_t*>(args->queryLengths);
    constexpr uint32_t heads = 32;
    constexpr uint32_t tile = lifetchv2::kScoreTileTokens;
    const QLITilingData tiling{batch, batch * kQueries, heads, kQueries, history, tile,
        (history + tile - 1) / tile, 0, tile * 128, tile};
    using Type = QLICommon::QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
        QLICommon::LI_LAYOUT::BSND, QLICommon::LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t>;
    TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<Type> score;
    score.Init(reinterpret_cast<GM_ADDR>(args->query), reinterpret_cast<GM_ADDR>(args->key),
        reinterpret_cast<GM_ADDR>(args->weights), reinterpret_cast<GM_ADDR>(args->queryScale),
        reinterpret_cast<GM_ADDR>(args->keyScale), reinterpret_cast<GM_ADDR>(args->queryLengths),
        reinterpret_cast<GM_ADDR>(args->keyLengths), reinterpret_cast<GM_ADDR>(args->blockTable),
        reinterpret_cast<GM_ADDR>(args->scores), &tiling, &pipe);

    GlobalTensor<uint64_t> ready;
    if ASCEND_IS_AIV {
        ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->ready));
    }

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const uint32_t preferredBias = lifetchv2::ScoreAlignmentBias(round);
        if (core >= scoreCores) break;
        uint32_t lengths[lifetchv2::kMaxBatch];
        uint32_t activeQ[lifetchv2::kMaxBatch];
        lifetchv2::WeightedScoreRow rows[lifetchv2::kMaxBatch];
        const uint32_t count = schedule.RowCount(round);
        const uint32_t first = schedule.FirstRow(round);
        for (uint32_t i = 0; i < count; ++i) {
            lengths[i] = Shorter(keyLengths[first + i], history);
            activeQ[i] = Shorter(queryLengths[first + i], kQueries);
        }
        const uint64_t total = lifetchv2::OrderWeightedScoreRows(
            schedule, round, lengths, activeQ, history, rows);
        uint64_t cutTargets[lifetchv2::kMaxBatch]{};
        const uint32_t bias = lifetchv2::SelectWeightedScoreBias(
            total, scoreCores, rows, count, preferredBias, cutTargets);
        const uint64_t beginTarget = core == 0 ? 0 : cutTargets[core - 1];
        const uint64_t endTarget = cutTargets[core];
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t begin = lifetchv2::WeightedScoreBoundaryAtTarget(
                beginTarget, rows[i], bias);
            const uint32_t end = lifetchv2::WeightedScoreBoundaryAtTarget(
                endTarget, rows[i], bias);
            if (begin == end) continue;
            uint64_t scoreBegin = 0;
            if ASCEND_IS_AIV {
                if (args->postTrace) scoreBegin = GetSystemCycle();
            }
            score.ScoreRange(rows[i].row, begin, end);
            if ASCEND_IS_AIV {
                const uint32_t word = schedule.ReadyWord(rows[i].row, block);
                if (args->postTrace) {
                    ready.SetValue(word + 1, scoreBegin);
                    ready.SetValue(word + 2, GetSystemCycle());
                }
                ready.SetValue(word, 1);
                DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready[word]);
            }
        }
    }
    pipe.Destroy();
    if ASCEND_IS_AIV {
        if (block >= schedule.FirstPostVector()) {
            RunPost(args, schedule, block - schedule.FirstPostVector(), history,
                prefetchExt, postGroupPolicy);
        }
    }
}

}  // namespace

extern "C" __global__ __aicore__ void lifetch_v2(
    GM_ADDR bindings, uint32_t batch, uint32_t batchPerRound, uint32_t history,
    uint32_t postAivs, uint32_t postGroupPolicy) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunLifetchV2Core(bindings, nullptr, batch, batchPerRound, history,
        postAivs, postGroupPolicy);
#endif
}

extern "C" __global__ __aicore__ void lifetch_v2_prefetch(
    GM_ADDR bindings, GM_ADDR prefetchBindings, uint32_t batch,
    uint32_t batchPerRound, uint32_t history, uint32_t postAivs) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    RunLifetchV2Core(bindings, prefetchBindings, batch, batchPerRound, history,
        postAivs, static_cast<uint32_t>(lifetchv2::PostGroupPolicy::RoundRobin));
#endif
}

__aicore__ inline void ZeroPrefetchRange(
    __gm__ uint32_t* address, LocalTensor<uint32_t> zeros, uint32_t count) {
    using namespace AscendC;
    GlobalTensor<uint32_t> target;
    target.SetGlobalBuffer(address);
    constexpr uint32_t chunk = 4096;
    for (uint32_t offset = 0; offset < count; offset += chunk) {
        const uint32_t size = count - offset < chunk ? count - offset : chunk;
        DataCopy(target[offset], zeros, size);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    }
}
#endif  // defined(__CCE_AICORE__)

extern "C" __global__ __aicore__ void lifetch_v2_reset_prefetch(
    GM_ADDR prefetchBindings, uint32_t rows, uint32_t history) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t row = GetBlockIdx();
        if (row >= rows) return;
        auto ext = reinterpret_cast<__gm__ const lifetchv2::PrefetchBindingsExt*>(prefetchBindings);
        if (!ext || ext->magic != lifetchv2::kPrefetchExtensionMagic ||
            ext->version != lifetchv2::kPrefetchExtensionVersion ||
            ext->bytes != sizeof(lifetchv2::PrefetchBindingsExt) ||
            !ext->candidateState || !ext->slotRecords || !ext->queueLedger ||
            !ext->candidateCapacity || !ext->maxEpochs) {
            return;
        }
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        constexpr uint32_t zeroWords = 4096;
        pipe.InitBuffer(buffer, zeroWords * sizeof(uint32_t));
        auto zeros = buffer.Get<uint32_t>();
        Duplicate(zeros, 0U, zeroWords);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);

        const uint32_t stateWords = lifetchv2::PrefetchStateStrideWordsDevice(history);
        auto stateWordsPtr = reinterpret_cast<__gm__ uint32_t*>(ext->candidateState) +
            uint64_t(row) * stateWords;
        ZeroPrefetchRange(stateWordsPtr, zeros, stateWords);
        auto slotWords = reinterpret_cast<__gm__ uint32_t*>(ext->slotRecords) +
            uint64_t(row) * ext->candidateCapacity * 16;
        ZeroPrefetchRange(slotWords, zeros, ext->candidateCapacity * 16);
        auto ledgerWords = reinterpret_cast<__gm__ uint32_t*>(ext->queueLedger) +
            uint64_t(row) * ext->maxEpochs * 16;
        ZeroPrefetchRange(ledgerWords, zeros, ext->maxEpochs * 16);

        auto state = reinterpret_cast<__gm__ lifetchv2::PrefetchCandidateState*>(stateWordsPtr);
        state->generation = ext->generation;
        state->bitmapWords = lifetchv2::PrefetchBitmapWordsDevice(history);
        lifetchv2::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(state), sizeof(*state));
        pipe.Destroy();
    }
#endif
}

extern "C" __global__ __aicore__ void lifetch_v2_reset_ready(
    GM_ADDR bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history) {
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
