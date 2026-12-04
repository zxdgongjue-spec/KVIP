#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "round_schedule.h"
#include "score_bindings.h"

struct QLITilingData {
    uint32_t bSize, tSize, gSize, s1Size, s2Size, blockSize;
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

#include "post_group.h"
}  // namespace
#endif

extern "C" __global__ __aicore__ void lifetch_v2(
    GM_ADDR bindings, uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t postAivs) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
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
    const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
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

    // Publish each nonempty row shard after ScoreRange drains its HBM writes.
    // Each scoring AIV owns the first cache line of its Ready record.
    // The paired AIC writes timing into the second cache line, avoiding
    // cross-core write sharing while keeping the Ready ABI invocation-local.
    GlobalTensor<uint64_t> ready;
    if ASCEND_IS_AIV {
        ready.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->ready));
    }
    GlobalTensor<uint64_t> scoreTrace;
    if ASCEND_IS_AIC {
        if (args->postTrace && args->scoreTrace) {
            scoreTrace.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(args->scoreTrace));
        }
    }

    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t scoreCores = schedule.ScoreCores(round);
        const uint32_t bias = lifetchv2::ScoreAlignmentBias(round);
        if (core >= scoreCores) break;
        uint32_t lengths[lifetchv2::kMaxBatch];
        lifetchv2::ScoreRow rows[lifetchv2::kMaxBatch];
        const uint32_t count = schedule.RowCount(round);
        const uint32_t first = schedule.FirstRow(round);
        for (uint32_t i = 0; i < count; ++i) {
            lengths[i] = Shorter(keyLengths[first + i], history);
        }
        const uint64_t total = lifetchv2::OrderScoreRows(schedule, round, lengths, rows);
        for (uint32_t i = 0; i < count; ++i) {
            const uint32_t begin = lifetchv2::ScoreBoundary(total, scoreCores, core, rows[i], bias);
            const uint32_t end = lifetchv2::ScoreBoundary(total, scoreCores, core + 1, rows[i], bias);
            if (begin == end) continue;
            uint64_t scoreBegin = 0;
            uint64_t scoreAicBegin = 0;
            if ASCEND_IS_AIV {
                if (args->postTrace) scoreBegin = GetSystemCycle();
            }
            if ASCEND_IS_AIC {
                if (args->postTrace) scoreAicBegin = GetSystemCycle();
            }

            score.ScoreRange(rows[i].row, begin, end);

            if ASCEND_IS_AIC {
                if (args->postTrace && args->scoreTrace) {
                    const uint64_t scoreAicEnd = GetSystemCycle();
                    // One 128-byte cache line per AIC: no sharing with AIV Ready writes
                    // or with another AIC's diagnostic record.
                    const uint32_t word =
                        (rows[i].row * schedule.ScoreCores(0) + core) * 16;
                    scoreTrace.SetValue(word, scoreAicBegin);
                    scoreTrace.SetValue(word + 1, scoreAicEnd);
                    scoreTrace.SetValue(word + 2, begin);
                    scoreTrace.SetValue(word + 3, end);
                    DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE,
                        DcciDst::CACHELINE_OUT>(scoreTrace[word]);
                }
            }

            if ASCEND_IS_AIV {
                const uint32_t word = schedule.ReadyWord(rows[i].row, block);
                if (args->postTrace) {
                    ready.SetValue(word + 1, scoreBegin);
                    ready.SetValue(word + 2, GetSystemCycle());
                    ready.SetValue(word + 3, begin);
                    ready.SetValue(word + 4, end);
                }
                ready.SetValue(word, 1);
                DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(ready[word]);
            }
        }
    }
    pipe.Destroy();
    if ASCEND_IS_AIV {
        if (block >= schedule.FirstPostVector()) {
            RunPost(args, schedule, block - schedule.FirstPostVector(), history);
        }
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
