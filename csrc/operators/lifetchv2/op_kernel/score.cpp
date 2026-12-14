#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "round_schedule.h"
#include "score_bindings.h"
#include "hybrid_fifo.h"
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
#if defined(LIFETCH_V2_MIX_CCU)
#include "kvaf_ccu_mix_device.h"
#include "post_stripe_layout.h"
#endif

namespace {
constexpr uint32_t kQueries = 4;

__aicore__ inline uint32_t Shorter(uint32_t a, uint32_t b) {
    return a < b ? a : b;
}

#include "post_group.h"
#if defined(LIFETCH_V2_MIX_CCU)
#include "hybrid_pack.h"
#endif
#include "fetch_group.h"
#if defined(LIFETCH_V2_MIX_CCU)
__aicore__ inline void ResolveRounds(const __gm__ lifetchv2::RoundExportBinding* table,
    const __gm__ kvaf::ccu::CcuResolveArgs* args, uint32_t rounds, uint32_t lane) {
    for (uint32_t i = 0; i < rounds; ++i) {
        const auto gather = reinterpret_cast<const __gm__ lifetchv2::GatherBindings*>(table[i].gather);
        const auto ready = table[i].ready;
        const auto a = kvaf_ccu_aiv::LoadMixArgs(args + i);
        const bool singleList = !SplitsExportList(table, i, i + 1, rounds);
        const bool matches = singleList && gather && a.miss_count == gather->count &&
            a.indices == gather->indices && a.offsets == gather->offsets &&
            a.output_indices == gather->outputIndices && a.request_capacity == gather->capacity;
        kvaf_ccu_aiv::ResolveMixRound(a, lane, ready, matches);
    }
}
#endif
}  // namespace
#endif

extern "C" __global__ __aicore__ void lifetch_v2(
    GM_ADDR bindings, GM_ADDR gather, GM_ADDR ownerState, uint32_t batch, uint32_t batchPerRound, uint32_t history, uint32_t postAivs, GM_ADDR modelQuery,
    GM_ADDR modelWeights, GM_ADDR modelScale, GM_ADDR modelPages, GM_ADDR rowSources, uint32_t weightStride, uint32_t pageStride, uint32_t tailStride, GM_ADDR fetchBindings, uint32_t fetchAivs, uint32_t firstRound, uint32_t endRound) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    using namespace AscendC;
    const bool perRoundGather = (endRound & lifetchv2::kPerRoundGather) != 0;
    endRound &= ~lifetchv2::kPerRoundGather;
    GM_ADDR postCcuArgs = nullptr;
#if defined(LIFETCH_V2_MIX_CCU)
    const uint32_t hybridTickets = (endRound & lifetchv2::kHybridMask) >> lifetchv2::kHybridShift;
    endRound &= ~lifetchv2::kHybridMask;
    const auto hybrid = reinterpret_cast<const __gm__ lifetchv2::HybridBindings*>(gather);
    if (hybridTickets) {
        if (!lifetchv2::HybridGeometry(batch, batchPerRound, GetBlockNum(), postAivs, fetchAivs, hybridTickets) ||
            !hybrid || !fetchBindings || firstRound || endRound != batch / 2 || perRoundGather) return;
        gather = nullptr;  // Keep Post on the stock FIFO path, with no CCU side work.
    }
    const bool mixCcu = (endRound & lifetchv2::kMixCcu) != 0;
    endRound &= ~lifetchv2::kMixCcu;
    const auto mixArgs = mixCcu ? reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(fetchBindings) : nullptr;
    if (mixCcu) {
        if (!perRoundGather || !mixArgs || firstRound) return;
        const bool paired = lifetchv2::PairedPostGeometry(batch, batchPerRound,
            GetBlockNum(), postAivs, fetchAivs) && endRound == batch / 2;
        if (paired || (!fetchAivs && batchPerRound == 4 && postAivs == 16)) postCcuArgs = fetchBindings;
        else if (fetchAivs != 2) return;
        fetchBindings = nullptr;
    }
#endif
    lifetchv2::RoundSchedule schedule;
    if (!lifetchv2::MakeRoundSchedule(batch, batchPerRound, GetBlockNum(), postAivs, schedule, fetchAivs) ||
        firstRound >= endRound || endRound > schedule.RoundCount() ||
        (perRoundGather && (fetchBindings || !gather))) {
        return;
    }
    const uint32_t block = GetBlockIdx();
    uint32_t core = block;
    if ASCEND_IS_AIV {
        core /= lifetchv2::kVectorsPerCube;
    }
    auto args = reinterpret_cast<__gm__ const lifetchv2::ScoreBindings*>(bindings);
    const auto sources = reinterpret_cast<__gm__ const uint32_t*>(rowSources);
    // In later chunks the Post lanes and their paired cubes have no score
    // shards. They can enter Post without allocating QLI buffers and events.
    if (firstRound == 0 || core < schedule.scoreCores) {
        const auto keyLengths = reinterpret_cast<__gm__ const uint32_t*>(args->keyLengths);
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

        for (uint32_t round = firstRound; round < endRound; ++round) {
            const uint32_t scoreCores = schedule.ScoreCores(round);
            const uint32_t bias = lifetchv2::ScoreAlignmentBias(round);
            if (core >= scoreCores) break;
            const uint32_t cut = (core + lifetchv2::ScoreCoreShift(round, scoreCores)) % scoreCores;
            lifetchv2::ScoreRow rows[lifetchv2::kMaxBatch];
            const uint32_t count = schedule.RowCount(round);
            const uint32_t first = schedule.FirstRow(round);
#if defined(LIFETCH_V2_MIX_CCU)
            const bool pairedScore = hybridTickets >= 4;
#else
            constexpr bool pairedScore = false;
#endif
            lifetchv2::ScorePair pair{};
            uint64_t total = 0;
            if (pairedScore) {
                pair.Plan(first, Shorter(keyLengths[first], history), Shorter(keyLengths[first + 1], history),
                          scoreCores, cut, rows);
            } else {
                uint32_t lengths[lifetchv2::kMaxBatch];
                for (uint32_t i = 0; i < count; ++i) {
                    lengths[i] = Shorter(keyLengths[first + i], history);
                }
                total = lifetchv2::OrderScoreRows(schedule, round, lengths, rows);
            }
            for (uint32_t i = 0; i < count; ++i) {
                const uint32_t begin = pairedScore ? pair.Boundary(pair.lo, rows[i]) :
                    lifetchv2::ScoreBoundary(total, scoreCores, cut, rows[i], bias);
                const uint32_t end = pairedScore ? pair.Boundary(pair.hi, rows[i]) :
                    lifetchv2::ScoreBoundary(total, scoreCores, cut + 1, rows[i], bias);
                if (begin == end) continue;
                uint64_t scoreBegin = 0;
                if ASCEND_IS_AIV {
                    if (args->postTrace) scoreBegin = GetSystemCycle();
                }
                const uint32_t row = rows[i].row;
                const uint32_t queryStart = sources ? sources[row] : row * kQueries;
                const uint64_t pageBase = sources ? uint64_t(sources[batch + row] & 0xffffU) * pageStride :
                    uint64_t(row) * tiling.maxBlockNumPerBatch;
                score.ScoreRange(row, begin, end, queryStart, pageBase, weightStride);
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
    }
    if ASCEND_IS_AIV {
        const auto fetch = reinterpret_cast<__gm__ const lifetchv2::FetchBindings*>(fetchBindings);
        if (block >= schedule.FirstFetchVector()) {
            const uint32_t lane = block - schedule.FirstFetchVector();
#if defined(LIFETCH_V2_MIX_CCU)
            if (hybridTickets) {
                RunFetch<true>(args, fetch, fetchAivs, lane, hybrid, hybridTickets, batch);
                return;
            }
            if (mixArgs) {
                ResolveRounds(reinterpret_cast<const __gm__ lifetchv2::RoundExportBinding*>(gather),
                    mixArgs, endRound, lane);
                return;
            }
#endif
            if (fetch && lane < fetchAivs) RunFetch<false>(args, fetch, fetchAivs, lane);
        } else if (block >= schedule.FirstPostVector()) {
            const auto owners = reinterpret_cast<__gm__ const lifetchv2::OwnerStateLayout*>(ownerState);
            const uint32_t lane = block - schedule.FirstPostVector();
#if defined(LIFETCH_V2_MIX_CCU)
            // HybridGeometry guarantees two complete rows per round and
            // four Post groups. The plain FIFO needs no exporter or resolver.
            if (hybridTickets >= 4 && !owners && !sources) {
                RunPost<uint32_t, true>(args, nullptr, nullptr, schedule, lane, history,
                    tailStride, nullptr, fetch, 0, endRound, nullptr, nullptr);
                return;
            }
#endif
            const auto descriptors = perRoundGather ? nullptr :
                reinterpret_cast<__gm__ const lifetchv2::GatherBindings*>(gather);
            const auto roundExports = perRoundGather ?
                reinterpret_cast<__gm__ const lifetchv2::RoundExportBinding*>(gather) : nullptr;
            if (owners && (owners->tokenStride & lifetchv2::kCompactTokenMap)) {
                RunPost<int16_t>(args, descriptors, owners, schedule, lane, history, tailStride, sources, fetch, firstRound, endRound, roundExports, postCcuArgs);
            } else {
                RunPost<uint32_t>(args, descriptors, owners, schedule, lane, history, tailStride, sources, fetch, firstRound, endRound, roundExports, postCcuArgs);
            }
        }
    }
#endif
}

extern "C" __global__ __aicore__ void lifetch_v2_reset_ready(
    GM_ADDR bindings, uint32_t wordsPerRow, uint32_t rows, uint32_t history, GM_ADDR fetchBindings, uint32_t fetchAivs, GM_ADDR exportGather, uint32_t firstRow, GM_ADDR rowCountPointers) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t localRow = GetBlockIdx();
        if (localRow >= rows) return;
        const uint32_t row = firstRow + localRow;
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
        uint64_t countAddress = 0;
        if (rowCountPointers) {
            countAddress = reinterpret_cast<__gm__ const uint64_t*>(rowCountPointers)[row];
        } else if (exportGather && !localRow) {
            countAddress = reinterpret_cast<__gm__ const lifetchv2::GatherBindings*>(exportGather)->count;
        }
        if (countAddress) {
            Simt::VF_CALL<PublishServiceStatus>(Simt::Dim3{32,1,1},
                reinterpret_cast<__gm__ uint32_t*>(countAddress), 0U);
        }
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
