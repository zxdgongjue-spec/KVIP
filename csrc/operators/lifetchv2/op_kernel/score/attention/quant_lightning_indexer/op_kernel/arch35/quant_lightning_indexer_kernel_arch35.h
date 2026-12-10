/**
 * Copyright (c) 2026 Huawei Technologies Co., Ltd.
 * This program is free software, you can redistribute it and/or modify it under the terms and conditions of
 * CANN Open Software License Agreement Version 2.0 (the "License").
 * Please refer to the License for details. You may not use this file except in compliance with the License.
 * THIS SOFTWARE IS PROVIDED ON AN "AS IS" BASIS, WITHOUT WARRANTIES OF ANY KIND, EITHER EXPRESS OR IMPLIED,
 * INCLUDING BUT NOT LIMITED TO NON-INFRINGEMENT, MERCHANTABILITY, OR FITNESS FOR A PARTICULAR PURPOSE.
 * See LICENSE in the root of the software repository for the full text of the License.
 */

/*!
 * \file quant_lightning_indexer_kernel_arch35.h
 * \brief
 */

#ifndef QUANT_LIGHTNING_INDEXER_KERNEL_H
#define QUANT_LIGHTNING_INDEXER_KERNEL_H

#include "kernel_operator.h"
#include "kernel_operator_list_tensor_intf.h"
#include "kernel_tiling/kernel_tiling.h"
#include "lib/matmul_intf.h"
#include "lib/matrix/matmul/tiling.h"
#include "../quant_lightning_indexer_common.h"
#include "../../../lightning_indexer/op_kernel/arch35/common/lightning_indexer_kernel_base_arch35.h"
#include "quant_lightning_indexer_service_vector_arch35.h"
#include "quant_lightning_indexer_service_cube_arch35.h"

namespace QLIKernel {
using namespace QLICommon;
using namespace matmul;
using AscendC::CacheMode;
using AscendC::CrossCoreSetFlag;
using AscendC::CrossCoreWaitFlag;

// 由于S2循环前，RunInfo还没有赋值，使用TempLoopInfo临时存放B、N、S1轴相关的信息；同时减少重复计算
struct TempLoopInfo {
    uint32_t bN2Idx = 0;
    uint32_t bIdx = 0U;
    uint32_t gS1Idx = 0U;
    uint32_t n2Idx = 0U;
    uint32_t gS1LoopEnd = 0U;    // gS1方向循环的结束Idx
    uint32_t s2LoopEnd = 0U;     // S2方向循环的结束Idx
    uint32_t actS1Size = 1U;     // 当前Batch循环处理的S1轴的实际大小
    uint32_t actS2SizeOrig = 0U; // 压缩前s2
    uint32_t actS2Size = 0U;
    bool curActSeqLenIsZero = false;
    bool needDealActS1LessThanS1 = false; // S1的实际长度小于shape的S1长度时，是否需要清理输出
    uint32_t actMBaseSize = 0U;           // m轴(gS1)方向实际大小
    uint32_t mBasicSizeTail = 0U;         // gS1方向循环的尾基本块大小
    uint32_t s2BasicSizeTail = 0U;        // S2方向循环的尾基本块大小
    uint32_t validS2Len = 0U;
};

template <typename QLIT>
class QuantLightningIndexerKernel {
public:
    __aicore__ inline QuantLightningIndexerKernel(){};
    __aicore__ inline void Init(__gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *weights,
                                __gm__ uint8_t *queryScale, __gm__ uint8_t *keyScale, __gm__ uint8_t *actualSeqLengthsQ,
                                __gm__ uint8_t *actualSeqLengthsK, __gm__ uint8_t *blockTable,
                                __gm__ uint8_t *workspace,
                                const QLITilingData *__restrict tiling, TPipe *tPipe);
    __aicore__ inline void ScoreRange(uint32_t row, uint32_t begin, uint32_t end,
        uint32_t queryStart, uint64_t pageTableOffset, uint32_t weightStride, AscendC::GlobalTensor<uint64_t> progress,
        uint32_t progressWord, uint64_t scoreBegin);


    // =================================类型定义区=================================
    using Q_T = typename QLIT::queryType;
    using K_T = typename QLIT::keyType;
    using OUT_T = typename QLIT::outputType;
    static constexpr bool PAGE_ATTENTION = QLIT::pageAttention;
    static constexpr LI_LAYOUT Q_LAYOUT_T = QLIT::layout;
    static constexpr LI_LAYOUT K_LAYOUT_T = QLIT::keyLayout;
    static_assert(PAGE_ATTENTION && Q_LAYOUT_T == LI_LAYOUT::BSND &&
                  K_LAYOUT_T == LI_LAYOUT::PA_BSND, "V2 uses BSND queries and paged KV");
    using W_T = typename QLIT::weightType;
    using SCALE_T = typename QLIT::scaleType;
    using SCORE_T = typename QLIT::scoreType;

    QLIMatmul<QLIT> matmulService;
    QLIVector<QLIT> vectorService;

    // =================================常量区=================================
    static constexpr uint32_t SYNC_C1_V1_FLAG = 4;
    static constexpr uint32_t SYNC_V1_C1_FLAG = 5;
    static constexpr uint32_t HEAD_DIM = 128;
    static constexpr uint32_t K_HEAD_NUM = 1;
    static constexpr uint32_t GM_ALIGN_BYTES = 512;
    static constexpr uint32_t M_BASE_SIZE = 128;
    static constexpr uint32_t S1_BASE_SIZE = 4;
    static constexpr uint32_t S2_BASE_SIZE = 128;

    static constexpr int64_t LD_PREFETCH_LEN = 2;
    // for workspace double
    static constexpr uint32_t WS_DOUBLE = 2;

protected:
    TPipe *pipe = nullptr;

    // offset
    uint64_t queryCoreOffset = 0ULL;
    uint64_t weightsCoreOffset = 0ULL;
    // ================================Global Buffer区=================================
    GlobalTensor<Q_T> queryGm;
    GlobalTensor<K_T> keyGm;
    GlobalTensor<W_T> weightsGm;
    GlobalTensor<SCALE_T> qScaleGm;
    GlobalTensor<SCALE_T> kScaleGm;
    GlobalTensor<uint32_t> actualSeqLengthsGmQ;
    GlobalTensor<uint32_t> actualSeqLengthsGm;
    GlobalTensor<int32_t> blockTableGm;
    uint32_t sourceQueryStart = 0;
    uint64_t sourcePageTableOffset = 0;

    // ================================类成员变量====================================
    // aic、aiv核信息
    uint32_t tmpBlockIdx = 0U;
    uint32_t aiCoreIdx = 0U;

    QLICommon::ConstInfo constInfo{};
    TempLoopInfo tempLoopInfo{};
    QLICommon::SplitCoreInfo splitCoreInfo{};

    // ================================Init functions==================================
    __aicore__ inline void InitBuffers();
    __aicore__ inline void InitTilingData(const QLITilingData *__restrict tilingData);
    __aicore__ inline void InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsK);
    // ================================Params Calc=====================================
    __aicore__ inline void CalcGS1LoopParams(uint32_t bN2Idx);
    __aicore__ inline void GetBN2Idx(uint32_t bN2Idx);
    __aicore__ inline uint32_t GetActualSeqLen(uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq,
                                               GlobalTensor<uint32_t> &actualSeqLengthsGm, uint32_t defaultSeqLen);
    __aicore__ inline void GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t &actS1Size, uint32_t &actS2Size,
                                               uint32_t &actS2SizeOrig);
    __aicore__ inline void CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx);
    __aicore__ inline void CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx, QLICommon::RunInfo &runInfo,
                                       uint32_t qScaleLoop, uint32_t kScaleLoop);
};

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::InitTilingData(const QLITilingData *__restrict tilingData)
{
    constInfo.batchSize = tilingData->bSize;
    constInfo.tSize = tilingData->tSize;
    constInfo.qHeadNum = constInfo.gSize = tilingData->gSize;
    constInfo.kSeqSize = tilingData->s2Size;
    constInfo.kCacheBlockSize = tilingData->blockSize;
    constInfo.maxBlockNumPerBatch = tilingData->maxBlockNumPerBatch;
    constInfo.qSeqSize = tilingData->s1Size;
    constInfo.attenMaskFlag = (tilingData->sparseMode == 3);
    constInfo.keyStride0 = tilingData->keyStride0;
    constInfo.keyDequantScaleStride0 = tilingData->keyDequantScaleStride0;
    constInfo.outputLayout = Q_LAYOUT_T; // 输出和输入形状一致

    constInfo.kHeadNum = K_HEAD_NUM;
    constInfo.headDim = HEAD_DIM;

    constInfo.mBaseSize = S1_BASE_SIZE * constInfo.gSize;
    constInfo.s2BaseSize = S2_BASE_SIZE;
    constInfo.s1BaseSize = S1_BASE_SIZE;

    // V2 splits history tiles across its AICs. The four queries share
    // the native Q4 tile at every batch size.
    constInfo.setL2DisableFlag = constInfo.tSize / constInfo.batchSize <= constInfo.s1BaseSize;
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::InitBuffers()
{
    LIV2Common::InitBuffers(vectorService, matmulService, pipe);
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::InitActualSeqLen(__gm__ uint8_t *actualSeqLengthsQ,
                                                                           __gm__ uint8_t *actualSeqLengthsK)
{
    LICommon::InitActualSeqLen(actualSeqLengthsQ, actualSeqLengthsK, constInfo, actualSeqLengthsGmQ,
                               actualSeqLengthsGm);
}

template <typename QLIT>
__aicore__ inline uint32_t QuantLightningIndexerKernel<QLIT>::GetActualSeqLen(
    uint32_t bIdx, uint32_t actualLenDims, bool isAccumSeq, GlobalTensor<uint32_t> &actualSeqLengthsGm,
    uint32_t defaultSeqLen)
{
    return LICommon::GetActualSeqLen(bIdx, actualLenDims, isAccumSeq, actualSeqLengthsGm, defaultSeqLen);
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::GetS1S2ActualSeqLen(uint32_t bIdx, uint32_t &actS1Size,
                                                                              uint32_t &actS2Size,
                                                                              uint32_t &actS2SizeOrig)
{
    actS1Size = GetActualSeqLen(bIdx, constInfo.actualLenQDims, constInfo.isAccumSeqS1, actualSeqLengthsGmQ,
                                constInfo.qSeqSize);
    actS2SizeOrig =
        GetActualSeqLen(bIdx, constInfo.actualLenDims, constInfo.isAccumSeqS2, actualSeqLengthsGm, constInfo.kSeqSize);
    if (actS1Size > constInfo.qSeqSize) {
        actS1Size = constInfo.qSeqSize;
    }
    if (actS2SizeOrig > constInfo.kSeqSize) {
        actS2SizeOrig = constInfo.kSeqSize;
    }
    actS2Size = actS2SizeOrig;
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::Init(
    __gm__ uint8_t *query, __gm__ uint8_t *key, __gm__ uint8_t *weights, __gm__ uint8_t *queryScale,
    __gm__ uint8_t *keyScale, __gm__ uint8_t *actualSeqLengthsQ, __gm__ uint8_t *actualSeqLengthsK,
    __gm__ uint8_t *blockTable, __gm__ uint8_t *workspace,
    const QLITilingData *__restrict tiling, TPipe *tPipe)
{
    if ASCEND_IS_AIV {
        tmpBlockIdx = GetBlockIdx(); // vec:0-47
        aiCoreIdx = tmpBlockIdx / 2;
    } else {
        tmpBlockIdx = GetBlockIdx(); // cube:0-23
        aiCoreIdx = tmpBlockIdx;
    }

    InitTilingData(tiling);
    InitActualSeqLen(actualSeqLengthsQ, actualSeqLengthsK);

    pipe = tPipe;
    GlobalTensor<SCORE_T> scoreGm;
    scoreGm.SetGlobalBuffer(reinterpret_cast<__gm__ SCORE_T*>(workspace));

    if ASCEND_IS_AIV {
        vectorService.InitParams(constInfo, tiling);
        weightsGm.SetGlobalBuffer((__gm__ W_T *)weights);
        qScaleGm.SetGlobalBuffer((__gm__ SCALE_T *)queryScale);
        kScaleGm.SetGlobalBuffer((__gm__ SCALE_T *)keyScale);
        if (constInfo.setL2DisableFlag) {
            kScaleGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
        vectorService.InitVecInputTensor(weightsGm, qScaleGm, kScaleGm, blockTableGm);
        vectorService.InitVecWorkspaceTensor(scoreGm);
    } else {
        matmulService.InitParams(constInfo);
        queryGm.SetGlobalBuffer((__gm__ Q_T *)query);
        blockTableGm.SetGlobalBuffer((__gm__ int32_t *)blockTable);
        keyGm.SetGlobalBuffer((__gm__ K_T *)key);
        if (constInfo.setL2DisableFlag) {
            keyGm.SetL2CacheHint(CacheMode::CACHE_MODE_DISABLE);
        }
        matmulService.InitMm1GlobalTensor(blockTableGm, keyGm, queryGm);
    }
    InitBuffers();
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::GetBN2Idx(uint32_t bN2Idx)
{
    LIV2Common::GetBN2Idx(tempLoopInfo, constInfo, bN2Idx);
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::CalcS2LoopParams(uint32_t bN2LoopIdx, uint32_t gS1LoopIdx)
{
    if (!constInfo.attenMaskFlag) {
        tempLoopInfo.validS2Len = tempLoopInfo.actS2Size;
    }
    LIV2Common::CalcS2LoopParams<false>(tempLoopInfo, constInfo, splitCoreInfo, bN2LoopIdx, gS1LoopIdx, 1U,
                                        &tempLoopInfo.validS2Len);
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::CalcGS1LoopParams(uint32_t bN2LoopIdx)
{
    GetBN2Idx(bN2LoopIdx);
    GetS1S2ActualSeqLen(tempLoopInfo.bIdx, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size, tempLoopInfo.actS2SizeOrig);
    LIV2Common::CalcGS1LoopParams<(Q_LAYOUT_T == QLICommon::LI_LAYOUT::BSND)>(tempLoopInfo, constInfo, splitCoreInfo,
                                                                              bN2LoopIdx);
}

template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::CalcRunInfo(uint32_t loop, uint32_t s2LoopIdx,
                                                                      QLICommon::RunInfo &runInfo, uint32_t qScaleLoop,
                                                                      uint32_t kScaleLoop)
{
    runInfo.s2Start = splitCoreInfo.s2Start;
    runInfo.validS2Len = tempLoopInfo.validS2Len;
    runInfo.qScaleLoop = qScaleLoop;
    runInfo.kScaleLoop = kScaleLoop;
    if (!LIV2Common::InitRunInfoBase(loop, s2LoopIdx, runInfo, tempLoopInfo, constInfo, splitCoreInfo)) {
        return;
    }

    if (runInfo.isFirstS2InnerLoop) {
        const uint64_t actualSeqQPrefixSum = sourceQueryStart;
        uint64_t tndBIdxOffset = actualSeqQPrefixSum * constInfo.qHeadNum * constInfo.headDim;
        // B,S1,N1(N2,G),D
        queryCoreOffset = tndBIdxOffset + runInfo.gS1Idx * constInfo.mBaseSize * constInfo.headDim;
        // B,S1,N1(N2,G)/T,N1(N2,G)
        weightsCoreOffset = actualSeqQPrefixSum * constInfo.qHeadNum + runInfo.n2Idx * constInfo.gSize;
    }
    runInfo.tensorQueryOffset = queryCoreOffset;
    runInfo.tensorWeightsOffset = weightsCoreOffset;
    runInfo.pageTableOffset = sourcePageTableOffset;
}


template <typename QLIT>
__aicore__ inline void QuantLightningIndexerKernel<QLIT>::ScoreRange(
    uint32_t row, uint32_t begin, uint32_t end, uint32_t queryStart, uint64_t pageTableOffset, uint32_t weightStride, AscendC::GlobalTensor<uint64_t> progress,
        uint32_t progressWord, uint64_t scoreBegin)
{
    sourceQueryStart = queryStart;
    sourcePageTableOffset = pageTableOffset;
    using Flags = QLICommon::ConstInfo;
    splitCoreInfo.bN2End = row;
    splitCoreInfo.s2Start = begin;
    splitCoreInfo.s2End = end - 1;
    GetBN2Idx(row);
    GetS1S2ActualSeqLen(row, tempLoopInfo.actS1Size, tempLoopInfo.actS2Size, tempLoopInfo.actS2SizeOrig);
    if (!tempLoopInfo.actS1Size || !tempLoopInfo.actS2Size) {
        return;
    }
    splitCoreInfo.gS1End = CeilDiv(
        tempLoopInfo.actS1Size * constInfo.gSize, constInfo.mBaseSize) - 1;
    CalcGS1LoopParams(row);

    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(Flags::CROSS_VC_EVENT);
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(Flags::CROSS_VC_EVENT + 1);
    } else {
        matmulService.AllocEventID();
    }

    uint32_t loop = 0;
    QLICommon::RunInfo info{};
    info.weightStride = weightStride;
    const uint32_t lastGroup = tempLoopInfo.gS1LoopEnd;
    for (uint32_t group = 0; group <= lastGroup; ++group) {
        splitCoreInfo.gS1End = group;
        CalcS2LoopParams(row, group);
        for (uint32_t tile = begin; tile < end; ++tile, ++loop) {
            CalcRunInfo(loop, tile, info, group, 1 + (tile - begin) / QLICommon::kScaleTiles);
            if ASCEND_IS_AIC {
                matmulService.ComputeMm1(info);
            } else {
                vectorService.ProcessVec1(info);
                const uint32_t completed = tile + 1;
                if (group == lastGroup && completed < end && completed % lifetchv2::kScoreChunkTiles == 0) {
                    PipeBarrier<PIPE_ALL>();
                    if (scoreBegin) {
                        const uint64_t tick = AscendC::GetSystemCycle();
                        progress.SetValue(progressWord + 1, scoreBegin);
                        progress.SetValue(progressWord + 2, tick);
                        if (completed == lifetchv2::kScoreChunkTiles) progress.SetValue(progressWord + 3, tick);
                    }
                    const uint32_t chunk = completed / lifetchv2::kScoreChunkTiles - 1;
                    progress.SetValue(progressWord, progress.GetValue(progressWord) | (uint64_t{1} << chunk));
                    AscendC::DataCacheCleanAndInvalid<uint64_t, AscendC::CacheLine::SINGLE_CACHE_LINE,
                        AscendC::DcciDst::CACHELINE_OUT>(progress[progressWord]);
                }
            }
        }
    }

    if ASCEND_IS_AIV {
        vectorService.FreeEventID();
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(4);
    } else {
        matmulService.FreeEventID();
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT);
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT + 1);
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT + Flags::AIV0_AIV1_OFFSET);
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT + Flags::AIV0_AIV1_OFFSET + 1);
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(4);
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(4 + Flags::AIV0_AIV1_OFFSET);
    }
    PipeBarrier<PIPE_ALL>();
}

}  // namespace QLIKernel

#endif
