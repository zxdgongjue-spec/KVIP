#pragma once

#include "arch35/vf/quant_lightning_indexer_topk.h"

#ifndef LIFETCHV2_ENABLE_TOPK_CUTOFF_PREFILTER
#define LIFETCHV2_ENABLE_TOPK_CUTOFF_PREFILTER 1
#endif

namespace lifetchv2 {

__simd_vf__ inline void ChunkMax(__ubuf__ uint16_t* data, __ubuf__ uint16_t* result, uint32_t length) {
    using namespace AscendC::Reg;
    auto mask = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<uint16_t> maxValue, values;
    Duplicate(maxValue, uint16_t{0}, mask);
    for (uint32_t i = 0; i < length; i += 128) {
        LoadAlign(values, data + i);
        Max(maxValue, maxValue, values, mask);
    }
    Reduce<ReduceType::MAX>(maxValue, maxValue, mask);
    StoreAlign<uint16_t, StoreDist::DIST_NORM>(result, maxValue, mask);
}

// Native LI's FP16-score chunk merge. The same UB is reused for all four
// queries on the post AIV; callers consume IDs before selecting the next Q.
class ScoreTopK {
public:
    static constexpr uint32_t kCount = 2048;
    static constexpr uint32_t kChunk = 16384;
    static constexpr uint32_t kAlignment = 256;

    __aicore__ inline void Init(AscendC::TPipe& pipe) {
        using namespace AscendC;
        topk_.Init(kCount, kChunk);
        pipe.InitBuffer(merge_, (kCount + kChunk) * sizeof(uint16_t));
        pipe.InitBuffer(indices_, (kCount + 64) * sizeof(uint32_t));
        pipe.InitBuffer(scores_, kCount * sizeof(uint16_t));
        pipe.InitBuffer(otherChunk_, kChunk * sizeof(uint16_t));
        pipe.InitBuffer(scratch_, topk_.GetSharedTmpBufferSize());
        auto storage = scratch_.Get<uint32_t>();
        auto indices = indices_.Get<uint32_t>();
        topk_.InitBuffers(storage, indices);
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> Select(
        AscendC::GlobalTensor<uint16_t> input, uint32_t length, uint64_t* timing, AscendC::LocalTensor<uint16_t> firstChunk) {
        using namespace AscendC;
        auto indices = indices_.Get<uint32_t>();
        if (length <= kCount) {
            Duplicate(indices, UINT32_MAX, kCount);
            PipeBarrier<PIPE_V>();
            if (length) {
                CreateVecIndex(indices.ReinterpretCast<int32_t>(), int32_t{0}, length);
            }
            PipeBarrier<PIPE_ALL>();
            return indices;
        }

        auto merged = merge_.Get<uint16_t>();
        auto scores = scores_.Get<uint16_t>();
        const uint32_t chunks = 1 + (length - 1) / kChunk;
        LocalTensor<uint16_t> staging[2]{firstChunk, otherChunk_.Get<uint16_t>()};
        SubmitCopy(input, length, 0, staging[0]);
        for (uint32_t i = 0; i < chunks; ++i) {
            auto current = staging[i % 2];
            const uint32_t remaining = length - i * kChunk;
            const uint32_t size = remaining < kChunk ? remaining : kChunk;
            const uint32_t prefix = i ? kCount : 0;
            const uint32_t aligned = (size + kAlignment - 1) / kAlignment * kAlignment;
            const uint64_t loadBegin = timing ? GetSystemCycle() : 0;
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            // Load the next block while the vector pipe reads this one.
            if (i + 1 < chunks) {
                SubmitCopy(input, length, i + 1, staging[(i + 1) % 2]);
            }
            if (size != aligned) {
                const uint32_t copied = (size + 15) / 16 * 16;
                if (copied < aligned) Duplicate(current[copied], uint16_t{0}, aligned - copied);
                PipeBarrier<PIPE_V>();
            }
            if (timing) timing[0] += GetSystemCycle() - loadBegin;
            bool keep = false;
            bool usePrefilter = false;
            uint32_t candidateCount = 0;
            uint32_t candidateAligned = 0;
            if (i) {
#if LIFETCHV2_ENABLE_TOPK_CUTOFF_PREFILTER
                // One stable GT compaction replaces the separate ChunkMax scan.
                // AR contains the compacted byte count and is read only after V_S.
                const uint16_t cutoff = topk_.Cutoff();
                const uint16_t vfLoop = static_cast<uint16_t>(aligned / 128);
                topkb16gather::CompactGTValueVFImpl(
                    reinterpret_cast<__ubuf__ uint16_t*>(merged[prefix].GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(current.GetPhyAddr()),
                    cutoff, vfLoop);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                const int64_t scoreBytes = GetSpr<SpecialPurposeReg::AR>();

                if (scoreBytes >= 0 && (scoreBytes % static_cast<int64_t>(sizeof(uint16_t))) == 0) {
                    candidateCount = static_cast<uint32_t>(scoreBytes / sizeof(uint16_t));
                    if (candidateCount == 0) {
                        // No current element can displace the retained History[K].
                        keep = true;
                    } else if (candidateCount <= size) {
                        candidateAligned = (candidateCount + kAlignment - 1) / kAlignment * kAlignment;
                        // No selector input reduction, or insufficient room for both
                        // compact scores and offsets: retain the original full-Chunk path.
                        if (candidateAligned < aligned &&
                            candidateAligned + candidateCount <= kChunk) {
                            auto candidateOffsets = merged[prefix + candidateAligned];
                            topkb16gather::CompactGTOffsetVFImpl(
                                reinterpret_cast<__ubuf__ uint16_t*>(candidateOffsets.GetPhyAddr()),
                                reinterpret_cast<__ubuf__ uint16_t*>(current.GetPhyAddr()),
                                cutoff, vfLoop);
                            SetFlag<HardEvent::V_S>(EVENT_ID0);
                            WaitFlag<HardEvent::V_S>(EVENT_ID0);
                            const int64_t offsetBytes = GetSpr<SpecialPurposeReg::AR>();
                            usePrefilter = (offsetBytes == scoreBytes);
                        }
                    }
                }
#else
                auto maximum = indices[kCount].ReinterpretCast<uint16_t>();
                ChunkMax(reinterpret_cast<__ubuf__ uint16_t*>(current.GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint16_t*>(maximum.GetPhyAddr()), aligned);
                SetFlag<HardEvent::V_S>(EVENT_ID0);
                WaitFlag<HardEvent::V_S>(EVENT_ID0);
                keep = maximum.GetValue(0) < topk_.Cutoff();
#endif
            }
            if (keep) {
                topk_.KeepPrevious(i, i + 1 == chunks);
            } else {
                if (i) DataCopy(merged, scores, kCount);
                if (usePrefilter) {
                    if (candidateAligned > candidateCount) {
                        Duplicate(merged[prefix + candidateCount], uint16_t{0},
                                  candidateAligned - candidateCount);
                    }
                    PipeBarrier<PIPE_V>();
                    auto candidateOffsets = merged[prefix + candidateAligned];
                    topk_.Prefilter(merged, indices, scores, candidateOffsets,
                                    prefix + candidateAligned, i, chunks,
                                    timing ? timing + 1 : nullptr);
                } else {
                    DataCopy(merged[prefix], current, aligned);
                    PipeBarrier<PIPE_V>();
                    topk_(merged, indices, scores, prefix + aligned, i, chunks,
                          timing ? timing + 1 : nullptr);
                }
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
        }
        PipeBarrier<PIPE_ALL>();
        return indices;
    }

    // Selection scratch is dead once the four ID vectors have been retained.
    __aicore__ inline AscendC::LocalTensor<uint32_t> MissBitmap() {
        return merge_.Get<uint32_t>();
    }

private:
    __aicore__ inline void SubmitCopy(AscendC::GlobalTensor<uint16_t> input, uint32_t length,
                                     uint32_t chunk, AscendC::LocalTensor<uint16_t> target) {
        using namespace AscendC;
        const uint32_t start = chunk * kChunk;
        const uint32_t remaining = length - start;
        const uint32_t size = remaining < kChunk ? remaining : kChunk;
        const DataCopyExtParams copy{1, size * uint32_t(sizeof(uint16_t)), 0, 0, 0};
        const DataCopyPadExtParams<uint16_t> pad{true, 0, 0, 0};
        DataCopyPad(target, input[start], copy, pad);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
    }
    AscendC::TBuf<AscendC::TPosition::VECCALC> merge_, indices_, scores_, scratch_, otherChunk_;
    topk::LITopk<uint16_t> topk_;
};

}  // namespace lifetchv2
