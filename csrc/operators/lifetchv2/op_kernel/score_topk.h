#pragma once

#include "arch35/vf/quant_lightning_indexer_topk.h"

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
    static constexpr uint32_t kMaxResident = 65536;

    __aicore__ inline void Init(AscendC::TPipe& pipe) {
        using namespace AscendC;
        topk_.Init(kCount, kChunk);
        pipe.InitBuffer(merge_, (kCount + kChunk) * sizeof(uint16_t));
        pipe.InitBuffer(indices_, (kCount + 64) * sizeof(uint32_t));
        pipe.InitBuffer(scores_, kCount * sizeof(uint16_t));
        pipe.InitBuffer(scratch_, topk_.GetSharedTmpBufferSize());
        auto storage = scratch_.Get<uint32_t>();
        auto indices = indices_.Get<uint32_t>();
        topk_.InitBuffers(storage, indices);
    }

    __aicore__ inline AscendC::LocalTensor<uint32_t> Select(
        AscendC::GlobalTensor<uint16_t> input, uint32_t length, uint64_t* timing = nullptr) {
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
        for (uint32_t i = 0; i < chunks; ++i) {
            const uint32_t start = i * kChunk;
            const uint32_t remaining = length - start;
            const uint32_t size = remaining < kChunk ? remaining : kChunk;
            const uint32_t prefix = i ? kCount : 0;
            const uint32_t aligned = (size + kAlignment - 1) / kAlignment * kAlignment;
            const uint64_t loadBegin = timing ? GetSystemCycle() : 0;
            if (i) {
                DataCopy(merged, scores, kCount);
            }
            if (size != aligned) {
                const uint32_t last = size / kAlignment * kAlignment;
                Duplicate(merged[prefix + last], uint16_t{0}, aligned - last);
            }
            SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
            const DataCopyExtParams copy{1, size * uint32_t(sizeof(uint16_t)), 0, 0, 0};
            const DataCopyPadExtParams<uint16_t> pad{true, 0, 0, 0};
            DataCopyPad(merged[prefix], input[start], copy, pad);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
            if (timing) {
                PipeBarrier<PIPE_ALL>();
                timing[0] += GetSystemCycle() - loadBegin;
            }
            if (i) {
                auto maximum = indices[kCount].ReinterpretCast<uint16_t>();
                ChunkMax(reinterpret_cast<__ubuf__ uint16_t*>(merged[prefix].GetPhyAddr()),
                         reinterpret_cast<__ubuf__ uint16_t*>(maximum.GetPhyAddr()), aligned);
                PipeBarrier<PIPE_ALL>();
                // Strict comparison retains the native selection order for ties.
                if (maximum.GetValue(0) < topk_.Cutoff()) {
                    topk_.KeepPrevious(i, i + 1 == chunks);
                    continue;
                }
            }
            topk_(merged, indices, scores, prefix + aligned, i, chunks, timing ? timing + 1 : nullptr);
        }
        PipeBarrier<PIPE_ALL>();
        return indices;
    }

    // Selection scratch is dead once the four ID vectors have been retained.
    __aicore__ inline AscendC::LocalTensor<uint32_t> MissBitmap() {
        return merge_.Get<uint32_t>();
    }

    __aicore__ inline AscendC::LocalTensor<uint16_t> HitTags() {
        return scratch_.Get<uint16_t>();
    }


private:
    AscendC::TBuf<AscendC::TPosition::VECCALC> merge_, indices_, scores_, scratch_;
    topk::LITopk<uint16_t> topk_;
};

}  // namespace lifetchv2
