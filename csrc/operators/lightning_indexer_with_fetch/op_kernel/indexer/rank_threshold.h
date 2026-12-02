// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace kvip_prefetch_rank {
using namespace AscendC;
using namespace AscendC::MicroAPI;

// Histograms(ACCUMULATE) produces the cumulative count at each byte value.
// ReduceMin/Max only promise the first lane; explicitly broadcast that lane
// before another vector operation consumes the selected bin or its count.
__simd_callee__ inline void FirstCdfBin(RegTensor<uint16_t>& result,
    RegTensor<uint16_t>& lower, RegTensor<uint16_t>& upper,
    RegTensor<uint16_t>& rank) {
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> sequence;
    Arange(sequence, int16_t(0));
    auto& index = reinterpret_cast<RegTensor<uint16_t>&>(sequence);
    RegTensor<uint16_t> upperIndex, absent, left, right, reduced;
    Adds(upperIndex, index, uint16_t(128), all);
    Duplicate(absent, uint16_t(0xffff));
    MaskReg selected;
    Compare<uint16_t, CMPMODE::GE>(selected, lower, rank, all);
    Select(left, index, absent, selected);
    Compare<uint16_t, CMPMODE::GE>(selected, upper, rank, all);
    Select(right, upperIndex, absent, selected);
    Min(left, left, right, all);
    ReduceMin(reduced, left, all);
    Duplicate<uint16_t, HighLowPart::LOWEST>(result, reduced, all);
}

__simd_callee__ inline void CountBelowBin(RegTensor<uint16_t>& result,
    RegTensor<uint16_t>& lower, RegTensor<uint16_t>& upper,
    RegTensor<uint16_t>& bin) {
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> sequence;
    Arange(sequence, int16_t(0));
    auto& index = reinterpret_cast<RegTensor<uint16_t>&>(sequence);
    RegTensor<uint16_t> upperIndex, zero, left, right, reduced;
    Adds(upperIndex, index, uint16_t(128), all);
    Duplicate(zero, uint16_t(0));
    MaskReg before;
    Compare<uint16_t, CMPMODE::LT>(before, index, bin, all);
    Select(left, lower, zero, before);
    Compare<uint16_t, CMPMODE::LT>(before, upperIndex, bin, all);
    Select(right, upper, zero, before);
    Max(left, left, right, all);
    ReduceMax(reduced, left, all);
    Duplicate<uint16_t, HighLowPart::LOWEST>(result, reduced, all);
}

// Exact unsigned-u16 Kth key, using the same two cumulative histograms as
// the ordinary four-VF selector. The caller limits the aligned input to
// 18432 values, so every cumulative count and residual rank fits in u16.
// Input scores are read-only; only the original 256-byte threshold bank is
// written. No histogram, bin list or intermediate rank is written to UB.
__simd_vf__ inline void RegisterThreshold(__ubuf__ uint16_t* input,
    __ubuf__ uint16_t* output, uint16_t loops, uint16_t bottomK) {
    auto all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    auto all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint16_t> lower, upper, lowBytes, highBytes;
    Duplicate(lower, uint16_t(0));
    Duplicate(upper, uint16_t(0));
    for (uint16_t tile = 0; tile < loops; ++tile) {
        LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B8>(lowBytes, highBytes, input + tile * 256);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(
            lower, reinterpret_cast<RegTensor<uint8_t>&>(highBytes), all8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(
            upper, reinterpret_cast<RegTensor<uint8_t>&>(highBytes), all8);
    }
    RegTensor<uint16_t> rank, high, previous, highBroadcast;
    Duplicate(rank, bottomK);
    FirstCdfBin(high, lower, upper, rank);
    CountBelowBin(previous, lower, upper, high);
    Sub(rank, rank, previous, all16);
    // Each u16 contains two copies of the byte, not alternating high/zero.
    Muls(highBroadcast, high, uint16_t(257), all16);
    Duplicate(lower, uint16_t(0));
    Duplicate(upper, uint16_t(0));
    for (uint16_t tile = 0; tile < loops; ++tile) {
        LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B8>(lowBytes, highBytes, input + tile * 256);
        MaskReg selected;
        Compare<uint8_t, CMPMODE::EQ>(selected,
            reinterpret_cast<RegTensor<uint8_t>&>(highBytes),
            reinterpret_cast<RegTensor<uint8_t>&>(highBroadcast), all8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(
            lower, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(
            upper, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
    }
    RegTensor<uint16_t> low, key;
    FirstCdfBin(low, lower, upper, rank);
    Muls(key, high, uint16_t(256), all16);
    Add(key, key, low, all16);
    StoreAlign(output, key, all16);
}
__simd_vf__ inline void RegisterThresholdPair(__ubuf__ uint16_t* input,
    __ubuf__ uint16_t* output, uint16_t loops, uint16_t bottomK, uint16_t secondK) {
    auto all16 = CreateMask<uint16_t, MaskPattern::ALL>();
    auto all8 = CreateMask<uint8_t, MaskPattern::ALL>();
    RegTensor<uint16_t> lower, upper, lowBytes, highBytes;
    Duplicate(lower, uint16_t(0));
    Duplicate(upper, uint16_t(0));
    for (uint16_t tile = 0; tile < loops; ++tile) {
        LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B8>(lowBytes, highBytes, input + tile * 256);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(
            lower, reinterpret_cast<RegTensor<uint8_t>&>(highBytes), all8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(
            upper, reinterpret_cast<RegTensor<uint8_t>&>(highBytes), all8);
    }
    RegTensor<uint16_t> rank, secondRank, high, secondHigh, previous;
    RegTensor<uint16_t> highBroadcast, secondBroadcast;
    Duplicate(rank, bottomK);
    Duplicate(secondRank, secondK);
    FirstCdfBin(high, lower, upper, rank);
    FirstCdfBin(secondHigh, lower, upper, secondRank);
    CountBelowBin(previous, lower, upper, high);
    Sub(rank, rank, previous, all16);
    CountBelowBin(previous, lower, upper, secondHigh);
    Sub(secondRank, secondRank, previous, all16);
    Muls(highBroadcast, high, uint16_t(257), all16);
    Muls(secondBroadcast, secondHigh, uint16_t(257), all16);
    RegTensor<uint16_t> secondLower, secondUpper;
    Duplicate(secondLower, uint16_t(0));
    Duplicate(secondUpper, uint16_t(0));
    Duplicate(lower, uint16_t(0));
    Duplicate(upper, uint16_t(0));
    for (uint16_t tile = 0; tile < loops; ++tile) {
        LoadAlign<uint16_t, LoadDist::DIST_DINTLV_B8>(lowBytes, highBytes, input + tile * 256);
        MaskReg selected;
        Compare<uint8_t, CMPMODE::EQ>(selected,
            reinterpret_cast<RegTensor<uint8_t>&>(highBytes),
            reinterpret_cast<RegTensor<uint8_t>&>(highBroadcast), all8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(
            lower, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(
            upper, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
        Compare<uint8_t, CMPMODE::EQ>(selected,
            reinterpret_cast<RegTensor<uint8_t>&>(highBytes),
            reinterpret_cast<RegTensor<uint8_t>&>(secondBroadcast), all8);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN0, HistogramsType::ACCUMULATE>(
            secondLower, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
        Histograms<uint8_t, uint16_t, HistogramsBinType::BIN1, HistogramsType::ACCUMULATE>(
            secondUpper, reinterpret_cast<RegTensor<uint8_t>&>(lowBytes), selected);
    }
    RegTensor<uint16_t> low, key;
    FirstCdfBin(low, lower, upper, rank);
    Muls(key, high, uint16_t(256), all16);
    Add(key, key, low, all16);
    StoreAlign(output, key, all16);
    FirstCdfBin(low, secondLower, secondUpper, secondRank);
    Muls(key, secondHigh, uint16_t(256), all16);
    Add(key, key, low, all16);
    StoreAlign(output + 128, key, all16);
}
} // namespace kvip_prefetch_rank
