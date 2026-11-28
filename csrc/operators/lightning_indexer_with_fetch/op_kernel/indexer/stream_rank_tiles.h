// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace stream_rank {
constexpr uint32_t Tile = 128, Entries = 16, Words = 2 * Entries, Tiles = 320;
constexpr uint32_t LaneWords = Tiles * Words, Slots = Tiles * Entries;
constexpr uint32_t ScratchWords = Slots + Slots / 8;

// Each private tile stores the full seed-hit count (including overflow), then
// position/key pairs in original lane order. The first position has 8 spare high bits.
__simd_vf__ inline void Record(__ubuf__ uint16_t* keys, uint32_t stride, __ubuf__ uint16_t* masks,
                               __ubuf__ uint16_t* packet) {
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    auto first = CreateMask<uint16_t, MaskPattern::VL1>();
    uint32_t words = Words;
    auto written = UpdateMask<uint16_t>(words);
    RegTensor<int16_t> seq;
    Arange(seq, int16_t(0));
    for (uint16_t q = 0; q < 2; ++q) {
        RegTensor<uint16_t> key, pos, value, ones, high, low, header, packed, rest;
        RegTensor<uint32_t> count;
        MaskReg hit;
        LoadAlign(key, keys + q * stride);
        LoadAlign(hit, masks + q * 128);
        Squeeze<uint16_t, AscendC::MicroAPI::GatherMaskMode::NO_STORE_REG>(pos, reinterpret_cast<RegTensor<uint16_t>&>(seq), hit);
        Squeeze<uint16_t, AscendC::MicroAPI::GatherMaskMode::NO_STORE_REG>(value, key, hit);
        Duplicate<uint16_t, MaskMergeMode::ZEROING>(ones, uint16_t(1), hit);
        ReduceSum(count, ones, all);
        Duplicate(low, uint16_t(127));
        And(pos, pos, low, all);
        ShiftLefts(high, reinterpret_cast<RegTensor<uint16_t>&>(count), int16_t(8), first);
        Or(header, pos, high, first);
        Select(pos, header, pos, first);
        Interleave(packed, rest, pos, value);
        StoreAlign(packet + q * LaneWords, packed, written);
    }
}

__simd_vf__ inline void CheckPair(__ubuf__ uint16_t* packet, uint32_t tiles, uint32_t validPair,
                                  uint32_t abcBegins, uint32_t abcEnds, __ubuf__ uint32_t* result) {
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> seq;
    RegTensor<uint16_t> offsets, starts, lo, hi, valid, counts, flags, spills;
    RegTensor<uint32_t> total;
    MaskReg overflow, live, before, after;
    Arange(seq, int16_t(0));
    Muls(offsets, reinterpret_cast<RegTensor<uint16_t>&>(seq), uint16_t(Words), all);
    Muls(starts, reinterpret_cast<RegTensor<uint16_t>&>(seq), uint16_t(Tile), all);
    Duplicate(spills, uint16_t(0));
    for (uint16_t q = 0; q < 2; ++q) {
        Duplicate(valid, uint16_t(validPair >> (q*16)));
        for (uint16_t t = 0; t < tiles; t += 128) {
            uint32_t n = tiles - t;
            auto active = UpdateMask<uint16_t>(n);
            Gather(counts, packet + q * LaneWords + t * Words, offsets, active);
            ShiftRights(counts, counts, int16_t(8), active);
            CompareScalar<uint16_t, CMPMODE::GT>(overflow, counts, uint16_t(Entries), active);
            // A fully seeded or post-causal tile contributes nothing, even
            // when its count exceeds the packet. A partial tile must not use that exemption.
            Adds(lo, starts, uint16_t(t*Tile), active);
            Adds(hi, lo, uint16_t(Tile), active);
            Min(hi, hi, valid, active);
            Compare<uint16_t, CMPMODE::LT>(live, lo, valid, active);
            CompareScalar<uint16_t, CMPMODE::LT>(before, lo, uint16_t(abcBegins >> (q*16)), active);
            CompareScalar<uint16_t, CMPMODE::GT>(after, hi, uint16_t(abcEnds >> (q*16)), active);
            MaskOr(before,before,after,active);
            MaskAnd(overflow,overflow,live,active);
            MaskAnd(overflow,overflow,before,active);
            Duplicate<uint16_t, MaskMergeMode::ZEROING>(flags, uint16_t(1), overflow);
            Or(spills, spills, flags, all);
        }
    }
    ReduceSum(total, spills, all);
    auto one = CreateMask<uint32_t, MaskPattern::VL1>();
    StoreAlign(result, total, one);
}

// Keep exactly the ordinary seed-mask AND strict-current-cut candidates.
// Both streams are compacted in (tile, position) order, including BF16 ties.
__simd_vf__ inline void Unpack(__ubuf__ uint16_t* packet, uint32_t tiles, uint16_t valid,
        uint16_t abcBegin, uint16_t abcEnd, uint16_t cutoff, __ubuf__ uint16_t* keys,
        __ubuf__ uint16_t* ids, __ubuf__ uint16_t* scratch, __ubuf__ uint32_t* result) {
    using namespace AscendC::MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> seq;
    RegTensor<uint16_t> src, first, tileBase, slot, mask, pos, key, count, ones, sum, packed;
    RegTensor<uint32_t> total;
    MaskReg take, pred, before, after;
    Arange(seq, int16_t(0));
    auto& ix = reinterpret_cast<RegTensor<uint16_t>&>(seq);
    Duplicate(mask, uint16_t(15));
    And(slot, ix, mask, all);
    Sub(first, ix, slot, all);
    ShiftLefts(tileBase, first, int16_t(3), all);
    ShiftLefts(first, first, int16_t(1), all);
    ShiftLefts(src, ix, int16_t(1), all);
    Duplicate(mask, uint16_t(127));
    Duplicate(sum, uint16_t(0));
    UnalignRegForStore keyStore, idStore;
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t t = 0; t < tiles; t += 8) {
        uint32_t n = (tiles - t) * Entries;
        auto active = UpdateMask<uint16_t>(n);
        auto p = packet + t * Words;
        Gather(count, p, first, active);
        ShiftRights(count, count, int16_t(8), active);
        Gather(pos, p, src, active);
        Gather(key, p + 1, src, active);
        And(pos, pos, mask, all);
        Add(pos, pos, tileBase, all);
        Adds(pos, pos, uint16_t(t * Tile), all);
        Compare<uint16_t, CMPMODE::LT>(take, slot, count, active);
        CompareScalar<uint16_t, CMPMODE::GT>(pred, key, cutoff, active);
        MaskAnd(take, take, pred, active);
        CompareScalar<uint16_t, CMPMODE::LT>(pred, pos, valid, active);
        MaskAnd(take, take, pred, active);
        CompareScalar<uint16_t, CMPMODE::LT>(before, pos, abcBegin, active);
        CompareScalar<uint16_t, CMPMODE::GE>(after, pos, abcEnd, active);
        MaskOr(pred, before, after, active);
        MaskAnd(take, take, pred, active);
        Duplicate<uint16_t, MaskMergeMode::ZEROING>(ones, uint16_t(1), take);
        Add(sum, sum, ones, all);
        Squeeze<uint16_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(packed, key, take);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(keys, packed, keyStore);
        StoreAlign(scratch + t * Entries, pos, all);
        StoreAlign(scratch + Slots + t * Entries / 8, take);
    }
    StoreUnAlignPost(keys, keyStore);
    LocalMemBar<MemType::VEC_STORE, MemType::VEC_LOAD>();
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t t = 0; t < tiles; t += 8) {
        LoadAlign(pos, scratch + t * Entries);
        LoadAlign(take, scratch + Slots + t * Entries / 8);
        Squeeze<uint16_t, AscendC::MicroAPI::GatherMaskMode::STORE_REG>(packed, pos, take);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(ids, packed, idStore);
    }
    StoreUnAlignPost(ids, idStore);
    ReduceSum(total, sum, all);
    auto one = CreateMask<uint32_t, MaskPattern::VL1>();
    StoreAlign(result, total, one);
}
} // namespace stream_rank
