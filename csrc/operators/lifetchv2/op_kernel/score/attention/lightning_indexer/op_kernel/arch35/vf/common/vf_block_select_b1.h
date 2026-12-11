#pragma once

// Included only for the opt-in LIFetchV2 B16 selector. One AR writer at a
// time. A local index fits in 15 bits even with the retained history prefix.
namespace topkb16gather {
constexpr uint16_t kB1Tag = 0x8000;
constexpr uint32_t kB1Capacity = 4096;
constexpr uint32_t kB1Width = 128;

__simd_vf__ inline void PackB1Candidates(__ubuf__ uint16_t *packed, __ubuf__ uint16_t *scores,
                                        __ubuf__ uint32_t *cutoff, uint16_t loops)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint32_t> kth;
    Reg::LoadAlign<uint32_t, Reg::LoadDist::DIST_BRC_B16>(kth, cutoff);
    auto &threshold = (Reg::RegTensor<uint16_t> &)kth;
    Reg::RegTensor<uint16_t> values, zero, tag, flags, tagged, squeezed;
    Reg::RegTensor<int16_t> indices;
    Reg::MaskReg keep, equal;
    Reg::Duplicate(zero, uint16_t{0});
    Reg::Duplicate(tag, kB1Tag);
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore store;
    for (uint16_t i = 0; i < loops; ++i) {
        Reg::Arange(indices, i * kB1Width);
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_NORM>(values, scores + i * kB1Width);
        Reg::Compare<uint16_t, CMPMODE::GE>(keep, values, threshold, all);
        Reg::Compare<uint16_t, CMPMODE::EQ>(equal, values, threshold, all);
        Reg::Select(flags, tag, zero, equal);
        Reg::Add(tagged, (Reg::RegTensor<uint16_t> &)indices, flags, all);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(squeezed, tagged, keep);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(packed, squeezed, store);
    }
    Reg::StoreUnAlignPost(packed, store);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

// Only the short list is read twice. Keep one stream open across the two
// passes so a partial final GT vector is followed immediately by the first EQ.
__simd_vf__ inline void PartitionB1Candidates(__ubuf__ uint16_t *out, __ubuf__ uint16_t *packed,
                                             uint32_t count, uint16_t loops)
{
    auto all = Reg::CreateMask<uint16_t, Reg::MaskPattern::ALL>();
    Reg::RegTensor<uint16_t> tagged, tag, indexMask, indices, squeezed;
    Reg::MaskReg take;
    Reg::Duplicate(tag, kB1Tag);
    Reg::Duplicate(indexMask, uint16_t{0x7fff});
    Reg::ClearSpr<AscendC::SpecialPurposeReg::AR>();
    Reg::UnalignRegForStore store;
    uint32_t remaining = count;
    for (uint16_t i = 0; i < loops; ++i) {
        auto valid = Reg::UpdateMask<uint16_t>(remaining);
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_NORM>(tagged, packed + i * kB1Width);
        Reg::Compare<uint16_t, CMPMODE::LT>(take, tagged, tag, valid);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(squeezed, tagged, take);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(out, squeezed, store);
    }
    remaining = count;
    for (uint16_t i = 0; i < loops; ++i) {
        auto valid = Reg::UpdateMask<uint16_t>(remaining);
        Reg::LoadAlign<uint16_t, Reg::LoadDist::DIST_NORM>(tagged, packed + i * kB1Width);
        Reg::Compare<uint16_t, CMPMODE::GE>(take, tagged, tag, valid);
        Reg::And(indices, tagged, indexMask, all);
        Reg::Squeeze<uint16_t, Reg::GatherMaskMode::STORE_REG>(squeezed, indices, take);
        Reg::StoreUnAlign<uint16_t, Reg::PostLiteral::POST_MODE_UPDATE>(out, squeezed, store);
    }
    Reg::StoreUnAlignPost(out, store);
    Reg::LocalMemBar<Reg::MemType::VEC_STORE, Reg::MemType::VEC_LOAD>();
}

__aicore__ inline bool TryBlockSelectB1(__ubuf__ uint16_t *tmp, __ubuf__ uint16_t *scores,
                                        __ubuf__ uint32_t *cutoff, uint32_t topK, uint32_t length)
{
    using namespace AscendC;
    // tmp has at least length entries. The first pass may write ALL of them.
    // Once M <= 4096 is known, [0,M) and [4096,4096+M) cannot overlap.
    if (topK != 2048 || length < 2 * kB1Capacity || length > 18432 || length % 256 != 0) {
        return false;
    }
    PackB1Candidates(tmp, scores, cutoff, static_cast<uint16_t>(length / kB1Width));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const int64_t bytes = GetSpr<SpecialPurposeReg::AR>();
    if (bytes < 2 * static_cast<int64_t>(topK) || bytes > 2 * static_cast<int64_t>(kB1Capacity) ||
        bytes % 2 != 0) {
        return false;
    }
    const uint32_t count = static_cast<uint32_t>(bytes / 2);
    PartitionB1Candidates(tmp + kB1Capacity, tmp, count,
                          static_cast<uint16_t>((count + kB1Width - 1) / kB1Width));
    return true;
}
} // namespace topkb16gather
