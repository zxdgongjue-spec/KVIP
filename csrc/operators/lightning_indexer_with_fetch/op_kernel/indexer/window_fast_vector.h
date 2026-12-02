#pragma once
// Native LI bitmap layout; preserve exact candidates and the existing TopK primitive.
namespace lifetch_incremental {
// Both rank implementations round the input to 256. Clear only that tail.
__simd_vf__ inline void ClearMergePadding(__ubuf__ uint16_t* scores, uint32_t count) {
    using namespace MicroAPI;
    auto all = CreateMask<uint16_t, MaskPattern::ALL>();
    RegTensor<int16_t> lanes;
    RegTensor<uint16_t> zeros;
    MaskReg tail;
    Arange(lanes, int16_t(0));
    Duplicate(zeros, uint16_t(0));
    CompareScalar<int16_t, CMPMODE::GE>(tail, lanes, int16_t(count % 128), all);
    const uint32_t begin = count / 128 * 128;
    StoreAlign(scores + begin, zeros, tail);
    if (count % 256 < 128) StoreAlign(scores + begin + 128, zeros, all);
}
// Sparse masks often contain one selected score per word. Gather the score
// directly from each selected position, falling back if any word has more.
__simd_vf__ inline void PackSingletonWords(__ubuf__ uint32_t* raw,
    __ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* pairs,
    __ubuf__ uint32_t* status, uint32_t n, uint32_t base, uint16_t cutoff) {
    using namespace MicroAPI;
    constexpr static CastTrait toFloat{RegLayout::UNKNOWN, SatMode::UNKNOWN,
        MaskMergeMode::ZEROING, RoundMode::CAST_RINT};
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    auto oneLane = CreateMask<uint32_t, MaskPattern::VL1>();
    RegTensor<uint32_t> bits, value, mask, minus, multiple, sum, tmp, pos, offset, score, shift;
    RegTensor<int32_t> seq;
    RegTensor<float> power;
    MaskReg active, nonzero, selected, larger;
    UnalignRegForStore store;
    Arange(seq, int32_t(0));
    Muls(offset, reinterpret_cast<RegTensor<uint32_t>&>(seq), uint32_t(16), full);
    Duplicate(mask, uint32_t(0x55555555));
    Duplicate(multiple, uint32_t(0));
    Duplicate(sum, uint32_t(0));
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint32_t word=0;word<n/16;word+=64) {
        uint32_t left = n/16-word;
        active=UpdateMask<uint32_t>(left);
        LoadAlign(value,bitmap+word);
        And(bits,value,mask,active);
        Adds(minus,bits,UINT32_MAX,full);
        And(tmp,bits,minus,full); Or(multiple,multiple,tmp,full);
        CompareScalar<uint32_t,CMPMODE::NE>(nonzero,bits,uint32_t(0),active);
        Cast<float,int32_t,toFloat>(power,reinterpret_cast<RegTensor<int32_t>&>(bits),nonzero);
        ShiftRights(pos,reinterpret_cast<RegTensor<uint32_t>&>(power),int16_t(23),full);
        Adds(pos,pos,uint32_t(0-127),full);
        ShiftRights(pos,pos,int16_t(1),full);
        Add(pos,offset,pos,full); Adds(pos,pos,word*16,full);
        ShiftRights(tmp,pos,int16_t(1),full);
        Gather(score,raw,tmp,nonzero);
        Duplicate(shift,uint32_t(1)); And(shift,pos,shift,full);
        ShiftLefts(shift,shift,int16_t(4),full);
        ShiftRight(score,score,reinterpret_cast<RegTensor<int32_t>&>(shift),full);
        Duplicate(value,uint32_t(65535)); And(score,score,value,full);
        CompareScalar<uint32_t,CMPMODE::GT>(larger,score,uint32_t(cutoff),full);
        MaskAnd(selected,larger,nonzero,full);
        Duplicate<uint32_t,MaskMergeMode::ZEROING>(value,uint32_t(1),selected);Add(sum,sum,value,full);
        Adds(pos,pos,base,full); ShiftLefts(pos,pos,int16_t(16),full); Or(score,score,pos,full);
        Squeeze<uint32_t, MicroAPI::GatherMaskMode::STORE_REG>(tmp,score,selected);
        StoreUnAlign<uint32_t,PostLiteral::POST_MODE_UPDATE>(pairs,tmp,store);
    }
    StoreUnAlignPost(pairs,store);
    ReduceSum(tmp,sum,full);StoreAlign(status,tmp,oneLane);
    ReduceMax(tmp,multiple,full);StoreAlign(status+8,tmp,oneLane);
}
__simd_vf__ inline void UnpackSingletonScores(__ubuf__ uint32_t* pairs,
    __ubuf__ uint16_t* scores, __ubuf__ uint16_t* ids, uint32_t count) {
    using namespace MicroAPI;
    auto full=CreateMask<uint32_t,MaskPattern::ALL>();
    RegTensor<uint32_t> values, lower, mask;
    Duplicate(mask,uint32_t(65535));
    // Deinterleave each packed score/ID pair. The final store is masked by
    // the number of selected positions, even when it ends inside a vector.
    for (uint32_t i=0;i<count;i+=64) {
        uint32_t left=count-i;
        auto valid=UpdateMask<uint32_t>(left);
        LoadAlign(values,pairs+i);
        And(lower,values,mask,full);
        ShiftRights(values,values,int16_t(16),full);
        StoreAlign<uint32_t,StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint32_t*>(scores+i),lower,valid);
        StoreAlign<uint32_t,StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint32_t*>(ids+i),values,valid);
    }
}

// Count set score lanes, using the low bit of each native 2-bit mask lane.
__simd_vf__ inline void CountWindowMask(__ubuf__ uint32_t* bitmap, __ubuf__ uint32_t* count, uint32_t n) {
    using namespace MicroAPI;
    auto full = CreateMask<uint32_t, MaskPattern::ALL>();
    auto one = CreateMask<uint32_t, MaskPattern::VL1>();
    RegTensor<uint32_t> value, bits, tmp, mask, sum;
    Duplicate(sum, uint32_t(0));
    for (uint16_t i = 0; i < n / 16; i += 64) {
        uint32_t left = n / 16 - i; auto valid = UpdateMask<uint32_t>(left);
        LoadAlign(value, bitmap + i);
        Duplicate(mask, uint32_t(0x55555555));
        And(bits, value, mask, full);
        ShiftRights(tmp, bits, int16_t(2), full);
        Duplicate(mask, uint32_t(0x11111111));
        And(bits, bits, mask, full);
        And(tmp, tmp, mask, full);
        Add(bits, bits, tmp, full);
        ShiftRights(tmp, bits, int16_t(4), full);
        Add(bits, bits, tmp, full);
        Duplicate(mask, uint32_t(0x0f0f0f0f));
        And(bits, bits, mask, full);
        Muls(bits, bits, uint32_t(0x01010101), full);
        ShiftRights(bits, bits, int16_t(24), full);
        Duplicate(tmp, uint32_t(0));
        Select(bits, bits, tmp, valid);
        Add(sum, sum, bits, full);
    }
    ReduceSum(tmp, sum, full);
    StoreAlign(count, tmp, one);
}

__simd_vf__ inline void CompactWindowMask(__ubuf__ uint16_t* raw, __ubuf__ uint16_t* bitmap,
    __ubuf__ uint16_t* packed, __ubuf__ uint16_t* mapping, __ubuf__ uint32_t* count,
    uint32_t n, uint16_t base, uint16_t cutoff) {
    using namespace MicroAPI;
    auto full = CreateMask<uint16_t, MaskPattern::ALL>();
    auto one = CreateMask<uint32_t, MaskPattern::VL1>();
    RegTensor<uint16_t> values, selectedValues, selectedIds, ones, sum;
    RegTensor<int16_t> ids;
    MaskReg selected, above;
    UnalignRegForStore scoreStore, idStore;
    Duplicate(sum, uint16_t(0));
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t i = 0; i < n; i += 128) {
        LoadAlign(selected, bitmap + i / 8);
        LoadAlign(values, raw + i);
        CompareScalar<uint16_t, CMPMODE::GT>(above, values, cutoff, full);
        MaskAnd(selected, selected, above, full);
        Duplicate<uint16_t, MaskMergeMode::ZEROING>(ones, uint16_t(1), selected);
        Add(sum, sum, ones, full);
        Squeeze<uint16_t, MicroAPI::GatherMaskMode::STORE_REG>(selectedValues, values, selected);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(packed, selectedValues, scoreStore);
        StoreAlign(bitmap + i / 8, selected);
    }
    StoreUnAlignPost(packed, scoreStore);
    LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
    ClearSpr<SpecialPurposeReg::AR>();
    for (uint16_t i = 0; i < n; i += 128) {
        LoadAlign(selected, bitmap + i / 8);
        Arange(ids, int16_t(base+i));
        Squeeze<uint16_t, MicroAPI::GatherMaskMode::STORE_REG>(selectedIds,
            reinterpret_cast<RegTensor<uint16_t>&>(ids), selected);
        StoreUnAlign<uint16_t, PostLiteral::POST_MODE_UPDATE>(mapping, selectedIds, idStore);
    }
    StoreUnAlignPost(mapping, idStore);
    RegTensor<uint32_t> total;
    ReduceSum(total, sum, full);
    StoreAlign(count, total, one);
}

__simd_vf__ inline void MarkNonemptyTiles(__ubuf__ uint16_t* bitmap,__ubuf__ uint16_t* flags,uint32_t n){
 using namespace MicroAPI;auto all=CreateMask<uint32_t,MaskPattern::ALL>();RegTensor<int32_t> seq;RegTensor<uint32_t> offsets,part,bits,value;MaskReg nonempty,valid;
 Arange(seq,int32_t(0));Muls(offsets,reinterpret_cast<RegTensor<uint32_t>&>(seq),uint32_t(8),all);
 for(uint16_t t=0;t<128;t+=64){
  Duplicate(bits,uint32_t(0));
  Adds(value,reinterpret_cast<RegTensor<uint32_t>&>(seq),uint32_t(t),all);
  CompareScalar<uint32_t,CMPMODE::LT>(valid,value,n/128,all);
  for(uint16_t j=0;j<8;++j){Gather(part,reinterpret_cast<__ubuf__ uint32_t*>(bitmap)+t*8+j,offsets,valid);Or(bits,bits,part,all);}
  Duplicate(value,uint32_t(0x55555555));And(bits,bits,value,all);CompareScalar<uint32_t,CMPMODE::NE>(nonempty,bits,uint32_t(0),all);
  MaskAnd(nonempty,nonempty,valid,all);
  Duplicate<uint32_t,MaskMergeMode::ZEROING>(value,uint32_t(128),nonempty);
  StoreAlign<uint32_t,StoreDist::DIST_PACK_B32>(reinterpret_cast<__ubuf__ uint32_t*>(flags+t),value,all);
 }
}
__simd_vf__ inline void PackTileList(__ubuf__ uint16_t* flags,__ubuf__ uint32_t* counts){
 using namespace MicroAPI;auto all=CreateMask<uint16_t,MaskPattern::ALL>();auto one=CreateMask<uint32_t,MaskPattern::VL1>();
 RegTensor<uint16_t> f,ones,packed;RegTensor<int16_t> ids;RegTensor<uint32_t> total;MaskReg selected;UnalignRegForStore store;
 LoadAlign(f,flags);ReduceSum(total,f,all);StoreAlign(counts,total,one);
 CompareScalar<uint16_t,CMPMODE::GT>(selected,f,uint16_t(0),all);
 Duplicate<uint16_t,MaskMergeMode::ZEROING>(ones,uint16_t(1),selected);ReduceSum(total,ones,all);StoreAlign(counts+8,total,one);
 Arange(ids,int16_t(0));ClearSpr<SpecialPurposeReg::AR>();
 Squeeze<uint16_t,MicroAPI::GatherMaskMode::STORE_REG>(packed,reinterpret_cast<RegTensor<uint16_t>&>(ids),selected);
 StoreUnAlign<uint16_t,PostLiteral::POST_MODE_UPDATE>(flags,packed,store);StoreUnAlignPost(flags,store);
}
__simd_vf__ inline void CompactSparseTiles(__ubuf__ uint16_t* raw,__ubuf__ uint16_t* bitmap,__ubuf__ uint16_t* tiles,
 __ubuf__ uint16_t* packed,__ubuf__ uint16_t* mapping,__ubuf__ uint32_t* counts,uint32_t blocks,uint16_t base,uint16_t cutoff){
 using namespace MicroAPI;auto all=CreateMask<uint16_t,MaskPattern::ALL>();auto one=CreateMask<uint32_t,MaskPattern::VL1>();
 RegTensor<uint16_t> values,sv,si,ones,sum;RegTensor<int16_t> ids;RegTensor<uint32_t> total;
 MaskReg selected,above;UnalignRegForStore scoreStore,idStore;Duplicate(sum,uint16_t(0));ClearSpr<SpecialPurposeReg::AR>();
 for(uint16_t k=0;k<blocks;++k){uint16_t i=tiles[k]*128;
  LoadAlign(selected,bitmap+i/8);LoadAlign(values,raw+i);CompareScalar<uint16_t,CMPMODE::GT>(above,values,cutoff,all);MaskAnd(selected,selected,above,all);
  Duplicate<uint16_t,MaskMergeMode::ZEROING>(ones,uint16_t(1),selected);Add(sum,sum,ones,all);Arange(ids,int16_t(base+i));
  Squeeze<uint16_t,MicroAPI::GatherMaskMode::STORE_REG>(sv,values,selected);StoreUnAlign<uint16_t,PostLiteral::POST_MODE_UPDATE>(packed,sv,scoreStore);
  StoreAlign(bitmap+i/8,selected);
 }
 StoreUnAlignPost(packed,scoreStore);ReduceSum(total,sum,all);StoreAlign(counts,total,one);
 // Both streams must consume the same refined cutoff mask.
 LocalMemBar<MemType::VEC_STORE,MemType::VEC_LOAD>();
 ClearSpr<SpecialPurposeReg::AR>();
 for(uint16_t k=0;k<blocks;++k){uint16_t i=tiles[k]*128;LoadAlign(selected,bitmap+i/8);Arange(ids,int16_t(base+i));
  Squeeze<uint16_t,MicroAPI::GatherMaskMode::STORE_REG>(si,reinterpret_cast<RegTensor<uint16_t>&>(ids),selected);StoreUnAlign<uint16_t,PostLiteral::POST_MODE_UPDATE>(mapping,si,idStore);}
 StoreUnAlignPost(mapping,idStore);
}
}
namespace lifetch_incremental {
__simd_vf__ inline void BuildAddedMap(__ubuf__ uint16_t* added,__ubuf__ uint32_t* table,uint32_t n,uint32_t base){
 using namespace MicroAPI;auto all=CreateMask<uint32_t,MaskPattern::ALL>();RegTensor<uint16_t> v;RegTensor<uint32_t> out;
 for(uint16_t i=0;i<n;i+=64){LoadAlign<uint16_t,LoadDist::DIST_UNPACK_B16>(v,added+i);Adds(out,reinterpret_cast<RegTensor<uint32_t>&>(v),base,all);StoreAlign(table+i,out,all);}
}
__simd_vf__ inline void MapAndExport(__ubuf__ uint32_t* selected,__ubuf__ uint32_t* table,__ubuf__ uint16_t* scores,__ubuf__ uint32_t* cold,__ubuf__ uint32_t* stats,uint32_t resident,uint32_t valid,bool exportCold=true){
 using namespace MicroAPI;auto all=CreateMask<uint32_t,MaskPattern::ALL>();auto one=CreateMask<uint32_t,MaskPattern::VL1>();
 RegTensor<uint32_t> ids,mapped,minimum,values,total,packed,ones,sum;RegTensor<uint16_t> score;MaskReg isCold,bounded,take;UnalignRegForStore store;
 Duplicate(minimum,uint32_t(65535));Duplicate(sum,uint32_t(0));ClearSpr<SpecialPurposeReg::AR>();
 for(uint16_t i=0;i<2048;i+=64){LoadAlign(ids,selected+i);Gather(mapped,table,ids,all);StoreAlign(selected+i,mapped,all);
  LoadAlign<uint16_t,LoadDist::DIST_UNPACK_B16>(score,scores+i);Min(minimum,minimum,reinterpret_cast<RegTensor<uint32_t>&>(score),all);
  if(exportCold) {
  CompareScalar<uint32_t,CMPMODE::GE>(isCold,mapped,resident,all);CompareScalar<uint32_t,CMPMODE::LT>(bounded,mapped,valid,all);MaskAnd(take,isCold,bounded,all);
  Duplicate<uint32_t,MaskMergeMode::ZEROING>(ones,uint32_t(1),take);Add(sum,sum,ones,all);
  Squeeze<uint32_t,MicroAPI::GatherMaskMode::STORE_REG>(packed,mapped,take);StoreUnAlign<uint32_t,PostLiteral::POST_MODE_UPDATE>(cold,packed,store);
  }
 }
 if(exportCold)StoreUnAlignPost(cold,store);ReduceMin(total,minimum,all);StoreAlign(stats,total,one);ReduceSum(total,sum,all);StoreAlign(stats+8,total,one);
}
}

#include "ranked_candidates.h"

#include "coverage_rank.h"
