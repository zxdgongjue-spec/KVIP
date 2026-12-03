#pragma once

#include "completion.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_atomic_functions.h"

namespace lifetchv2 {
using namespace AscendC;

// WQE packing from the production LIFetch terminal. Address-table values are
// canonical DDR addresses, translated to the selected Jetty registration.
__simd_vf__ inline void BuildReadWqes(uint32_t rt_tokenBytes,__ubuf__ uint32_t* remoteLow, __ubuf__ uint32_t* remoteHigh, __ubuf__ uint32_t* slots, __ubuf__ uint32_t* words,
    __ubuf__ uint32_t* config, uint32_t begin, uint32_t count, uint32_t total) {
    using namespace MicroAPI;
    auto all = CreateMask<uint32_t, MaskPattern::ALL>();
    RegTensor<int32_t> sequenceSigned;
    auto& sequence = reinterpret_cast<RegTensor<uint32_t>&>(sequenceSigned);
    RegTensor<uint32_t> index, offsets, remoteLo, remoteHi, localLo, localHi;
    RegTensor<uint32_t> baseLo, baseHi, delta, one, zero, carry, value, pi, depth, owner, control;
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(baseLo, config + 14);
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(baseHi, config + 15);
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(pi, config + 16);
    LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(depth, config + 17);
    Duplicate(one, uint32_t(1)); Duplicate(zero, uint32_t(0));
    uint32_t remaining = count;
    for (uint16_t j = 0; j < count; j += 64) {
        auto mask = UpdateMask<uint32_t>(remaining);
        Arange(sequenceSigned, int32_t(j));
        Adds(index, sequence, begin, mask);
        RegTensor<uint32_t> slot;
        LoadAlign(slot, slots + j);
        LoadAlign(remoteLo,remoteLow+j);LoadAlign(remoteHi,remoteHigh+j);
        RegTensor<uint32_t> remoteDeltaLo, remoteDeltaHi, translatedLo;
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(remoteDeltaLo, config + 10);
        LoadAlign<uint32_t, LoadDist::DIST_BRC_B32>(remoteDeltaHi, config + 11);
        Add(translatedLo, remoteLo, remoteDeltaLo, mask);
        MaskReg remoteOverflow;
        Compare<uint32_t, CMPMODE::LT>(remoteOverflow, translatedLo, remoteLo, mask);
        Select(carry, one, zero, remoteOverflow);
        Add(remoteHi, remoteHi, remoteDeltaHi, mask);
        Add(remoteHi, remoteHi, carry, mask);
        Add(remoteLo, translatedLo, zero, mask);
        Muls(delta, slot, uint32_t(rt_tokenBytes), mask);
        Add(localLo, baseLo, delta, mask);
        MaskReg overflow;
        Compare<uint32_t, CMPMODE::LT>(overflow, localLo, baseLo, mask);
        Select(carry, one, zero, overflow); Add(localHi, baseHi, carry, mask);
        Add(value, pi, index, mask); And(value, value, depth, mask);
        MaskReg firstLap, completion;
        Compare<uint32_t, CMPMODE::EQ>(firstLap, value, zero, mask);
        Select(owner, one, zero, firstLap); ShiftLefts(owner, owner, int16_t(31), mask);
        CompareScalar<uint32_t, CMPMODE::EQ>(completion, index, total - 1, mask);
        Duplicate(control, uint32_t(0x30150000)); Duplicate(value, uint32_t(0x30360000));
        Select(control, value, control, completion); Or(control, control, owner, mask);
        // Transpose 16 field vectors into 64 complete WQEs in registers.
        // Contiguous stores avoid the stride-16 Scatter bank conflicts.
        RegTensor<uint32_t> f1,f2,f3,f4,f5,f6,f7,f8,f9,length,localToken,low,high;
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f1,config+1);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f2,config+2);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f3,config+3);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f4,config+4);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f5,config+5);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f6,config+6);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f7,config+7);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f8,config+8);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(f9,config+9);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(length,config+12);
        LoadAlign<uint32_t,LoadDist::DIST_BRC_B32>(localToken,config+13);
        // Interleave field groups of 8.
        Interleave(low,high,control,f8);control=low;f8=high;
        Interleave(low,high,f1,f9);f1=low;f9=high;
        Interleave(low,high,f2,remoteLo);f2=low;remoteLo=high;
        Interleave(low,high,f3,remoteHi);f3=low;remoteHi=high;
        Interleave(low,high,f4,length);f4=low;length=high;
        Interleave(low,high,f5,localToken);f5=low;localToken=high;
        Interleave(low,high,f6,localLo);f6=low;localLo=high;
        Interleave(low,high,f7,localHi);f7=low;localHi=high;
        // Interleave field groups of 4.
        Interleave(low,high,control,f4);control=low;f4=high;
        Interleave(low,high,f1,f5);f1=low;f5=high;
        Interleave(low,high,f2,f6);f2=low;f6=high;
        Interleave(low,high,f3,f7);f3=low;f7=high;
        Interleave(low,high,f8,length);f8=low;length=high;
        Interleave(low,high,f9,localToken);f9=low;localToken=high;
        Interleave(low,high,remoteLo,localLo);remoteLo=low;localLo=high;
        Interleave(low,high,remoteHi,localHi);remoteHi=low;localHi=high;
        // Interleave field groups of 2.
        Interleave(low,high,control,f2);control=low;f2=high;
        Interleave(low,high,f1,f3);f1=low;f3=high;
        Interleave(low,high,f4,f6);f4=low;f6=high;
        Interleave(low,high,f5,f7);f5=low;f7=high;
        Interleave(low,high,f8,remoteLo);f8=low;remoteLo=high;
        Interleave(low,high,f9,remoteHi);f9=low;remoteHi=high;
        Interleave(low,high,length,localLo);length=low;localLo=high;
        Interleave(low,high,localToken,localHi);localToken=low;localHi=high;
        // Interleave field groups of 1.
        Interleave(low,high,control,f1);control=low;f1=high;
        Interleave(low,high,f2,f3);f2=low;f3=high;
        Interleave(low,high,f4,f5);f4=low;f5=high;
        Interleave(low,high,f6,f7);f6=low;f7=high;
        Interleave(low,high,f8,f9);f8=low;f9=high;
        Interleave(low,high,remoteLo,remoteHi);remoteLo=low;remoteHi=high;
        Interleave(low,high,length,localToken);length=low;localToken=high;
        Interleave(low,high,localLo,localHi);localLo=low;localHi=high;
        StoreAlign(words+j*16+0,control,all);
        StoreAlign(words+j*16+64,f1,all);
        StoreAlign(words+j*16+128,f2,all);
        StoreAlign(words+j*16+192,f3,all);
        StoreAlign(words+j*16+256,f4,all);
        StoreAlign(words+j*16+320,f5,all);
        StoreAlign(words+j*16+384,f6,all);
        StoreAlign(words+j*16+448,f7,all);
        StoreAlign(words+j*16+512,f8,all);
        StoreAlign(words+j*16+576,f9,all);
        StoreAlign(words+j*16+640,remoteLo,all);
        StoreAlign(words+j*16+704,remoteHi,all);
        StoreAlign(words+j*16+768,length,all);
        StoreAlign(words+j*16+832,localToken,all);
        StoreAlign(words+j*16+896,localLo,all);
        StoreAlign(words+j*16+960,localHi,all);
    }
}

constexpr uint32_t kWqeBank = 64;
constexpr uint32_t kWordsPerWqe = 16;

__simt_vf__ __aicore__ LAUNCH_BOUND(kWqeBank) inline void GatherReadBank(
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    __ubuf__ uint32_t* low, __ubuf__ uint32_t* high, __ubuf__ uint32_t* slots,
    uint32_t outputBase, uint32_t size) {
    const uint32_t i = Simt::GetThreadIdx();
    if (i < size) {
        const uint64_t address = asc_ldcg(addresses + asc_ldcg(tokens + i));
        low[i] = uint32_t(address);
        high[i] = uint32_t(address >> 32);
        slots[i] = outputBase + asc_ldcg(destinations + i);
    }
}

// Check the entire row before modifying SQ state, so a bad table entry
// cannot leave an already submitted prefix with unpublished cache mappings.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void ValidateReadSources(
    __gm__ uint32_t* tokens, __gm__ uint64_t* addresses, __ubuf__ uint32_t* status,
    uint32_t count, uint64_t remoteBase, uint64_t maxOffset, uint32_t error) {
    for (uint32_t i = Simt::GetThreadIdx(); i < count; i += Simt::GetThreadNum()) {
        const uint64_t address = asc_ldcg(addresses + asc_ldcg(tokens + i));
        if (address < remoteBase || address - remoteBase > maxOffset) {
            asc_atomic_or(status, error);
        }
    }
}

// Post one row on its AIV's Jetty. The caller keeps enough SQ and CQ space
// for the whole launch and drains the accumulated row completions at the end.
// The final WQE of the row is the only WQE that requests a completion.
__aicore__ inline void PostReadBatch(
    const __gm__ UrmaEntity* entity, __gm__ UrmaQueueState* queue,
    uint64_t registeredAddressDelta, uint64_t output, uint32_t tokenBytes,
    __gm__ uint32_t* tokens, __gm__ uint32_t* destinations, __gm__ uint64_t* addresses,
    uint32_t outputBase, LocalTensor<uint32_t> remoteLow, LocalTensor<uint32_t> remoteHigh,
    LocalTensor<uint32_t> slots, LocalTensor<uint32_t> words, LocalTensor<uint32_t> config,
    uint32_t count) {
    const uint64_t head = queue->sq_producer_index;
    const uint32_t depth = entity->sq_depth;
    config.SetValue(1, 6U << 8);
    config.SetValue(2, (entity->tp_id & 0xffffffU) | 0x1000000U);
    config.SetValue(3, entity->remote_token_id & 0xfffffU);
    const auto eid = reinterpret_cast<__gm__ const uint32_t*>(entity->remote_eid);
    for (uint32_t i = 0; i < 4; ++i) {
        config.SetValue(4 + i, eid[i]);
    }
    config.SetValue(8, entity->remote_token_value);
    config.SetValue(9, 0);
    auto config64 = config.ReinterpretCast<uint64_t>();
    config64.SetValue(5, registeredAddressDelta);
    config.SetValue(12, tokenBytes);
    config.SetValue(13, entity->local_token_id);
    config64.SetValue(7, output);
    config.SetValue(16, uint32_t(head));
    config.SetValue(17, depth);
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);

    GlobalTensor<uint32_t> sq;
    sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(entity->sq_va));
    for (uint32_t begin = 0; begin < count; begin += kWqeBank) {
        const uint32_t remaining = count - begin;
        const uint32_t size = remaining < kWqeBank ? remaining : kWqeBank;
        Simt::VF_CALL<GatherReadBank>(Simt::Dim3{kWqeBank, 1, 1},
            tokens + begin, destinations + begin, addresses,
            reinterpret_cast<__ubuf__ uint32_t*>(remoteLow.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(remoteHigh.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(slots.GetPhyAddr()), outputBase, size);
        PipeBarrier<PIPE_V>();
        BuildReadWqes(tokenBytes, reinterpret_cast<__ubuf__ uint32_t*>(remoteLow.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(remoteHigh.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(slots.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(words.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(config.GetPhyAddr()), begin, size, count);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        const uint32_t start = uint32_t(head + begin) & (depth - 1);
        const uint32_t first = size < depth - start ? size : depth - start;
        DataCopy(sq[start * kWordsPerWqe], words, first * kWordsPerWqe);
        if (first != size) {
            DataCopy(sq, words[first * kWordsPerWqe], (size - first) * kWordsPerWqe);
        }
        SetFlag<HardEvent::MTE3_V>(EVENT_ID0);
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID0);
    }

    SetFlag<HardEvent::MTE3_S>(EVENT_ID0);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID0);
    queue->sq_producer_index = head + count;
    st_dev(uint32_t(head + count), reinterpret_cast<__gm__ uint32_t*>(entity->sq_db_va), 0);
}

}  // namespace lifetchv2
