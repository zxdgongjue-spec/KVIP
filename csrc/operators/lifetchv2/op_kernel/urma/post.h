#pragma once

#include "completion.h"
#include "simt_api/asc_simt.h"
#include "simt_api/device_functions.h"
#include "simt_api/device_atomic_functions.h"

namespace lifetchv2 {
using namespace AscendC;

// V1 terminal descriptor construction and SQ writes from op_kernel/prefetch.h.
__simd_vf__ inline void FinalBuild(uint32_t rt_tokenBytes,__ubuf__ uint32_t* remoteLow, __ubuf__ uint32_t* remoteHigh, __ubuf__ uint32_t* slots, __ubuf__ uint32_t* words,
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
        LoadAlign(slot, slots + begin + j);
        LoadAlign(remoteLo,remoteLow+begin+j);LoadAlign(remoteHi,remoteHigh+begin+j);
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

struct KvafExecuteBatchGetKernelArgs {
    uint64_t channel_entity, queue_state, output;
};
using KvafBatchGetQueueState = UrmaQueueState;
using KvafBatchGetDirectUrmaEntity = UrmaEntity;
struct Row;
struct alignas(128) FinalPost {
    uint32_t count, pending, error, deferred, descriptor, nonconflicting;
    uint64_t head;
};
// KVAF's two-bank vector -> MTE3 -> scalar pipeline. Each group rings
// at most 128 WQEs per doorbell and requests just one CQE, at its end.
constexpr uint32_t kWqesPerDoorbell = 128;
constexpr uint32_t kWqeWords = 16;

__aicore__ inline void CopyPostBank(GlobalTensor<uint32_t> sq, LocalTensor<uint32_t> bank,
    uint64_t head, uint32_t depth, uint32_t count, event_t event, bool reuse) {
    wait_flag(PIPE_V, PIPE_MTE3, event);
    const uint32_t start = uint32_t(head) & (depth - 1);
    const uint32_t first = count < depth - start ? count : depth - start;
    DataCopy(sq[start * kWqeWords], bank, first * kWqeWords);
    if (first != count) DataCopy(sq, bank[first * kWqeWords], (count - first) * kWqeWords);
    set_flag(PIPE_MTE3, PIPE_S, event);
    if (reuse) set_flag(PIPE_MTE3, PIPE_V, event);
}

__aicore__ inline void RingPost(__gm__ UrmaQueueState* queue, __gm__ uint32_t* doorbell,
    uint64_t nextHead, uint64_t* firstWqe) {
    queue->sq_producer_index = nextHead;
    st_dev(uint32_t(nextHead), doorbell, 0);
    if (firstWqe && !*firstWqe) *firstWqe = GetSystemCycle();
}

__aicore__ inline void FinishPostBank(__gm__ UrmaQueueState* queue, __gm__ uint32_t* doorbell,
    uint64_t nextHead, event_t event, bool publish, uint64_t* firstWqe) {
    wait_flag(PIPE_MTE3, PIPE_S, event);
    if (publish) RingPost(queue, doorbell, nextHead, firstWqe);
}

__aicore__ inline void PublishStagedWqes(__gm__ const UrmaEntity* entity,
    __gm__ UrmaQueueState* queue, uint64_t head, uint32_t count, uint64_t* firstWqe) {
    auto doorbell = reinterpret_cast<__gm__ uint32_t*>(entity->sq_db_va);
    for (uint32_t sent = 0; sent < count;) {
        const uint32_t remaining = count - sent;
        sent += remaining < kWqesPerDoorbell ? remaining : kWqesPerDoorbell;
        RingPost(queue, doorbell, head + sent, firstWqe);
    }
}

__aicore__ inline void SubmitTerminalWqes(const __gm__ KvafExecuteBatchGetKernelArgs* args,
    uint32_t tokenBytes, LocalTensor<uint32_t> slots, LocalTensor<uint32_t> words,
    LocalTensor<uint32_t> remoteLow, LocalTensor<uint32_t> remoteHigh, LocalTensor<uint32_t> cfg,
    uint64_t head, uint32_t count, bool complete, bool publish, uint64_t* firstWqe) {
    const auto entity = reinterpret_cast<__gm__ const UrmaEntity*>(args->channel_entity);
    auto queue = reinterpret_cast<__gm__ UrmaQueueState*>(args->queue_state);
    auto doorbell = reinterpret_cast<__gm__ uint32_t*>(entity->sq_db_va);
    auto cfg64 = cfg.ReinterpretCast<uint64_t>();
#ifdef KVIP_KVAF_URMA_REGISTERED_BASE
    cfg64.SetValue(5, entity->registered_base - entity->remote_host_ddr_address);
#endif
    cfg.SetValue(16, uint32_t(head));
    SetFlag<HardEvent::S_V>(EVENT_ID0);
    WaitFlag<HardEvent::S_V>(EVENT_ID0);
    GlobalTensor<uint32_t> sq;
    sq.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(cfg64.GetValue(12)));
    const uint32_t depth = cfg.GetValue(17);
    const uint32_t posts = (count + kWqesPerDoorbell - 1) / kWqesPerDoorbell;
    const uint32_t finalCount = count - (posts - 1) * kWqesPerDoorbell;
    constexpr uint32_t bankWords = kWqesPerDoorbell * kWqeWords;
    for (uint32_t i = 0; i < posts; ++i) {
        const uint32_t bank = i % 2;
        const uint32_t previous = (i + 1) % 2;
        const uint32_t offset = i * kWqesPerDoorbell;
        if (i) {
            CopyPostBank(sq, words[previous * bankWords], head + offset - kWqesPerDoorbell,
                         depth, kWqesPerDoorbell, static_cast<event_t>(previous), i + 1 < posts);
        }
        if (i >= 2) wait_flag(PIPE_MTE3, PIPE_V, static_cast<event_t>(bank));
        const uint32_t size = i + 1 == posts ? finalCount : kWqesPerDoorbell;
        FinalBuild(tokenBytes, reinterpret_cast<__ubuf__ uint32_t*>(remoteLow.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ uint32_t*>(remoteHigh.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ uint32_t*>(slots.GetPhyAddr()),
                   reinterpret_cast<__ubuf__ uint32_t*>(words[bank * bankWords].GetPhyAddr()),
                   reinterpret_cast<__ubuf__ uint32_t*>(cfg.GetPhyAddr()), offset, size, complete ? count : UINT32_MAX);
        set_flag(PIPE_V, PIPE_MTE3, static_cast<event_t>(bank));
        if (i >= 2) {
            FinishPostBank(queue, doorbell, head + offset - kWqesPerDoorbell,
                         static_cast<event_t>(bank), publish, firstWqe);
        }
    }
    const uint32_t finalBank = (posts - 1) % 2;
    CopyPostBank(sq, words[finalBank * bankWords], head + count - finalCount, depth,
                 finalCount, static_cast<event_t>(finalBank), false);
    if (posts > 1) {
        FinishPostBank(queue, doorbell, head + count - finalCount,
                     static_cast<event_t>(1 - finalBank), publish, firstWqe);
    }
    FinishPostBank(queue, doorbell, head + count, static_cast<event_t>(finalBank), publish, firstWqe);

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

}  // namespace lifetchv2
