// SPDX-License-Identifier: Apache-2.0
// Included in bs20_stages after the original guarded row operations.
#include "retained_top.h"
#if KVIP_FIXED_POST_CORES
#include "fixed_transport.h"
#include "fixed_index.h"
#endif
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void PairFenceVF(
        __gm__ uint32_t* flags,uint32_t q,uint32_t generation,uint32_t column) {
    const uint32_t lane=threadIdx.x;
    if(!lane){
        asc_threadfence();
        asc_stcg(flags+(12+q)*32+column,generation);
        asc_threadfence();
    }
    uint32_t votes;
    do{
        votes=asc_ballot(lane>=4 || asc_ldcg(flags+(12+lane)*32+column)==generation);
    }while(votes!=UINT32_MAX);
}
__aicore__ inline void PairFence(__gm__ uint32_t* flags,uint32_t q,uint32_t gen,uint32_t column){
    Simt::VF_CALL<PairFenceVF>(Simt::Dim3{32,1,1},flags,q,gen,column);
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
}
// Reuse the Top completion rendezvous to read the two real four-Q counts.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void TopFenceAndCounts(
        __gm__ uint32_t* flags, uint32_t q, uint32_t gen, __gm__ uint32_t* headers,
        uint32_t rowA, uint32_t rowB, __ubuf__ uint32_t* counts) {
    const uint32_t lane = threadIdx.x;
    if (lane == 0) {
        asc_threadfence();
        asc_stcg(flags + (12 + q) * 32 + 22, gen);
        asc_threadfence();
    }
    uint32_t ready;
    do {
        ready = asc_ballot(lane >= 4 || asc_ldcg(flags + (12 + lane) * 32 + 22) == gen);
    } while (ready != UINT32_MAX);
    uint32_t count = 0;
    if (lane < 8) {
        const uint32_t row = lane < 4 ? rowA : rowB;
        count = asc_ldcg(headers + (row * 4 + (lane & 3)) * 32 + 6);
    }
    count += asc_shfl_down(count, 2);
    count += asc_shfl_down(count, 1);
    if (lane == 0 || lane == 4) counts[lane / 4] = count;
    asc_threadfence_block();
}
// The two requests have disjoint mappings. All four Qs compete for the same
// per-row ownership tag; the original minimum-Q rule decides duplicates.
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void ClaimLocalPair(
        __ubuf__ uint32_t* bank, __gm__ uint32_t* mapping, uint32_t history,
        uint32_t first, uint32_t second, uint32_t countA, uint32_t countB, uint32_t q,
        __gm__ uint32_t* teamFlags, uint32_t generation) {
    const uint32_t side = threadIdx.x / 256;
    const uint32_t count = side ? countB : countA;
    auto tags = mapping + uint64_t(side ? second : first) * history;
    auto misses = bank + side * kPairRowWords + kPairTopK;
    for (uint32_t i = threadIdx.x % 256; i < count; i += 256) {
        asc_atomic_min(tags + misses[i], 0x80000000U + q);
    }
    asc_threadfence();
    asc_syncthreads();
    if (threadIdx.x < 32) {
        const uint32_t lane=threadIdx.x;
        if (!lane) {
            asc_threadfence();
            asc_stcg(teamFlags+(12+q)*32+21,generation);
            asc_threadfence();
        }
        uint32_t ready;
        do {
            ready=asc_ballot(lane>=4 || asc_ldcg(teamFlags+(12+lane)*32+21)==generation);
        } while (ready!=UINT32_MAX);
    }

}

// One warp per row. Each chunk is loaded before the warp compacts it, and
// each surviving token is written no farther than its original input position.
__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void CompactLocalPair(
        __ubuf__ uint32_t* bank, __gm__ uint32_t* mapping, __ubuf__ uint32_t* sizes,
        uint32_t history, uint32_t first, uint32_t second, uint32_t countA, uint32_t countB, uint32_t q) {
    const uint32_t side = threadIdx.x / 32, lane = threadIdx.x % 32;
    const uint32_t count = side ? countB : countA;
    auto tags = mapping + uint64_t(side ? second : first) * history;
    auto misses = bank + side * kPairRowWords + kPairTopK;
    uint32_t kept = 0;
    for (uint32_t base = 0; base < count; base += 32) {
        const uint32_t i = base + lane;
        const uint32_t token = i < count ? misses[i] : 0;
        const uint32_t mask = asc_ballot(i < count && asc_ldcg(tags + token) == 0x80000000U + q);
        if (mask & (1U << lane)) misses[kept + __popc(mask & ((1U << lane) - 1))] = token;
        kept += __popc(mask);
    }
    if (!lane) sizes[side] = kept;
    asc_threadfence_block();
}

__aicore__ inline void RunFine(GM_ADDR binding,uint32_t first,uint32_t second,uint32_t q){
    const uint32_t rows[2]={first,second};
    RowState states[2]{};
#if !KVIP_FIXED_POST_CORES
    FineProgress progress{};
#endif
    auto r=reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a=reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c=reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto flags=reinterpret_cast<__gm__ uint32_t*>(r->flags);
    auto firstFlags=flags+terminal_runtime::RowFlagOffset(first);
    const uint32_t lead=q<2?0:1;
    TPipe pipe;
    PairVector op;
    QLICommon::ConstInfo ci{};
    QLITilingData tiling{};
    InitPairVector(op, pipe, ci, tiling, a, c);
    auto bank = op.PairInputBank();
    for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t side = i ^ lead;
        CollectFinal(r, c, rows[side], q, states[side], op, bank[side * kPairRowWords]);
    }
    const uint32_t gen=states[0].generation;
    auto headers=reinterpret_cast<__gm__ uint32_t*>(rotating::TopKHeader(c));
    auto sums = op.TerminalScratch();
    Simt::VF_CALL<TopFenceAndCounts>(Simt::Dim3{32,1,1}, firstFlags, q, gen, headers,
        first, second, reinterpret_cast<__ubuf__ uint32_t*>(sums.GetPhyAddr()));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    const bool audit=r->reserved[8]!=0;
    __gm__ uint64_t* clock[2];
    bool bounded=true;
    for(uint32_t i=0;i<2;++i){
        clock[i]=reinterpret_cast<__gm__ uint64_t*>(r->times)+terminal_runtime::QueryTraceOffset(rows[i],q);
        if(r->options&1U){
            clock[i][3]=GetSystemCycle();
        }
        uint32_t upper = states[i].priorSlots + sums.GetValue(i);
        if(audit)clock[i][25]=upper;
        if(upper>rotating::kLruSlots)bounded=false;
    }
    if(audit)for(uint32_t i=0;i<2;++i){
        clock[i][18]=(bounded?1:2)|(uint32_t(states[i].staged)<<2);
        if(!bounded)clock[i][27]=clock[i][28]=clock[i][29]=clock[i][31]=0;
    }
    if (bounded) {
        auto privateBank = reinterpret_cast<__ubuf__ uint32_t*>(bank.GetPhyAddr());
        auto mapping = reinterpret_cast<__gm__ uint32_t*>(c->mapping);
        auto scratch = op.TerminalScratch();
        auto sizes = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
        if (audit) clock[0][27] = clock[1][27] = GetSystemCycle();
        Simt::VF_CALL<ClaimLocalPair>(Simt::Dim3{512,1,1}, privateBank, mapping,
                c->shape.history, first, second, states[0].candidateCount, states[1].candidateCount, q, firstFlags, gen);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (audit) clock[0][28] = clock[1][28] = GetSystemCycle();
        if (audit) clock[0][29] = clock[1][29] = GetSystemCycle();
        Simt::VF_CALL<CompactLocalPair>(Simt::Dim3{64,1,1}, privateBank, mapping, sizes,
                c->shape.history, first, second, states[0].candidateCount, states[1].candidateCount, q);
        SetFlag<HardEvent::V_S>(EVENT_ID0);
        WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if (audit) clock[0][31] = clock[1][31] = GetSystemCycle();
        PairFence(firstFlags, q, gen, 23);

        // Read both counts before row A reuses scratch for slot assignment.
        const uint32_t counts[2] = {scratch.GetValue(0), scratch.GetValue(1)};
        for (uint32_t side = 0; side < 2; ++side) {
            auto input = bank[side * kPairRowWords];
            PackBounded(binding, rows[side], q, states[side], counts[side],
                        input, input[kPairTopK], op.TerminalWork(), scratch);
        }
    } else {
        for (uint32_t side = 0; side < 2; ++side) {
            SpillForCapacity(c, rows[side], q, states[side], bank[side * kPairRowWords]);
        }
    }
    PipeBarrier<PIPE_ALL>();
    op.FreeEventID();
    pipe.Destroy();
    if (!bounded) {
        PairFence(firstFlags, q, gen, 23);
        for (uint32_t side = 0; side < 2; ++side) Pack(binding, rows[side], q, states[side]);
    }
    // Only private host-built addresses and this Q's saved scalar values are read in Prepare.
    // No new SQ doorbell is visible until every Q has finished preparing both rows' WQEs.
#if KVIP_FIXED_POST_CORES
    PairFence(firstFlags,q,gen,24U);
    fixed_index::Run(binding,rows,q,states);
#else
    Simt::VF_CALL<PairFenceVF>(Simt::Dim3{32,1,1},firstFlags,q,gen,24U);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    for(uint32_t i=0;i<2;++i){
        const uint32_t side=i^lead;
        progress.Prepare(r,rows[side],q,states[side],side);
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for(uint32_t i=0;i<2;++i){
        const uint32_t side=i^lead;
        Post(r,rows[side],q,states[side]);
    }
    // Both doorbells (or the corresponding empty-Q step) precede our release.
    // Confirm only inspects our own queue cursors. It never consumes a CQ or publishes another GET.
    Simt::VF_CALL<PairFenceVF>(Simt::Dim3{32,1,1},firstFlags,q,gen,26U);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    for(uint32_t i=0;i<2;++i){
        const uint32_t side=i^lead;
        progress.Confirm(states[side],side);
    }
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    // Dedicated test binding. The official ten-call graph leaves detailed clocks disabled.
#if !KVIP_STAGE_FLOW
    auto indexProbe=reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    const bool timeIndex=indexProbe && (indexProbe[0] & 16U) && (r->options & 1U);
    const uint64_t indexBegin=timeIndex ? GetSystemCycle() : 0;
#endif
    IndexBoth(binding,first,second,q,states,progress);
#if !KVIP_STAGE_FLOW
    if(timeIndex){
        const uint64_t indexEnd=GetSystemCycle();
        // One writer per aligned 128-byte line. Make both device clocks visible to the host.
        auto line=indexProbe+16*(1+first*4+q);
        line[0]=indexBegin;
        line[1]=indexEnd;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line),128);
    }
#endif
    progress.Finish(r,states);
#endif
}
