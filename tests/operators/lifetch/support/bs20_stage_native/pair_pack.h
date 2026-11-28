// SPDX-License-Identifier: Apache-2.0
// Included in bs20_stages after the original guarded row operations.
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
// These are independent physical rows. Every Q publishes both rows before
// any Q awaits another owner. Lowest-Q atomic_min is the original priority.
__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void PairClaims(
        __gm__ uint32_t* mapping,__gm__ uint32_t* compact,__gm__ uint32_t* staged,
        __gm__ uint32_t* headers,uint32_t first,uint32_t second,uint32_t q,
        uint32_t history,uint32_t sourceMask) {
    const uint32_t side=threadIdx.x/256;
    const uint32_t lane=threadIdx.x%256;
    const uint32_t row=side?second:first;
    const uint32_t query=row*4+q;
    const uint32_t count=asc_ldcg(headers+query*32+6);
    auto candidates=((sourceMask & (1U<<side))?staged:compact)+query*2048;
    auto tags=mapping+uint64_t(row)*history;
    for(uint32_t i=lane;i<count;i+=256)asc_atomic_min(tags+asc_ldcg(candidates+i),0x80000000U+q);
    asc_threadfence();
}
// One warp per request keeps the input order. In-place compaction is safe:
// all lanes load one chunk before its outputs (indices <= the input index) are written.
__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void PairCompact(
        __gm__ uint32_t* mapping,__gm__ uint32_t* compact,__gm__ uint32_t* staged,
        __gm__ uint32_t* headers,__gm__ uint32_t* flags,uint32_t first,uint32_t second,
        uint32_t q,uint32_t history,uint32_t sourceMask) {
    const uint32_t side=threadIdx.x/32,lane=threadIdx.x%32;
    const uint32_t row=side?second:first, query=row*4+q;
    const uint32_t count=asc_ldcg(headers+query*32+6);
    auto candidates=((sourceMask & (1U<<side))?staged:compact)+query*2048;
    auto out=compact+query*2048;auto tags=mapping+uint64_t(row)*history;
    uint32_t kept=0;
    for(uint32_t base=0;base<count;base+=32){
        const uint32_t i=base+lane;
        const uint32_t token=i<count?asc_ldcg(candidates+i):0;
        const bool own=i<count && asc_ldcg(tags+token)==0x80000000U+q;
        const uint32_t bits=asc_ballot(own);
        if(own)asc_stcg(out+kept+__popc(bits&((1U<<lane)-1)),token);
        kept+=__popc(bits);
    }
    asc_threadfence();
    if(!lane)asc_stcg(flags+uint64_t(row)*terminal_runtime::kFlagWordsPerRow+(12+q)*32+19,kept);
    asc_threadfence();
}
__aicore__ inline void RunFine(GM_ADDR binding,uint32_t first,uint32_t second,uint32_t q){
    const uint32_t rows[2]={first,second};
    RowState states[2]{};
    FineProgress progress{};
    auto r=reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a=reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c=reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto flags=reinterpret_cast<__gm__ uint32_t*>(r->flags);
    auto firstFlags=flags+terminal_runtime::RowFlagOffset(first);
    const uint32_t lead=q<2?0:1;
    for(uint32_t i=0;i<2;++i){
        const uint32_t side=i^lead;Top(binding,rows[side],q,states[side]);
    }
    const uint32_t gen=states[0].generation;
    PairFence(firstFlags,q,gen,22);
    auto headers=reinterpret_cast<__gm__ uint32_t*>(rotating::TopKHeader(c));
    const bool audit=r->reserved[8]!=0;
    __gm__ uint64_t* clock[2];
    bool bounded=true;
    for(uint32_t i=0;i<2;++i){
        clock[i]=reinterpret_cast<__gm__ uint64_t*>(r->times)+terminal_runtime::QueryTraceOffset(rows[i],q);
        if(r->options&1U){
            clock[i][3]=GetSystemCycle();
        }
        uint32_t upper=states[i].priorSlots;
        for(uint32_t k=0;k<4;++k)upper+=LoadScheduleWord(headers+(rows[i]*4+k)*32+6);
        if(audit)clock[i][25]=upper;
        if(upper>rotating::kLruSlots)bounded=false;
    }
    if(audit)for(uint32_t i=0;i<2;++i){
        clock[i][18]=(bounded?1:2)|(uint32_t(states[i].staged)<<2);
        if(!bounded)clock[i][27]=clock[i][28]=clock[i][29]=clock[i][31]=0;
    }
    if(bounded){
        auto map=reinterpret_cast<__gm__ uint32_t*>(c->mapping);
        auto compact=reinterpret_cast<__gm__ uint32_t*>(c->locations);
        auto staged=reinterpret_cast<__gm__ uint32_t*>(r->reserved[4]);
        const uint32_t mask=uint32_t(states[0].staged)+2*uint32_t(states[1].staged);
        if(audit)clock[0][27]=clock[1][27]=GetSystemCycle();
        Simt::VF_CALL<PairClaims>(Simt::Dim3{512,1,1},map,compact,staged,headers,
                first,second,q,c->shape.history,mask);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if(audit)clock[0][28]=clock[1][28]=GetSystemCycle();
        PairFence(firstFlags,q,gen,21);
        if(audit)clock[0][29]=clock[1][29]=GetSystemCycle();
        Simt::VF_CALL<PairCompact>(Simt::Dim3{64,1,1},map,compact,staged,headers,flags,
                first,second,q,c->shape.history,mask);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
        if(audit)clock[0][31]=clock[1][31]=GetSystemCycle();
        PairFence(firstFlags,q,gen,23);
    }
    // Keep all four Qs together for the original slot, output and WQE
    // rendezvous; no core enters a wait on the opposite row.
    for(uint32_t i=0;i<2;++i)Pack(binding,rows[i],q,states[i],bounded);
    PairFence(firstFlags,q,gen,24);
    for(uint32_t i=0;i<2;++i){
        const uint32_t side=i^lead;
        Post(r,rows[side],q,states[side]);
        progress.Attach(r,rows[side],q,states[side],side);
    }
    PairFence(firstFlags,q,gen,26);
    // Dedicated test binding. The official ten-call graph leaves detailed clocks disabled.
    auto indexProbe=reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    const bool timeIndex=indexProbe && (indexProbe[0] & 16U) && (r->options & 1U);
    const uint64_t indexBegin=timeIndex ? GetSystemCycle() : 0;
    IndexBoth(binding,first,second,q,states,progress);
    if(timeIndex){
        const uint64_t indexEnd=GetSystemCycle();
        // One writer per aligned 128-byte line. Make both device clocks visible to the host.
        auto line=indexProbe+16*(1+first*4+q);
        line[0]=indexBegin;
        line[1]=indexEnd;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line),128);
    }
    progress.Finish(r,states);
}
