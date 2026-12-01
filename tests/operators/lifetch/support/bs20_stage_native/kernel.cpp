// SPDX-License-Identifier: Apache-2.0
#include "row_kernel.h"
#include "stage_rows.h"
#include "route.h"
#if defined(__CCE_AICORE__)
namespace bs20_stages {
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Record(__gm__ TerminalRowSchedule* s,
        uint32_t team,uint32_t q,uint32_t first,uint32_t second,bool staged) {
    if(threadIdx.x==0) {
        asc_atomic_add(s->arrivals+first,1U<<q);
        if(second<KVIP_STAGE_BATCH)asc_atomic_add(s->arrivals+second,1U<<q);
        if(!q) {
            asc_stcg(s->successor+first,second+1U);
#if KVIP_STAGE_ORDER==2
            asc_stcg(s->reserved+team,1U+first+(second+1U)*32U+uint32_t(staged)*2048U);
#else
            asc_stcg(s->reserved+team,1U+first+(second+1U)*32U+uint32_t(staged)*1024U);
#endif
        }
        asc_threadfence();
    }
}
__aicore__ inline void Dispatch(GM_ADDR binding,uint32_t team,uint32_t q) {
    auto r=reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a=reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c=reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto schedule=reinterpret_cast<__gm__ TerminalRowSchedule*>(r->reserved[1]);
    constexpr uint32_t batch=KVIP_STAGE_BATCH;
    if(!team && !q){
#if KVIP_FIXED_POST_CORES
        fixed_post::Reset(r);
#endif
        Simt::VF_CALL<PrepareTerminalTeams>(Simt::Dim3{32,1,1},schedule,c,batch,a);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    while(!LoadScheduleWord(&schedule->ready)){}
    const auto first=LoadScheduleWord(schedule->order+team);
    const auto secondRank=stage_route::SecondRank(batch,team);
    const auto second=secondRank<batch?LoadScheduleWord(schedule->order+secondRank):batch;
    const bool safe=LoadScheduleWord(schedule->reserved+16)!=0;
#if KVIP_FIXED_POST_CORES
    static_assert(KVIP_STAGE_BATCH==32 && KVIP_STAGE_ORDER==2, "dedicated Post requires BS32 fine-order");
    if (second < batch && safe) {
        RunFine(binding,first,second,q);
    } else {
        fixed_index::RejectRoute(a,c,first,q);
        if (second < batch) fixed_index::RejectRoute(a,c,second,q);
    }
#else
#if KVIP_STAGE_ORDER==2
    if(second<batch && safe)RunFine(binding,first,second,q);
    else
#elif KVIP_STAGE_ORDER==1
    if(second<batch && safe)RunRows(binding,first,second,q);
    else
#endif
    for(uint32_t i=0;i<(second<batch?2U:1U);++i)RunTerminalRow<true>(binding,i?second:first,q);
#endif
    Simt::VF_CALL<Record>(Simt::Dim3{32,1,1},schedule,team,q,first,second,safe && second<batch && KVIP_STAGE_ORDER);
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if(!q){
#if KVIP_FIXED_POST_CORES
        // Rejection skips the native four-Q row join. Ensure all four lanes
        // have passed the boot signal before the last team clears it.
        if (!safe || second>=batch) {
            while (LoadScheduleWord(schedule->arrivals+first)!=15U) {}
        }
#endif
        Simt::VF_CALL<RetireTerminalTeam>(Simt::Dim3{32,1,1},schedule);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}
}
#endif
#define STAGE_NAME_RAW(bs, mode) v9_parallel_terminal_large_bs##bs##_##mode
#define STAGE_NAME(bs, mode) STAGE_NAME_RAW(bs, mode)
#if KVIP_STAGE_ORDER==2
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, fine_order)
#elif KVIP_STAGE_ORDER==1
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, stage_order)
#else
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, row_order)
#endif
extern "C" __global__ __aicore__ void ENTRY(GM_ADDR binding){
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { bs20_stages::Dispatch(binding,GetBlockIdx()/4,GetBlockIdx()%4); }
#endif
}
