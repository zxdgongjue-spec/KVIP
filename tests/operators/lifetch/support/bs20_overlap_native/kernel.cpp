// SPDX-License-Identifier: Apache-2.0
#include "row_kernel.h"
#if defined(__CCE_AICORE__)
#include "device.h"
namespace bs20_tail {
__aicore__ inline uint32_t AfterRetirement(__gm__ Schedule* schedule,uint32_t row){
    Simt::VF_CALL<AssignTerminalSuccessor>(Simt::Dim3{32,1,1},schedule,row,kBatch);
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    uint32_t next;
    do { next=LoadScheduleWord(schedule->successor+row); } while(!next);
    return next-1;
}
__aicore__ inline void Finish(__gm__ terminal_runtime::Binding* r,__gm__ pipeline_ab::Args* a,
        __gm__ rotating::Context* ctx, joint_tail::Saved& saved,joint_tail::Port& port){
    while(!joint_tail::Settled(saved)){
        joint_tail::PostOne(saved,port);
        joint_tail::PollOne(saved,port);
    }
    joint_tail::Retire(r,a,ctx,saved,port);
}
__aicore__ inline void Work(GM_ADDR binding,uint32_t team,uint32_t q){
    auto r=reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a=reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c=reinterpret_cast<__gm__ rotating::Context*>(a->context);
    // This private test entry is only bound to checked, fixed BS20 Q4 shapes.
    auto schedule=reinterpret_cast<__gm__ Schedule*>(r->reserved[1]);
    if(!team && !q){
        auto probe=KVIP_BS20_PAIR ? a : static_cast<__gm__ pipeline_ab::Args*>(nullptr);
        Simt::VF_CALL<PrepareTerminalTeams>(Simt::Dim3{32,1,1},schedule,c,kBatch,probe);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    while(!LoadScheduleWord(&schedule->ready)){}
    bool first=LoadScheduleWord(schedule->reserved+16)!=0;
    bool finishingPair=false;
    joint_tail::Saved saved[2]{};
    uint32_t row=LoadScheduleWord(schedule->order+team);
    while(row<kBatch){
        uint32_t child=kBatch;
        auto state=finishingPair ? &saved[1] : (first ? &saved[0] : nullptr);
        RunTerminalRow<true>(binding,row,q,state,&child,first?team:16);
        first=false;
        if(finishingPair){
            auto oldPort=joint_tail::Bind(r,c,saved[0].row,q);
            auto newPort=joint_tail::Bind(r,c,row,q);
            // Both rows have completed Index on their own non-aliasing owner.
            // A long child keeps its original signal bits and private credit.
            joint_tail::PostOne(saved[1],newPort);
            Finish(r,a,c,saved[0],oldPort);
            Finish(r,a,c,saved[1],newPort);
            finishingPair=false;
        }else if(child<kBatch){
            finishingPair=true;
            row=child;
            continue;
        }
        row=AfterRetirement(schedule,row);
    }
    if(!q){
        Simt::VF_CALL<RetireTerminalTeam>(Simt::Dim3{32,1,1},schedule);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
}
}
#endif
extern "C" __global__ __aicore__ void v9_parallel_terminal_large_bs20_overlap(GM_ADDR binding){
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { bs20_tail::Work(binding,GetBlockIdx()/4,GetBlockIdx()%4); }
#endif
}
