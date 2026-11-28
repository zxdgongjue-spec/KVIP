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
    if(c->shape.batch!=kBatch || !KVIP_BS20_PAIR){RunTerminalTeams(binding,team,q);return;}
    auto schedule=reinterpret_cast<__gm__ Schedule*>(r->reserved[1]);
    if(!team && !q){
        Simt::VF_CALL<PrepareTerminalTeams>(Simt::Dim3{32,1,1},schedule,c,kBatch,a);
        SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    }
    while(!LoadScheduleWord(&schedule->ready)){}
    uint32_t row=LoadScheduleWord(schedule->order+team);
    uint32_t child=kBatch;
    if(LoadScheduleWord(schedule->reserved+16)){
        joint_tail::Saved parent{};
        RunTerminalRow<true>(binding,row,q,&parent,&child,team);
        if(child<kBatch){
            joint_tail::Saved next{};
            RunTerminalRow<true>(binding,child,q,&next);
            auto oldPort=joint_tail::Bind(r,c,row,q);
            auto newPort=joint_tail::Bind(r,c,child,q);
            // Independent leases. A long child may expose its second prefix only
            // after its own Index work and with the exact original signal bits.
            joint_tail::PostOne(next,newPort);
            Finish(r,a,c,parent,oldPort);
            Finish(r,a,c,next,newPort);
            row=child;
        }
    }else{
        RunTerminalRow<true>(binding,row,q);
    }
    for(row=AfterRetirement(schedule,row);row<kBatch;row=AfterRetirement(schedule,row))
        RunTerminalRow<true>(binding,row,q);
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
