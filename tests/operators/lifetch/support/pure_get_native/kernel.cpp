// SPDX-License-Identifier: Apache-2.0
#include "row_kernel.h"
#if KVIP_PURE_P8
#include "../terminal_two_row_native/resume.h"
#endif

#if defined(__CCE_AICORE__)
namespace {
constexpr uint32_t kQueries = KVIP_PURE_P8 ? 128 : 80;
constexpr uint32_t kNoRow = 20;

struct PureBinding {
    uint64_t args, prepared, plan, routes, receipts, arrivals, failed;
#if KVIP_PURE_P8
    uint64_t credit;
#endif
};

// Plans are per private Q: [start, count, nbatches, end1..end4, reserved].
// Hardware-dependent address translation is exactly the production FinalBuild convention.
__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void FillPrivateSq(
    __gm__ uint32_t* sq, __gm__ uint32_t* image, __gm__ uint32_t* plan,
    uint64_t head, uint32_t depth, uint64_t remoteDelta) {
    const uint32_t count = asc_ldcg(plan+1), start = asc_ldcg(plan), n = asc_ldcg(plan+2);
    for (uint32_t word=threadIdx.x; word<count*16; word+=128) {
        const uint32_t i=word/16, field=word%16;
        const uint64_t pi=head+i;
        auto in=image+(start+i)*16;
        uint32_t value=asc_ldcg(in+field);
        if (!field) {
            bool completion=false;
            for (uint32_t b=0;b<n;++b) completion |= (i+1==asc_ldcg(plan+3+b));
            value=kvaf_device::WqeControl(completion,(pi & depth)==0);
        } else if (field==10 || field==11) {
            const uint64_t remote=asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(in+10))+remoteDelta;
            value=field==10 ? uint32_t(remote) : uint32_t(remote>>32);
        }
        asc_stcg(sq + (uint32_t(pi)&(depth-1))*16+field,value);
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Arrive(__gm__ uint32_t* barrier) {
    if (!threadIdx.x) { asc_atomic_add(barrier, 1U); asc_threadfence(); }
}

__aicore__ inline void Prepare(__gm__ PureBinding* cfg,uint32_t c) {
    const bool aborted=LoadScheduleWord(reinterpret_cast<__gm__ uint32_t*>(cfg->failed))!=0;
    for (uint32_t i=c;i<kQueries;i+=64) {
        auto args=reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(cfg->args)+i;
        auto ent=reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
        auto q=reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(q),sizeof(*q));
        auto plan=reinterpret_cast<__gm__ uint32_t*>(cfg->plan)+i*8;
        auto rec=reinterpret_cast<__gm__ uint64_t*>(cfg->receipts)+i*32;
        if (i%4==0) {
            auto arrival=reinterpret_cast<__gm__ uint32_t*>(cfg->arrivals)+(i/4)*32;
            *arrival=0;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(arrival),4);
        }
        rec[0]=q->sq_producer_index;
        rec[1]=q->cq_consumer_index;
        rec[2]=args->queue_state;
        rec[3]=args->channel_entity;
        if (q->last_error || q->poisoned || plan[1]>=ent->sq_depth || rec[0]>UINT64_MAX-plan[1]
            || ent->cq_depth<2 || rec[1]>UINT64_MAX-plan[2]) {
            auto failed=reinterpret_cast<__gm__ uint32_t*>(cfg->failed);
            *failed=1;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(failed),4);
        } else if (!aborted && plan[1]) {
            uint64_t delta=0;
#ifdef KVIP_KVAF_URMA_REGISTERED_BASE
            delta=ent->registered_base-ent->remote_host_ddr_address;
#endif
            Simt::VF_CALL<FillPrivateSq>(Simt::Dim3{128,1,1},
                reinterpret_cast<__gm__ uint32_t*>(ent->sq_va),
                reinterpret_cast<__gm__ uint32_t*>(cfg->prepared),plan,rec[0],ent->sq_depth,delta);
            SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        }
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(rec),32);
    }
}

#if KVIP_PURE_P8
#include "p8_issue.h"
#endif

// DrainCq still owns completion/error checks, queue advancement and acknowledgement.
// Timestamp the first valid CQE read, before its consumer index and CQ doorbell are written.
struct ObservedAccess {
    CqAccess access;
    uint32_t phase;
    uint64_t seen;
    __aicore__ inline uint32_t Read(uint32_t slot) {
        const uint32_t word=access.Read(slot);
        if (((word>>2)&1U)!=phase) seen=GetSystemCycle();
        return word;
    }
    __aicore__ inline void Commit(uint64_t consumer) { access.Commit(consumer); }
};

__aicore__ inline void Issue(__gm__ PureBinding* cfg,uint32_t c) {
    auto failed=reinterpret_cast<__gm__ uint32_t*>(cfg->failed);
    auto route=reinterpret_cast<__gm__ uint32_t*>(cfg->routes);
    uint32_t row=route[c/4], qid=c%4;
    while (row<kNoRow) {
        const uint32_t i=row*4+qid;
        auto args=reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(cfg->args)+i;
        auto ent=reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
        auto q=reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
        auto plan=reinterpret_cast<__gm__ uint32_t*>(cfg->plan)+i*8;
        auto rec=reinterpret_cast<__gm__ uint64_t*>(cfg->receipts)+i*32;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(q),sizeof(*q));
        const uint64_t head=q->sq_producer_index;
        uint32_t completed=0;
        uint64_t error=(LoadScheduleWord(failed) || head!=rec[0] || q->cq_consumer_index!=rec[1]) ? kvaf_device::kInvalidArgs : 0;
        for (uint32_t b=0;b<plan[2] && !error;++b) {
            if (b && LoadScheduleWord(failed)) { error=kvaf_device::kInvalidArgs; break; }
            const uint32_t end=plan[3+b];
            rec[8+b*3]=GetSystemCycle();
            rotating::PublishTerminalPrefix(args,ent,head+end);
            rec[9+b*3]=GetSystemCycle();
            const uint64_t consumer=q->cq_consumer_index;
            ObservedAccess observation{
                {reinterpret_cast<__gm__ uint8_t*>(ent->cq_va),ent->cqe_size,
                 reinterpret_cast<__gm__ uint32_t*>(ent->cq_db_va),q},
                uint32_t((consumer/ent->cq_depth)&1U),0};
            const auto result=rotating::DrainCq(observation,consumer,ent->cq_depth,1,
                kvaf_device::kMaxCqPolls*kFusedCqPollMultiplier,
                kvaf_device::kInvalidArgs,kvaf_device::kCqError,kvaf_device::kCqTimeout);
            rec[10+b*3]=observation.seen;
            rec[20+b]=GetSystemCycle();
            q->completed_batch_count+=result.completed;
            error=result.error;
            completed+=result.completed;
        }
        rec[4]=q->sq_producer_index;
        rec[5]=q->cq_consumer_index;
        rec[6]=completed;
        rec[7]=error;
        if (error) {
            q->last_error=error;
            *failed=1;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(failed),4);
        }
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(q),sizeof(*q));
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(rec),256);
        const uint32_t next=route[16+row];
        if (next>=kNoRow) break;
        auto arrivals=reinterpret_cast<__gm__ uint32_t*>(cfg->arrivals)+row*32;
        Simt::VF_CALL<Arrive>(Simt::Dim3{32,1,1},arrivals);
        SetFlag<HardEvent::V_S>(EVENT_ID0); WaitFlag<HardEvent::V_S>(EVENT_ID0);
        while (LoadScheduleWord(arrivals)!=4) {}
        row=next;
    }
}
}
#endif

extern "C" __global__ __aicore__ void v9_pure_prepare(GM_ADDR binding) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV { Prepare(reinterpret_cast<__gm__ PureBinding*>(binding),GetBlockIdx()); }
#endif
}
extern "C" __global__ __aicore__ void v9_pure_issue(GM_ADDR binding) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
#if KVIP_PURE_P8
        IssueP8(reinterpret_cast<__gm__ PureBinding*>(binding),GetBlockIdx());
#else
        Issue(reinterpret_cast<__gm__ PureBinding*>(binding),GetBlockIdx());
#endif
    }
#endif
}
