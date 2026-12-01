// SPDX-License-Identifier: Apache-2.0
// The paired runs share the exact Q images, cuts, eight owners and polling loop.
// Every SQ has been prepared; the measured interval contains no upstream gates.
struct GetPort {
    __gm__ KvafExecuteBatchGetKernelArgs* args;
    __gm__ KvafBatchGetDirectUrmaEntity* ent;
    __gm__ KvafBatchGetQueueState* queue;
    __gm__ uint64_t* stamps;
    uint32_t issued{}, seen{};
    __aicore__ inline uint64_t Key(){return args->queue_state;}
    __aicore__ inline uint64_t Producer(){return queue->sq_producer_index;}
    __aicore__ inline uint32_t Depth(){return ent->cq_depth;}
    __aicore__ inline uint64_t Cursor(){return queue->cq_consumer_index;}
    __aicore__ inline CqAccess Access(){
        return {reinterpret_cast<__gm__ uint8_t*>(ent->cq_va),ent->cqe_size,
                reinterpret_cast<__gm__ uint32_t*>(ent->cq_db_va),queue};
    }
    __aicore__ inline uint32_t Read(uint32_t slot){return Access().Read(slot);}
    __aicore__ inline uint32_t Limit(){return kvaf_device::kMaxCqPolls*kFusedCqPollMultiplier;}
    __aicore__ inline uint64_t Timeout(){return kvaf_device::kCqTimeout;}
    __aicore__ inline uint64_t Invalid(){return kvaf_device::kInvalidArgs;}
    __aicore__ inline uint64_t Failure(){return kvaf_device::kCqError;}
    __aicore__ inline void Issue(uint64_t next){
        stamps[8+3*issued]=GetSystemCycle();
        rotating::PublishTerminalPrefix(args,ent,next);
        stamps[9+3*issued]=GetSystemCycle();
        ++issued;
    }
    __aicore__ inline void Consume(uint64_t next,bool ok){
        stamps[10+3*seen]=GetSystemCycle();
        if(!seen) stamps[26]=issued;
        Access().Commit(next);
        if(ok) ++queue->completed_batch_count;
        ++seen;
    }
};

__aicore__ inline void IssueP8(__gm__ PureBinding* cfg,uint32_t owner) {
    auto route=reinterpret_cast<__gm__ uint32_t*>(cfg->routes);
    auto failed=reinterpret_cast<__gm__ uint32_t*>(cfg->failed);
    struct Job { joint_tail::Saved saved; GetPort port; };
    Job jobs[16]{};
    uint32_t used=0;
    const bool aborted=LoadScheduleWord(failed)!=0;
    for(uint32_t team=0;team<16;++team) {
        const uint32_t q=(owner+8-team%8)%8;
        if(q>=4) continue;
        for(uint32_t side=0;side<2;++side) {
            auto& job=jobs[used++];
            auto& s=job.saved;
            auto& p=job.port;
            const uint32_t row=route[2*team+side],i=4*row+q;
            p.args=reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(cfg->args)+i;
            p.ent=reinterpret_cast<__gm__ KvafBatchGetDirectUrmaEntity*>(p.args->channel_entity);
            p.queue=reinterpret_cast<__gm__ KvafBatchGetQueueState*>(p.args->queue_state);
            p.stamps=reinterpret_cast<__gm__ uint64_t*>(cfg->receipts)+32*i;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.stamps),256);
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.queue),sizeof(*p.queue));
            auto plan=reinterpret_cast<__gm__ uint32_t*>(cfg->plan)+8*i;
            uint32_t ends[4];
            for(uint32_t k=0;k<4;++k) ends[k]=plan[3+k];
            const uint32_t credit=p.Depth()>2 ? uint32_t(cfg->credit) : 1;
            joint_tail::Begin(s,row,q);
            if(aborted || p.Producer()!=p.stamps[0] || p.Cursor()!=p.stamps[1] ||
               !joint_tail::Arm(s,p.Producer(),p.Cursor(),plan[2],ends,plan[1],false,credit,p.Key())) {
                s.phase=joint_tail::Phase::Prepared; s.error=p.Invalid(); s.stop=true;
            }
            p.stamps[24]=owner+1;
            p.stamps[25]=credit;
            p.stamps[26]=0;
        }
    }
    uint32_t active=0xffffU;
    while(active) {
        for(uint32_t scan=active;scan;scan&=scan-1) {
            const uint32_t j=__builtin_ctz(scan);
            auto& p=jobs[j].port;
            auto& s=jobs[j].saved;
            const bool prime=!s.stop && !s.error && s.issued<s.count && s.issued<s.credit;
            if(!prime) joint_tail::PollOne(s,p);
            if(joint_tail::PostOne(s,p) && p.Producer()!=s.sqHead+s.ends[s.issued-1]) {
                s.error=p.Invalid(); s.stop=true;
            }
            if(!joint_tail::Settled(s)) continue;
            p.stamps[4]=p.Producer(); p.stamps[5]=p.Cursor();
            p.stamps[6]=s.success; p.stamps[7]=s.error;
            if(s.error) {
                p.queue->last_error=s.error; p.queue->poisoned=1; *failed=1;
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(failed),4);
            }
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.queue),sizeof(*p.queue));
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.stamps),256);
            active&=~(1U<<j);
        }
    }
}
