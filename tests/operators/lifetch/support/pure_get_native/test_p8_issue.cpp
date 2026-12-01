// SPDX-License-Identifier: Apache-2.0
// Drive the actual P8 polling loop with independent per-Q FIFO receipts.
#include "../terminal_two_row_native/resume.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__
struct KvafBatchGetQueueState {
    uint64_t sq_producer_index{}, cq_consumer_index{}, completed_batch_count{}, last_error{}, poisoned{};
};
struct KvafBatchGetDirectUrmaEntity {
    uint64_t cq_va{}, cqe_size{}, cq_db_va{};
    uint32_t cq_depth{};
};
struct KvafExecuteBatchGetKernelArgs {uint64_t queue_state{},channel_entity{};};
struct PureBinding {uint64_t args,prepared,plan,routes,receipts,arrivals,failed,credit;};
struct Ring {
    std::vector<uint64_t> ends;
    uint32_t seen{}, tries{};
    int failure{};
};
constexpr uint32_t kFusedCqPollMultiplier=1;
namespace kvaf_device {
constexpr uint32_t kMaxCqPolls=12, kCqTimeout=11, kInvalidArgs=9, kCqError=13;
void CleanCacheLines(uint8_t*,uint64_t){}
}
static uint64_t clockTick;
uint64_t GetSystemCycle(){return ++clockTick;}
uint32_t LoadScheduleWord(uint32_t* p){return *p;}
namespace rotating {
void PublishTerminalPrefix(KvafExecuteBatchGetKernelArgs* a, KvafBatchGetDirectUrmaEntity* e,uint64_t head){
    auto q=reinterpret_cast<KvafBatchGetQueueState*>(a->queue_state);
    auto ring=reinterpret_cast<Ring*>(e->cq_va);
    assert(head>q->sq_producer_index && ring->ends.size()-ring->seen<e->cq_depth-1);
    q->sq_producer_index=head;
    ring->ends.push_back(head);
}
}
struct CqAccess {
    uint8_t* va;
    uint64_t entry;
    uint32_t* db;
    KvafBatchGetQueueState* q;
    uint32_t Read(uint32_t slot){
        auto r=reinterpret_cast<Ring*>(va);
        const uint32_t depth=uint32_t(entry);
        assert(slot==q->cq_consumer_index%depth && r->seen<r->ends.size());
        const uint32_t empty=4*((q->cq_consumer_index/depth)%2);
        if(++r->tries%3 || r->failure==2)return empty;
        return (empty^4) | (r->failure==1 && !r->seen ? 1U<<16 : 0U);
    }
    void Commit(uint64_t next){
        auto r=reinterpret_cast<Ring*>(va);
        assert(next==q->cq_consumer_index+1);
        ++r->seen;
        q->cq_consumer_index=next;
    }
};
#include "p8_issue.h"

static void run(uint32_t credit,uint32_t cqDepth,int failure){
    std::array<KvafBatchGetQueueState,128> qs{};
    std::array<KvafBatchGetDirectUrmaEntity,128> entities{};
    std::array<KvafExecuteBatchGetKernelArgs,128> args{};
    std::array<Ring,128> rings{};
    std::array<std::array<uint64_t,32>,128> stamps{};
    std::array<std::array<uint32_t,8>,128> plans{};
    std::array<uint32_t,32> route{};
    uint32_t failed=0;
    for(unsigned i=0;i<32;++i)route[i]=(9*i+3)%32;
    for(unsigned i=0;i<128;++i){
        qs[i].sq_producer_index=731+i;qs[i].cq_consumer_index=15+i;
        entities[i]={uint64_t(&rings[i]),cqDepth,0,cqDepth};
        args[i]={uint64_t(&qs[i]),uint64_t(&entities[i])};
        auto& rec=stamps[i];rec[0]=qs[i].sq_producer_index;rec[1]=qs[i].cq_consumer_index;
        auto& p=plans[i];p[2]=i%5;
        for(unsigned k=0;k<p[2];++k)p[3+k]=p[1]+=2*k+3;
    }
    // Row 3, Q0 is owner 0's first queue; use Q1 of row 3 for a four-cut fault.
    rings[14].failure=failure;
    PureBinding cfg{uint64_t(args.data()),0,uint64_t(plans.data()),uint64_t(route.data()),
                    uint64_t(stamps.data()),0,uint64_t(&failed),credit};
    for(unsigned a=0;a<8 && !failed;++a)IssueP8(&cfg,a);
    if(failure){
        assert(failed==1 && qs[14].poisoned && qs[14].last_error==(failure==1?13:11));
        assert(rings[14].ends.size()==2 && rings[14].seen==(failure==1?2U:0U));
        return;
    }
    for(unsigned t=0;t<16;++t)for(unsigned s=0;s<2;++s)for(unsigned q=0;q<4;++q){
        unsigned i=4*route[2*t+s]+q, n=plans[i][2];
        const auto& r=stamps[i];
        assert(r[24]==1+(t+q)%8 && r[25]==std::min(credit,cqDepth-1));
        assert(r[6]==n && !r[7] && r[4]-r[0]==plans[i][1] && r[5]-r[1]==n);
        for(unsigned k=0;k<n;++k){
            assert(rings[i].ends[k]==r[0]+plans[i][3+k]);
            assert(r[8+3*k]<r[9+3*k] && r[9+3*k]<r[10+3*k]);
            if(k>=r[25])assert(r[8+3*k]>=r[10+3*(k-r[25])]);
        }
        if(n>=2)assert((r[12]<r[10])==(r[25]==2));
    }
}
int main(){
    run(1,8,0);run(2,8,0);run(2,2,0);run(2,8,1);run(2,8,2);
}
