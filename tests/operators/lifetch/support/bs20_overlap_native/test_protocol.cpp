// SPDX-License-Identifier: Apache-2.0
// Exercise the very same lookahead loop and prefix positions as the AIV TU.
#include <cassert>
#include <cstdint>
#include <vector>
#include <iostream>
#define __gm__
#define __aicore__
struct KvafBatchGetDirectUrmaEntity {uint32_t cq_depth=8,sq_depth=256;};
struct KvafBatchGetQueueState {uint64_t sq_producer_index=0,cq_consumer_index=0,last_error=0;bool poisoned=false;};
struct KvafBatchGetCoreStatus {uint64_t error=0, count=0, completed=0;};
struct KvafExecuteBatchGetKernelArgs {uintptr_t channel_entity,queue_state,core_status;};
struct FinalPost {uint64_t head;uint32_t count,pending,error;};
struct TerminalBatches {uint32_t ends[4],count;};
struct Result {uint64_t error;uint32_t completed;};
struct Actions {int fail, timeout;uint32_t issued,observed,peak;std::vector<uint64_t> bells;};
static Actions log_;
static constexpr uint64_t bad=23,late=37;
namespace kvaf_device {
constexpr uint64_t kInvalidArgs=87;
void WriteStatus(KvafBatchGetCoreStatus* s,uint64_t e,uint32_t n,uint32_t done,uint64_t,uint64_t,uint64_t,uint32_t){
    *s={e,n,done};
}
void CleanCacheLines(uint8_t*,uint32_t){}
}
void PublishTerminalPrefix(const KvafExecuteBatchGetKernelArgs* a,const KvafBatchGetDirectUrmaEntity*,uint64_t head){
    auto* q=reinterpret_cast<KvafBatchGetQueueState*>(a->queue_state);
    assert(head>q->sq_producer_index);
    q->sq_producer_index=head;
    log_.bells.push_back(head);
    ++log_.issued;
    log_.peak=std::max(log_.peak,log_.issued-log_.observed);
    assert(log_.peak<=2);
}
Result DrainQueue(const KvafBatchGetDirectUrmaEntity*,KvafBatchGetQueueState* q,uint32_t n){
    assert(n==1 && log_.issued>log_.observed);
    const int pos=int(log_.observed);
    if(pos==log_.timeout)return {late,0};
    ++log_.observed;
    ++q->cq_consumer_index;
    return pos==log_.fail?Result{bad,0}:Result{0,1};
}
uint64_t CompleteTerminalPost(const KvafExecuteBatchGetKernelArgs*, FinalPost*,const TerminalBatches&,uint64_t){return 77;}
#include "ahead.h"
int main(){
    unsigned count=0;
    for(uint64_t head:{0UL,255UL,511UL})for(unsigned n=2;n<=4;++n)
    for(int fail=-1;fail<int(n);++fail)for(int timeout=-1;timeout<int(n);++timeout){
        const TerminalBatches batches={{2,10,17,24},n};
        KvafBatchGetDirectUrmaEntity e;KvafBatchGetQueueState q;
        q.sq_producer_index=head+2;q.cq_consumer_index=7;
        KvafBatchGetCoreStatus s;
        KvafExecuteBatchGetKernelArgs a{uintptr_t(&e),uintptr_t(&q),uintptr_t(&s)};
        FinalPost p{head,2,1,0};log_={fail,timeout,1,0,1,{head+2}};
        const auto rc=CompleteWithLookahead(&a,&p,batches,head);
        assert(!log_.bells.empty());
        for(unsigned i=0;i<log_.issued;++i)assert(log_.bells[i]==head+batches.ends[i]);
        if(fail>=0 && int(log_.observed)>fail)assert(int(log_.issued)<=fail+2);
        assert(q.cq_consumer_index==7+log_.observed && p.pending==log_.issued-log_.observed);
        assert(s.completed==log_.observed-(fail>=0 && int(log_.observed)>fail));
        assert(s.count==batches.ends[log_.issued-1] && s.error==rc && p.error==rc && q.poisoned==bool(rc));
        if(fail==-1 && timeout==-1)assert(log_.issued==n && p.pending==0 && !rc);
        if(rc) {
            const auto priorPending=p.pending;
            const auto priorConsumer=q.cq_consumer_index, priorProducer=q.sq_producer_index;
            assert(RejectTerminalPost(&a,&p)==rc && s.completed==0 && s.count==0);
            assert(p.pending==priorPending && priorConsumer==q.cq_consumer_index && priorProducer==q.sq_producer_index);
        }
        ++count;
    }
    std::cout << "PASS " << count << " exact ordered prefix/error/timeout/CQ ownership cases\n";
}
