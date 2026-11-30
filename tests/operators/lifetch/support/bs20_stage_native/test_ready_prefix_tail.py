# SPDX-License-Identifier: Apache-2.0
"""Exercise the generated original tail's prefetch accounting and its first private CQ timestamp."""
from pathlib import Path
import subprocess

from ready_prefix_tail import install
from test_clock_protocol import function

SRC = Path(__file__).resolve().parent
OP = SRC.parents[4] / "csrc/operators/lightning_indexer_with_fetch/op_kernel"


def test_split_receipts_and_first_private_success(tmp_path):
    install(OP, SRC, tmp_path)
    step = function((tmp_path / "fine_progress.h").read_text(), "__aicore__ inline void Step(")
    code = CPP.replace("/*STEP*/", step)
    (tmp_path / "test.cpp").write_text(code)
    binary = tmp_path / "test"
    subprocess.run(["c++", "-std=c++17", "-I", str(SRC.parent / "terminal_two_row_native"),
                    str(tmp_path / "test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


CPP = r"""
#include <cassert>
#include <cstdint>
#include "resume.h"
#define __aicore__
#define __gm__
#define V9_SIMULATION 0
#define V9_UBMEM 0
uint64_t ticks=0; unsigned doorbells=0;
uint64_t GetSystemCycle(){return ++ticks;}
void st_dev(uint32_t val,uint32_t* db,int){*db=val;++doorbells;}
struct KvafBatchGetQueueState{uint64_t cq_consumer_index,sq_producer_index,completed_batch_count,last_error;};
struct KvafBatchGetDirectUrmaEntity{uint64_t cq_va,cq_db_va;uint32_t cqe_size,cq_depth;};
struct KvafExecuteBatchGetKernelArgs{uint64_t core_status,channel_entity,queue_state,pad[11];};
struct KvafBatchGetCoreStatus{uint64_t completed_batch_count,result;};
struct Context{uint64_t args,rows;};
struct Row{uint32_t pending,error,requests,epochCount[4];};
namespace kvaf_device {
constexpr uint32_t kMaxCqPolls=5,kCqConsumerMask=255,kCqeProbeBytes=4;
constexpr uint64_t kInvalidArgs=1,kCqTimeout=2,kCqError=3;
void CleanCacheLines(uint8_t*,uint32_t){}
void WriteStatus(KvafBatchGetCoreStatus* s,uint64_t err,uint64_t,uint64_t done,
                 uint64_t,uint64_t,uint64_t,uint64_t){s->result=err;s->completed_batch_count=done;}
}
namespace rotating {}
using namespace rotating;
#include "staged_fetch_worker.h"
void drain(uint64_t actualEarly,uint32_t pending,bool badCQ,uint64_t expectedError,uint64_t expectedDone) {
    // Four completions starting at 6 span CQ slots 6,7 and 0,1 of the next generation.
    uint32_t ring[8]{},db=77;ring[6]=ring[7]=4;
    uint64_t initial=10-pending;if(badCQ)ring[initial%8]|=1U<<16;
    KvafBatchGetQueueState queue{initial,999,42+actualEarly,0};
    KvafBatchGetDirectUrmaEntity e{uint64_t(ring),uint64_t(&db),4,8};
    KvafBatchGetCoreStatus status{actualEarly,0};
    KvafExecuteBatchGetKernelArgs a{uint64_t(&status),uint64_t(&e),uint64_t(&queue),{}};
    Row row{pending,0,50,{5,5,5,5}};Context ctx{uint64_t(&a),uint64_t(&row)};
    doorbells=0;
    CompletePrefetch(&ctx,0,false);
    assert(status.result==expectedError && status.completed_batch_count==expectedDone);
    assert(row.error==expectedError && queue.last_error==expectedError);
    assert(queue.completed_batch_count==42+actualEarly+(badCQ?0:pending));
    assert(queue.cq_consumer_index==(badCQ?initial+1:10) && queue.sq_producer_index==999);
    assert(doorbells==(pending?1:0));if(doorbells)assert(db==queue.cq_consumer_index);
    assert(row.pending==(expectedError?pending:0));
}
struct Port {
    uint64_t cursor{},reads{},post{};bool ready{};
    uint64_t Key(){return 17;}uint32_t Depth(){return 256;}uint64_t Cursor(){return cursor;}
    uint32_t Read(uint32_t){++reads;return ready?4:0;}uint32_t Limit(){return 400;}
    uint64_t Timeout(){return 2;}uint64_t Invalid(){return 1;}uint64_t Failure(){return 3;}
    uint64_t Producer(){return post;}void Issue(uint64_t n){post=n;}
    void Consume(uint64_t v,bool success){assert(success);cursor=v;}
};
struct Pair {
    joint_tail::Saved saved[2]{};
    Port port[2]{};uint32_t refillMask{};uint64_t* clock[2]{},firstSeen[2]{};
    /*STEP*/
};
void privateClock(unsigned n) {
    Pair p{};auto& s=p.saved[0];auto& port=p.port[0];uint64_t ts[32]{};p.clock[0]=ts;
    const uint32_t ends[4]={3,4,9,11};
    joint_tail::Begin(s,0,1);port.post=n?ends[0]:0;
    assert(joint_tail::Arm(s,0,0,n,ends,n?ends[n-1]:0,n!=0,1,17));
    ts[4]=GetSystemCycle();p.Step(0);assert(!p.firstSeen[0]);
    if(!n)return;
    uint64_t first=0;
    for(unsigned i=0;i<n;++i){
        port.ready=true;p.Step(0);if(!i)first=p.firstSeen[0];
        assert(first>ts[4] && first==p.firstSeen[0]);
        if(i+1<n)assert(!ts[23]);else assert(ts[23]>=first);
        port.ready=false;p.Step(0);assert(p.firstSeen[0]==first);
    }
}
int main(){
    for(unsigned k=0;k<=4;++k)drain(k,4-k,false,0,4);
    drain(2,2,true,3,2);        // A subsequent error cannot turn prior successes into four.
    drain(3,2,false,1,2);       // A stale early count must not be accepted as valid completion.
    drain(UINT64_MAX,4,false,1,4);
    privateClock(0);privateClock(1);privateClock(4);
}
"""
