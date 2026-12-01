// SPDX-License-Identifier: Apache-2.0
// Scalar device-API shim: exercise the real ticket, assignment, private SQ and error paths.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstring>
#include <vector>
#include "../terminal_two_row_native/resume.h"
#ifndef KVIP_FIXED_PRIVATE_PIPE
#define KVIP_FIXED_PRIVATE_PIPE 0
#endif
#define __aicore__
#define __simt_vf__
#define __gm__
#define LAUNCH_BOUND(n)
struct { uint32_t x; } threadIdx;
void asc_threadfence() {}
template<typename T> void asc_stcg(T* p,T v) {*p=v;}
template<typename T> T asc_ldcg(const T* p) {return *p;}
enum class HardEvent { V_S };
constexpr uint32_t EVENT_ID0=0;
template<HardEvent> void SetFlag(uint32_t) {}
template<HardEvent> void WaitFlag(uint32_t) {}
namespace Simt {
struct Dim3 { uint32_t x,y,z; };
template<auto fn,typename... T> void VF_CALL(Dim3 dims,T... args) {
    for (uint32_t i=0; i<dims.x; ++i) {threadIdx.x=i; fn(args...);}
}
}
namespace kvaf_device {
uint64_t* delayedLine=nullptr;
uint64_t generationToRelease=0;
uint32_t pollsLeft=0;
void CleanCacheLines(uint8_t* address,uint64_t){
    if (delayedLine && address==reinterpret_cast<uint8_t*>(delayedLine) && --pollsLeft==0) {
        delayedLine[4]=generationToRelease;
        delayedLine=nullptr;
    }
}
}
uint64_t ticks=0;
uint64_t GetSystemCycle(){return ++ticks;}
namespace pipeline_ab {struct Args {uint64_t context;};}
namespace terminal_runtime {
constexpr uint32_t kFlagWordsPerRow=1024;
struct Binding {uint64_t pipeline{},reserved[10]{},flags{},options{};};
uint32_t RowFlagOffset(uint32_t row){return 1024*row;}
}
struct TerminalRowSchedule {uint32_t order[32];};
// Delay the final Index worker across several polls in the row-owner case.
uint32_t* delayedIndex = nullptr;
uint32_t delayedReads = 0;
uint32_t LoadScheduleWord(uint32_t* w){
    if (w == delayedIndex && delayedReads) {
        --delayedReads;
        return *w - 1;
    }
    return *w;
}
namespace rotating {
struct Context {uint64_t rowOwners; uint32_t drains[32];};
void CompleteTerminalPrefetch(Context* c,uint32_t row){
    assert(!delayedIndex || !delayedReads);
    ++c->drains[row];
}
}
struct RowState {
    uint32_t slotBase{}, generation{}, priorSlots{}, priorJournalCount{}, scan{}, total{}, topError{},
        own{}, first{}, n{}, indexError{}, packError{};
    uint64_t head{};
    struct {uint32_t ends[4]{},count{};} batches;
    bool safe{};
};
struct Queue {
    bool poisoned{}, injectError{}, neverReady{};
    uint32_t delay{}, issued{}, consumed{};
    uint32_t sq_depth{4096}, cq_depth{64}, failCQ{}, wrongSQHead{};
    uint64_t last_error{}, sq{}, cq{};
    std::vector<uint64_t> heads;
};
struct Post {uint32_t pending{},error{},count{};uint64_t head{};};
std::array<Queue,128> queues;
std::array<Post,128> posts;
std::vector<uint32_t> firstWave;
uint32_t privateBinds = 0, privateSeenByAgent = 0, readyBeforePrivateCQ = 0;
bool slowPrivate = false;
std::array<uint32_t,32> prefetchProbes{};
namespace joint_tail {
struct Port {
    Queue* queue{};
    ::Post* post{};
    uint32_t id{};
    Queue* entity{};
    uint32_t Depth(){return queue->cq_depth;}
    uint64_t Key(){return id+1;}
    uint64_t Producer(){return queue->sq;}
    uint64_t Cursor(){return queue->cq;}
    uint64_t Invalid(){return 9;}
    uint64_t Timeout(){return 11;}
    uint64_t Failure(){return 13;}
    uint32_t Limit(){return 50;}
    void Issue(uint64_t head) {
        assert(post->pending < (KVIP_FIXED_PRIVATE_PIPE && Depth()>2 ? 2U : 1U) && head > queue->sq);
        if (queue->issued==0) firstWave.push_back(id);
        post->count=uint32_t(head-post->head);
        ++post->pending; ++queue->issued;
        queue->heads.push_back(head);
        queue->sq=head + (queue->wrongSQHead == queue->issued);
    }
    uint32_t Read(uint32_t slot) {
        assert(slot==queue->cq%Depth());
        uint32_t empty=uint32_t((queue->cq/Depth())&1)<<2;
        if (queue->delay) {--queue->delay; return empty;}
        if (queue->neverReady) return empty;
        return (queue->injectError || queue->failCQ == queue->consumed+1 ? 1U<<16 : 0) | (empty^4);
    }
    void Consume(uint64_t next,bool) {
        assert(post->pending && post->pending<Depth() && next==queue->cq+1);
        ++privateSeenByAgent;
        ++queue->consumed; queue->cq=next; --post->pending;
    }
};
void EarlyOwnPrefetch(rotating::Context* ctx,Saved& s) {
    if (s.row%3 && s.query==1 && Settled(s)) {
        if (slowPrivate && ++prefetchProbes[s.row] == 1) return;
        if (slowPrivate && privateSeenByAgent == 0) ++readyBeforePrivateCQ;
        rotating::CompleteTerminalPrefetch(ctx,s.row);s.prefetched=true;
    }
}
Port Bind(terminal_runtime::Binding*,rotating::Context*,uint32_t row,uint32_t q) {
    ++privateBinds;
    uint32_t i=row*4+q;
    return {&queues[i],&posts[i],i,&queues[i]};
}
}
#include "fixed_transport.h"

#if KVIP_FIXED_PRIVATE_PIPE
static void TestPrivatePipe(terminal_runtime::Binding& r, rotating::Context& ctx) {
    auto& queue = queues[0];
    for (uint32_t scenario=0; scenario<7; ++scenario) {
        queue={}; posts[0]={};
        queue.cq = 63;
        queue.sq = 4091;
        if (scenario==1) queue.cq_depth=2;
        if (scenario==2) queue.failCQ=1;
        if (scenario==3) queue.failCQ=2;
        if (scenario==4) queue.wrongSQHead=2;
        if (scenario==5) queue.sq_depth=20;
        if (scenario==6) posts[0].pending=1;
        RowState state{};
        state.safe=true; state.generation=12; state.head=queue.sq;
        state.own=20; state.batches.count=4;
        for (uint32_t b=0;b<4;++b) state.batches.ends[b]=(b+1)*5;
        fixed_post::Publish(&r,0,0,state);
        fixed_post::Job job{};
        auto& s=job.progress;
        assert(joint_tail::Begin(s,0,0));
        fixed_post::Start(job,&r,&ctx,true);
        for (unsigned i=0;!joint_tail::Settled(s) && i<16;++i) fixed_post::AdvancePrivatePipe(job);
        assert(joint_tail::Settled(s));
        fixed_post::Finish(job,&r,0);
        auto receipt=fixed_post::Response(&r,0,0);
        assert(receipt[10]==12 && receipt[12]==posts[0].pending);
        if (scenario>=5) {
            assert(s.error && queue.issued==0 && queue.consumed==0 && receipt[12]==(scenario==6));
            continue;
        }
        if (scenario==4) {
            assert(s.stop && s.error && queue.issued==2 && !queue.consumed && receipt[12]==2);
            continue;
        }
        uint32_t cap=scenario==1 ? 1 : 2;
        assert(receipt[13]==cap && (receipt[14]>>32)==cap && uint32_t(receipt[14])==cap);
        assert(receipt[15] && (scenario==1 ? receipt[3]<receipt[15] : receipt[15]<receipt[3]));
        uint32_t posted=scenario==2 ? 2 : scenario==3 ? 3 : 4;
        assert(queue.issued==posted && queue.consumed==posted && receipt[12]==0);
        assert(s.success==posted-uint32_t(scenario==2 || scenario==3));
        assert(s.error==((scenario==2 || scenario==3) ? job.port.Failure() : 0));
        for (uint32_t b=0;b<posted;++b) assert(queue.heads[b]==state.head+state.batches.ends[b]);
    }
}
#endif
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
static void TestTokenCredit() {
    const uint32_t sizes[] = {80, 70, 156, 23};
    auto init = [&](fixed_post::Job* jobs) {
        for (uint32_t i=0;i<4;++i) {
            queues[i]={};
            posts[i]={};
            jobs[i]={};
            auto& j=jobs[i];
            static_cast<joint_tail::Port&>(j.port)=joint_tail::Bind(nullptr,nullptr,0,i);
            assert(joint_tail::Begin(j.progress,0,i));
            assert(joint_tail::Arm(j.progress,0,0,1,&sizes[i],sizes[i],false,1,j.port.Key()));
        }
    };
    fixed_post::Job jobs[4]{};
    fixed_post::PrivateTokenCredit c{};
    auto step = [&](uint32_t i) { c.Advance(jobs[i].progress,jobs[i].port,1U<<i); };
    init(jobs);
    step(0); step(1); step(2); step(3);
    assert(c.pending==103 && c.sent==103 && c.deferred==6 && c.solo==0);
    step(0); step(2); step(3); step(2);
    assert(c.pending==156 && c.solo==1 && c.peak==156);
    step(1); step(2); step(1); step(1);
    assert(!c.pending && c.sent==329 && c.returned==329 && c.posts==4 && c.receipts==4);

    init(jobs);
    c={};
    step(0); step(3);
    queues[0].neverReady=true;
    for (unsigned i=0;i<jobs[0].port.Limit();++i) step(0);
    assert(c.stopped && c.pending==103 && !c.returned && jobs[0].progress.error==11);
    step(1); step(2); step(3);
    assert(c.pending==80 && c.returned==23 && c.sent==103);
    assert(!jobs[1].progress.issued && jobs[1].progress.error && jobs[2].progress.error);
    assert(queues[3].consumed==1 && !jobs[3].progress.error);

    init(jobs);
    c={};
    queues[0].injectError=true;
    step(0); step(0);
    assert(!c.stopped && !c.pending && c.returned==80 && jobs[0].progress.error==13);
    step(1); step(1);
    assert(c.sent==150 && c.returned==150 && !jobs[1].progress.error);
}
#endif
#if KVIP_FIXED_READY_PAIR
// Simulate a delayed whole-row prefetch or private CQ by withholding its completion flag.
// Selection only coordinates the team; the ordinary retirement path still handles errors.
static void TestPairChoice(terminal_runtime::Binding& r) {
    const uint32_t rows[]{11, 3};
    constexpr uint32_t gen = 78;
    constexpr uint32_t originalError = 0x206;
    RowState states[2]{};
    for (uint32_t scenario = 0; scenario < 9; ++scenario) {
        fixed_post::Reset(&r);
        const bool emptyPair = scenario == 5;
        for (uint32_t side = 0; side < 2; ++side) {
            auto& s = states[side];
            s = {};
            s.generation = gen + side;
            s.priorSlots = 12;
            s.total = emptyPair ? 12 : 20;
            s.own = emptyPair ? 0 : 2;
            s.topError = originalError;
            s.batches.count = emptyPair ? 0 : 1;
            s.batches.ends[0] = s.own;
            s.safe = true;
            for (uint32_t q = 0; q < 4; ++q) {
                // An empty, safe Q receives no response until its owner rejoins.
                auto state = s;
                if (q == 2 && side == 1) { state.own = 0; state.batches.count = 0; }
                if (scenario == 8 && side == 0 && q == 3) {
                    state.own = 0;
                    state.batches.count = 0;
                    state.safe = false;
                }
                fixed_post::Publish(&r, rows[side], q, state, emptyPair && side == 0 && q == 0);
                auto line = fixed_post::Response(&r, rows[side], q);
                line[0] = state.own ? 1 : 0;
                line[1] = 0;
                line[10] = s.generation;
            }
            fixed_post::PrefetchCompletion(&r, rows[side])[4] = s.generation;
        }
        uint32_t expected = 0;
        auto pending = fixed_post::Response(&r,rows[0],3);
        if (scenario == 1) { pending[0] = 0; expected = 1; }
        if (scenario == 2) { pending[10] = gen-1; expected = 1; }
        if (scenario == 3) { fixed_post::PrefetchCompletion(&r,rows[0])[4] = gen-1; expected = 1; }
        if (scenario == 4) { pending[1] = 13; }
        if (scenario == 7) {
            // A valid response cannot consume an old preparation ticket.
            fixed_post::Request(&r,rows[0],3)[8] = gen-1;
            expected = 1;
        }
        if (scenario == 8) {
            // An unsafe empty Q must publish its error response before retiring.
            expected = 1;
        }
        if (scenario == 6) {
            // The leader can wait for the second row while the first is unready.
            pending[0] = 0;
            auto completion = fixed_post::PrefetchCompletion(&r,rows[1]);
            completion[4] = gen;
            kvaf_device::delayedLine = completion;
            kvaf_device::generationToRelease = gen+1;
            kvaf_device::pollsLeft = 3;
            expected = 1;
        }
        if (emptyPair) {
            // With no newly reserved slot, retain the original order even if both row drains are late.
            for (auto row : rows) fixed_post::PrefetchCompletion(&r,row)[4] = 0;
        }
        for (uint32_t q = 0; q < 4; ++q) {
            assert(fixed_post::FirstSide(&r,rows,q,states) == expected);
        }
        const uint64_t packed = fixed_post::Request(&r,rows[0],0)[14];
        assert(uint32_t(packed) == originalError && !kvaf_device::delayedLine);
        if (scenario == 4) assert(pending[1] == 13);
    }
}
#endif

int main() {
    alignas(128) std::array<uint64_t,(257+32+8)*16> scratch{};
    // Use a nonidentity schedule and SQ/CQ cursors near wrap.
    TerminalRowSchedule schedule{};
    rotating::Context ctx{};
    pipeline_ab::Args a{uint64_t(&ctx)};
    terminal_runtime::Binding r{};
    r.pipeline=uint64_t(&a);r.reserved[7]=uint64_t(scratch.data());r.reserved[1]=uint64_t(&schedule);
    std::array<uint32_t,32*1024> flags{};
    r.flags=uint64_t(flags.data()); r.options=1; r.reserved[8]=1;
    for(uint32_t t=0;t<32;++t)schedule.order[t]=(t*11)%32;
#if KVIP_FIXED_READY_PAIR
    TestPairChoice(r);
#endif
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
    TestTokenCredit();
#endif
#if KVIP_FIXED_PRIVATE_PIPE
    TestPrivatePipe(r,ctx);
#endif
    for(uint32_t run=0;run<6;++run) {
        const bool clocks=run%2;
        slowPrivate=run==5;
        scratch[1]=clocks;
        fixed_post::Reset(&r);
        assert(bool(scratch[0])==bool(clocks) && scratch[1]==clocks);
        std::array<RowState,128> states{};
        for(uint32_t i=0;i<128;++i) {
            auto row=i/4,q=i%4;
            auto &s=states[i]; auto &queue=queues[i];
            // Failures live in a separate pass so the success-only cases cover every Q.
            queue={};queue.sq=2345+i*3;queue.cq=63+i;queue.delay=slowPrivate ? 22 : i%4+1;
            queue.poisoned=run==3 && i==9;
            queue.injectError=run==3 && i==17;
            queue.neverReady=run==3 && i==33;
            posts[i]={};
            if(run==4 && i==5) queue.poisoned=true;
            if (queue.poisoned || (run==4 && i==9)) posts[i].pending=1;
            posts[i].error=91;
            s.safe=true;s.generation=100+run;s.head=queue.sq;
            s.slotBase=7*i;
            s.batches.count=run==4 ? 0 : slowPrivate ? uint32_t(q!=1) : i%5; s.own=4*s.batches.count;
            for(uint32_t k=0;k<s.batches.count;++k)s.batches.ends[k]=4*(k+1);
            flags[terminal_runtime::RowFlagOffset(row)+(12+q)*32+30]=s.generation;
            assert(!fixed_post::Flag(fixed_post::Request(&r,row,q)));
            assert(!fixed_post::Flag(fixed_post::Response(&r,row,q)));
            fixed_post::Publish(&r,row,q,s);
        }
        auto oldDrains=ctx.drains[0];
        privateBinds=0;
        for(uint32_t agent=0;agent<KVIP_FIXED_POST_CORES;++agent) {
            privateSeenByAgent=0;
            fixed_post::Serve(&r,agent,agent);
        }
#if KVIP_FIXED_ROW_PREFETCH
        assert(readyBeforePrivateCQ==0);
        std::array<bool,64> owners{};
        for (uint32_t team=0; team<16; ++team) {
            for (uint32_t side=0; side<2; ++side) {
                const uint32_t row=schedule.order[side ? 31-team : team];
                const uint32_t core=fixed_post::PrefetchCore(team,side);
                assert(core>=KVIP_FIXED_POST_CORES && core<owners.size() && !owners[core]);
                owners[core]=true;
                assert(ctx.drains[row]==oldDrains);
                auto record=scratch.data()+(257+row)*16;
                assert(record[4]==0);
                delayedIndex=&flags[terminal_runtime::RowFlagOffset(row)+(12+3)*32+30];
                delayedReads=3;
                fixed_post::DrainIndexedRow(&r,&ctx,row,states[4*row].generation,core);
                assert(delayedReads==0 && ctx.drains[row]==oldDrains+1);
                delayedIndex=nullptr;
                if (clocks) {
                    assert(record[0]==states[4*row].generation && record[1]==core+1);
                    assert(record[2] && record[2]<=record[3]);
                }
                assert(record[4]==states[4*row].generation);
            }
        }
#else
        if (slowPrivate) assert(readyBeforePrivateCQ>0);
#endif
        // Count only transport-core binds before the original Qs rejoin Index.
        assert(privateBinds==(run==4 ? 0U : slowPrivate ? 96U : 102U));
        for(uint32_t t=0;t<32;++t) {
            uint32_t row=schedule.order[t];
            assert(ctx.drains[row]==oldDrains+1);
            for(uint32_t q=0;q<4;++q) {
                uint32_t i=row*4+q;auto& src=states[i];auto& queue=queues[i];
                auto line=fixed_post::Response(&r,row,q);
                joint_tail::Saved saved{};
#if KVIP_FIXED_ROW_PREFETCH
                if (q==1) {
                    // The consumer must ignore a still-visible prior generation, even on an empty private Q.
                    kvaf_device::delayedLine=fixed_post::PrefetchCompletion(&r,row);
                    kvaf_device::delayedLine[4]=src.generation-1;
                    kvaf_device::generationToRelease=src.generation;
                    kvaf_device::pollsLeft=3;
                }
#endif
                fixed_post::LoadSettled(&r,row,q,src,saved);
                assert(!kvaf_device::delayedLine);
                assert(joint_tail::Settled(saved) && line[0]==1 && line[10]==src.generation);
                assert(saved.prefetched==(q==1));
                assert(fixed_post::Request(&r,row,q)[15]==src.slotBase);
                if(queue.poisoned || (run==4 && i==9)) {
                    assert(saved.error==9 && saved.issued==1 && saved.seen==0);
                    assert(line[5]==0 && line[6]==0 && line[12]==1 && queue.issued==0);
                    continue;
                }
                assert(saved.issued==queue.issued && saved.seen==queue.consumed);
                assert(posts[i].error==0);
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
                // A stranded credit on the same owner cancels other unissued work.
                if (run==3 && saved.error==9 && saved.issued==saved.seen) continue;
#endif
                const uint32_t initial=KVIP_FIXED_PRIVATE_PIPE ? std::min(src.batches.count,2U) : 1U;
                if(queue.injectError){assert(saved.error==13 && saved.seen==initial && !saved.success);continue;}
                if(queue.neverReady){assert(saved.error==11 && saved.issued==initial && !saved.seen);continue;}
                assert(!saved.error && saved.success==src.batches.count);
                for(uint32_t k=0;k<queue.heads.size();++k)
                    assert(queue.heads[k]==src.head+src.batches.ends[k]);
                auto team=std::min(t,31-t);
                assert(line[5] == (src.own ? 1+(team+q)%KVIP_FIXED_POST_CORES : 0));
#if KVIP_FIXED_PRIVATE_PIPE
                assert(line[13]==initial && uint32_t(line[14])==initial);
                assert((line[14]>>32)==(src.own ? 2U : 0U));
                assert(bool(line[15])==(clocks && src.batches.count>=2));
#endif
                if(clocks && src.own) {
                    assert(line[2]<line[3] && line[3]<=line[4] &&
                           line[2]<=line[8] && line[8]<line[4]);
                } else assert(!line[2] && !line[3] && !line[4] && !line[8]);
            }
        }
    }
}
