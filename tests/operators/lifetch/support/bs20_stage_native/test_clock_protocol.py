# SPDX-License-Identifier: Apache-2.0
"""Exercise the generated AIV poll/consume and private doorbell logic with delayed CQs."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

from clock_overlay import install
from prepare_stages import prepare


def function(source, signature):
    start = source.index(signature)
    begin = source.index("{", start)
    level = 0
    for end in range(begin, len(source)):
        level += (source[end] == "{") - (source[end] == "}")
        if not level:
            return source[start:end + 1]
    raise AssertionError(signature)


def test_private_and_prefetch_receipts():
    source = Path(__file__).resolve().parent
    support = source.parent
    base = support.parents[3] / "csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal"
    with TemporaryDirectory() as folder:
        out = Path(folder)
        shutil.copyfile(support / "terminal_batch_clock_native/device-clock.patch", out / "stage_batch_clock.patch")
        shutil.copyfile(source / "fine_progress.h", out / "fine_progress.h")
        shutil.copyfile(support / "terminal_two_row_native/device.h", out / "device.h")
        build = out / "build"
        build.mkdir()
        prepare(base, build, 24)
        install(base, out, build)
        row = (build / "row_kernel.h").read_text()
        stages = (build / "stage_rows.h").read_text()
        for implementation in (row, stages):
            assert "extra[8]=ts[15];extra[9]=ts[4];" in implementation
        assert "CompleteTerminalPostClock(args,post,batches,originalHead,extra,observed)" in row
        worker = (build / "staged_fetch_worker.h").read_text()
        assert "DrainQueue(entity,queue,pending,clocks ? clocks+4 : nullptr)" in worker
        assert "if(q==1)" in row and "::CompletePrefetch(ctx,b,false,nullptr,nullptr,nullptr,extra+24)" in row
        device = (build / "device.h").read_text()
        assert "if(s.query==1 && !s.prefetched)" in device
        assert "::CompletePrefetch(c,s.row,false,nullptr,nullptr,nullptr,p.trace+24)" in device
        port = function(device, "struct Port") + ";"
        step = function((build / "fine_progress.h").read_text(), "__aicore__ inline void Step(")
        drain = worker[worker.index("namespace rotating {"):worker.index("#undef V9_CQ_INLINE")]
        exercise = CPP.replace("/*DRAIN*/", drain).replace("/*PORT*/", port).replace("/*STEP*/", step)
        (out / "check.cpp").write_text(exercise)
        subprocess.run(["c++", "-std=c++17", "-I", str(support / "terminal_two_row_native"),
                        str(out / "check.cpp"), "-o", str(out / "check")], check=True)
        subprocess.run([str(out / "check")], check=True)



def test_long_row_device_plans(tmp_path):
    source = Path(__file__).resolve().parent
    support = source.parent
    base = support.parents[3] / "csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal"
    for name, path in (("stage_batch_clock.patch", support / "terminal_batch_clock_native/device-clock.patch"),
                       ("fine_progress.h", source / "fine_progress.h"),
                       ("device.h", support / "terminal_two_row_native/device.h")):
        shutil.copyfile(path, tmp_path / name)
    # Reconfigure the same target: the control must not retain a candidate plan.
    build = tmp_path / "build"
    build.mkdir()
    for batches, shape in [(1, "original"), (2, "original"), (3, "quarter"), (3, "original"), (4, "original")]:
        prepare(base, build, 32, final_batches=batches, final_shape=shape)
        native = (build / "terminal_transport.h").read_text()
        plan = function(native, "__aicore__ inline TerminalBatches PlanTerminalBatches")
        install(base, tmp_path, build)
        clocked = (build / "terminal_transport.h").read_text()
        assert function(clocked, "__aicore__ inline TerminalBatches PlanTerminalBatches") == plan
        program = """
#include <cstdint>
#include <iostream>
#define __aicore__
""" + function(native, "struct TerminalBatches") + ";\n" + plan + """
int main() {
    for(unsigned own=0;own<=2048;own++){
        for(unsigned delta : {255U, 256U}) {
            const auto p = PlanTerminalBatches(own, 37+delta, 37);
            for(unsigned k=0;k<p.count;k++) std::cout << p.ends[k] << ' ';
            std::cout << std::endl;
        }
    }
}
"""
        unit = tmp_path / "plan.cpp"
        executable = tmp_path / "plan"
        unit.write_text(program)
        subprocess.run(["c++", "-std=c++17", str(unit), "-o", str(executable)], check=True)
        lines = subprocess.check_output([str(executable)], text=True).splitlines()
        assert len(lines) == 2049 * 2
        for own in range(2049):
            short, long = [list(map(int, s.split())) for s in lines[2*own:2*own+2]]
            assert short == [own]
            cuts = (4, 10) if shape == "quarter" else {1: (), 2: (1,), 3: (1, 9), 4: (1, 6, 11)}[batches]
            assert long == sorted({(own*c + 15) // 16 for c in cuts} | {own})


CPP = r"""
#include <cassert>
#include <cstdint>
#include "resume.h"
#define __aicore__
#define __gm__
#define V9_CQ_INLINE inline
uint64_t ticks=0;
uint64_t GetSystemCycle(){return ++ticks;}
/*DRAIN*/
struct KvafBatchGetQueueState {
    uint64_t sq_producer_index=0,cq_consumer_index=0,completed_batch_count=0;
    bool ready=false;
};
struct KvafExecuteBatchGetKernelArgs { uint64_t queue_state; };
struct KvafBatchGetDirectUrmaEntity { uint32_t cq_depth, cqe_size; uint64_t cq_va,cq_db_va; };
struct CqAccess {
    uint8_t* base; uint32_t stride; uint32_t* doorbell; KvafBatchGetQueueState* q;
    uint32_t Read(uint32_t){return q->ready?4U:0U;}
    void Commit(uint64_t next){q->cq_consumer_index=next;}
};
namespace kvaf_device {constexpr int kMaxCqPolls=100,kCqTimeout=1,kInvalidArgs=2,kCqError=3;}
constexpr int kFusedCqPollMultiplier=10;
namespace rotating {
struct FinalPost {uint64_t head;uint32_t count,pending;};
void PublishTerminalPrefix(KvafExecuteBatchGetKernelArgs* a,KvafBatchGetDirectUrmaEntity*,uint64_t head){
    reinterpret_cast<KvafBatchGetQueueState*>(a->queue_state)->sq_producer_index=head;
}
}
namespace joint_tail { /*PORT*/ }
struct Fine {
    joint_tail::Saved saved[2]{};
    joint_tail::Port port[2]{};
    uint64_t* clock[2]{};
    unsigned refillMask=0;
    /*STEP*/
};
int main(){
    Fine pair;
    KvafExecuteBatchGetKernelArgs args[2]{};
    KvafBatchGetDirectUrmaEntity entity[2]{{8,4,0,0},{8,4,0,0}};
    KvafBatchGetQueueState queue[2]{};
    rotating::FinalPost post[2]{};
    uint64_t x[2][32]{}, seen[2][32]{};
    const uint32_t ends[4]={1,6,11,16};
    for(int i=0;i<2;++i){
        args[i].queue_state=reinterpret_cast<uint64_t>(&queue[i]);
        auto &p=pair.port[i];
        p={&args[i],&entity[i],&queue[i],&post[i],x[i],seen[i]};
        // The AIV already rang each nonempty Q's first doorbell.
        post[i]={0,1,1};queue[i].sq_producer_index=1;
        x[i][8]=GetSystemCycle();x[i][9]=GetSystemCycle();
        assert(joint_tail::Begin(pair.saved[i],i,i));
        assert(joint_tail::Arm(pair.saved[i],0,0,4,ends,16,true,1,p.Key()));
    }
    for(int k=0;k<4;++k){
        for(int i=0;i<2;++i){
            auto &s=pair.saved[i];
            const int o=8+4*k;
            queue[i].ready=false;
            pair.Step(i);
            const uint64_t first=x[i][o+2];
            pair.Step(i);
            assert(first>x[i][o+1] && first==x[i][o+2] && !seen[i][k] && s.seen==unsigned(k));
            queue[i].ready=true;
            pair.Step(i);
            assert(s.seen==unsigned(k+1) && queue[i].cq_consumer_index==unsigned(k+1));
            assert(first<seen[i][k] && seen[i][k]<x[i][o+3]);
            if(k<3)assert(x[i][o+3]<x[i][o+4] && x[i][o+4]<x[i][o+5]);
        }
    }
    assert(joint_tail::Settled(pair.saved[0])&&joint_tail::Settled(pair.saved[1]));
    for(auto &q:queue)assert(q.completed_batch_count==4 && q.sq_producer_index==16);
    // One call draining four ready prefetch CQEs: observes each once, commits just once.
    CqAccess recovery{nullptr,4,nullptr,&queue[0]};
    queue[0].cq_consumer_index=0;
    uint64_t pref[4]{};
    auto d=rotating::DrainCq(recovery,0,8,4,100,1,2,3,pref);
    assert(!d.error && d.completed==4 && d.polls==4 && queue[0].cq_consumer_index==4);
    assert(pref[0] && pref[0]<pref[1] && pref[1]<pref[2] && pref[2]<pref[3]);
    uint64_t empty[4]{};
    d=rotating::DrainCq(recovery,4,8,0,100,1,2,3,empty);
    assert(!d.error && !d.completed && !d.polls && !empty[0] && queue[0].cq_consumer_index==4);
}
"""


if __name__ == "__main__":
    test_private_and_prefetch_receipts()
