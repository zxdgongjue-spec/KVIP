# SPDX-License-Identifier: Apache-2.0
"""Compile the actual read-only CQ observer and verify both generated poll paths."""
from pathlib import Path
import shutil
import subprocess
from tempfile import TemporaryDirectory

import clock_overlay
import visibility_overlay
from prepare_stages import prepare


CPP = r"""
#include <cassert>
#include <cstdint>
#define __gm__
#define __aicore__
uint64_t tick=0;
uint64_t GetSystemCycle(){return ++tick;}
namespace kvaf_device { void CleanCacheLines(uint8_t*,uint32_t){} }
struct KvafBatchGetQueueState{uint64_t cq_consumer_index=0,last_error=0,poisoned=0;};
struct KvafBatchGetDirectUrmaEntity{uint64_t cq_va=0; uint32_t cq_depth=0,cqe_size=0; uint64_t cq_db_va=0;};
struct KvafExecuteBatchGetKernelArgs{uint64_t queue_state=0,channel_entity=0;};
uint32_t reads=0,commits=0; bool race=false;
struct CqAccess{
    uint8_t* base;uint32_t stride; uint32_t* db; KvafBatchGetQueueState* queue;
    uint32_t Read(uint32_t slot){
        ++reads;
        if(race)++queue->cq_consumer_index;
        return *reinterpret_cast<uint32_t*>(base+slot*stride);
    }
    void Commit(uint64_t cursor){++commits;queue->cq_consumer_index=cursor;}
};
namespace rotating{
struct Context{uint64_t args,rows;};
struct Row{uint32_t pending;};
#include "visibility.h"
/*READER*/
}
int main(){
    KvafBatchGetQueueState queue{6}, privateQueue{2};
    uint32_t ring[8]{}, privateRing[8]{};
    KvafBatchGetDirectUrmaEntity e{uint64_t(ring),8,4,0},f{uint64_t(privateRing),8,4,0};
    KvafExecuteBatchGetKernelArgs args[2]{{uint64_t(&queue),uint64_t(&e)},{}},
                                  final{uint64_t(&privateQueue),uint64_t(&f)};
    rotating::Row row{4};
    rotating::Context ctx{uint64_t(args),uint64_t(&row)};
    uint64_t record[32]{},anchor[3]{6,4,1};
    rotating::FirstWaveProbe probe{&ctx,record,anchor,0};probe.Acquire();
    auto sample=[&](uint32_t expected,bool accessed,unsigned ordinal=0){
        uint32_t n=reads;
        probe.Sample(ordinal,&final);
        const uint64_t* out=record+8*ordinal;
        assert(out[0]<out[1] && out[2]==expected);
        assert(reads==n+accessed && commits==0);
    };
    ring[1]=4|(3U<<16);  // Wrapped absolute generation 9: stale owner, ignore stale error.
    sample(1,true);assert(record[3]==4 && record[4]==6 && record[5]==9 && record[7]==8);
    ring[1]=0;sample(2,true);
    ring[1]=1U<<16;sample(5,true);
    ring[1]=0;race=true;sample(5,true);race=false;queue.cq_consumer_index=6;
    // Cursor may advance before the CQ consumer publishes pending=0.
    queue.cq_consumer_index=10;sample(5,false);
    row.pending=0;sample(3,false,2);
    queue.cq_consumer_index=7;sample(5,false);
    anchor[2]=4;sample(4,false);
    anchor[2]=5;sample(5,false);
    anchor[2]=1;row.pending=4;queue.cq_consumer_index=6;
    f.cq_va=e.cq_va;sample(5,false); f.cq_va=uint64_t(privateRing);
    queue.last_error=1;sample(5,false);queue.last_error=0;
    queue.poisoned=1;sample(5,false);queue.poisoned=0;
    anchor[0]=UINT64_MAX-1;sample(5,false);anchor[0]=6;
    e.cq_depth=4;sample(5,false);e.cq_depth=8;
    e.cq_depth=0;sample(5,false);e.cq_depth=8;

    // Repeated reads of an empty private CQ trigger exactly one prefetch sample.
    rotating::FirstPrivateReader retry{{reinterpret_cast<uint8_t*>(privateRing),4,nullptr,&privateQueue},
                                        &probe,&final,0,0};
    const auto start=reads;
    for(int i=0;i<127;++i)retry.Read(2);
    assert(record[24]==0 && reads==start+127);
    retry.Read(2);assert(record[26]==2 && reads==start+129);
    const uint64_t seen=record[24];
    for(int i=0;i<200;++i)retry.Read(2);
    assert(record[24]==seen && reads==start+329 && commits==0);
    privateRing[2]=4;retry.Read(2);
    retry.Commit(3);assert(commits==1 && queue.cq_consumer_index==6 && privateQueue.cq_consumer_index==3);
    rotating::FirstWaveProbe empty{&ctx,nullptr,nullptr,0};
    empty.Acquire(); empty.Sample(1,&final); empty.Flush();
}
"""


def test_passive_queue_and_retry():
    source = Path(__file__).resolve().parent
    with TemporaryDirectory() as folder:
        folder = Path(folder)
        mock = folder / "mock.cpp"
        mock.write_text(CPP.replace("/*READER*/", visibility_overlay.PRIVATE_ACCESS))
        subprocess.run(["c++", "-std=c++17", "-I", str(source), str(mock), "-o", str(folder/"check")], check=True)
        subprocess.run([str(folder/"check")], check=True)


def test_single_and_pair_placement():
    src = Path(__file__).resolve().parent
    support = src.parent
    base = support.parents[3] / "csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal"
    with TemporaryDirectory() as temp:
        out = Path(temp)
        for path in (src/"kernel.cpp",src/"fine_progress.h",support/"terminal_two_row_native/device.h"):
            shutil.copyfile(path,out/path.name)
        shutil.copyfile(support/"terminal_batch_clock_native/device-clock.patch",out/"stage_batch_clock.patch")
        for bs in (20,24,32):
            build = out/str(bs)
            build.mkdir()
            prepare(base,build,bs)
            clock_overlay.install(base,out,build)
            visibility_overlay.install(out,build)
            sched = (build/"terminal_schedule.h").read_text()
            assert sched.index("asc_stcg(dst+5,cursor);") < sched.index("asc_stcg(&schedule->ready, 1U)")
            for name in ("row_kernel.h","stage_rows.h"):
                text = (build/name).read_text()
                assert text.index(".Acquire();") < text.index(".Sample(0,args);") < text.index("ts[15]=GetSystemCycle()")
            single = (build/"terminal_transport.h").read_text()
            assert single.index("visibility.Sample(1,args)") < single.index("clocks[8+2] = GetSystemCycle()")
            assert single.index("clocks[8+3] = GetSystemCycle()") < single.index("visibility.Sample(2,args)")
            assert "if (result.completed && !result.error)" in single
            pair = (build/"device.h").read_text()
            assert pair.index("observed[consumeOrdinal]=GetSystemCycle()") < pair.index("if(success && consumeOrdinal==0)wave.Sample(2,args)")
            step = (build/"fine_progress.h").read_text()
            assert step.index("wave.Sample(1,port[i].args)") < step.index("port[i].trace[10+4*s.seen]=GetSystemCycle()")
            assert "s.attempts==rotating::kWaveRetrySample" in step
