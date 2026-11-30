# SPDX-License-Identifier: Apache-2.0
"""Add a passive first-private-wave observer to the isolated staged clock overlay."""
from pathlib import Path
import sys

from prepare_stages import replace


def edit(path, changes):
    data = path.read_text()
    for before, after in changes:
        data = replace(data, before, after)
    path.write_text(data)


# One lane owns each row during the existing dispatch rendezvous. No observer
# reads queue metadata from an unvalidated generation while another Q retires it.
CAPTURE = """
    if (anchors && row < batch) {
        auto state = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows) + row;
        auto args = reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args) + row*2;
        auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(asc_ldcg(&args->queue_state));
        const uint32_t last = asc_ldcg(&state->epochOrder[3]);
        bool issued = false, ordered = last != 0;
        uint32_t count = 0;
        for (uint32_t w=0;w<4;++w) {
            if (!asc_ldcg(&state->epochCount[w])) continue;
            ++count;
            if (w==3) issued=true;
            else {
                const uint32_t seq = asc_ldcg(&state->epochOrder[w]);
                if (!seq || seq >= last) ordered=false;
            }
        }
        uint64_t cursor=0, code=rotating::WindowUnknown;
        if(ctx->shape.rounds==4 && queue && !asc_ldcg(&state->error)) {
            cursor = asc_ldcg(&queue->cq_consumer_index);
            if(!issued) code=rotating::NoWindow;
            else if(ordered && asc_ldcg(&state->pending)==count) code=rotating::WindowPending;
        }
        for(uint32_t q=0;q<4;++q){
            auto dst=anchors+(row*4+q)*32;
            asc_stcg(dst+5,cursor);
            asc_stcg(dst+6,uint64_t(count));
            asc_stcg(dst+7,code);
        }
    }
"""

# Only this private CQ reader counts its failed probes; the ordinary CQ consumer
# owns every status/error check, cursor commit and completed-batch increment.
PRIVATE_ACCESS = """
struct FirstPrivateReader {
    ::CqAccess cq;
    FirstWaveProbe* probe;
    const __gm__ KvafExecuteBatchGetKernelArgs* args;
    uint32_t oldOwner;
    uint32_t misses;
    __aicore__ inline uint32_t Read(uint32_t slot) {
        const uint32_t word = cq.Read(slot);
        if (((word >> 2) & 1U) == oldOwner && ++misses == kWaveRetrySample) probe->Sample(3,args);
        return word;
    }
    __aicore__ inline void Commit(uint64_t next) { cq.Commit(next); }
};
"""


def install(source, build):
    # PrepareTerminalTeams is also called from an unused original wrapper.
    # That wrapper takes the null default and cannot touch the extension plane.
    sched = build / "terminal_schedule.h"
    edit(sched, [
        ("__gm__ pipeline_ab::Args* probe=nullptr)", "__gm__ pipeline_ab::Args* probe=nullptr, "
                                                     "__gm__ uint64_t* anchors=nullptr)"),
        ("schedule, ctx, batch, static_cast<__gm__ pipeline_ab::Args*>(nullptr));",
         "schedule, ctx, batch, static_cast<__gm__ pipeline_ab::Args*>(nullptr), "
         "static_cast<__gm__ uint64_t*>(nullptr));"),
        ("    if (row < batch) asc_stcg(schedule->order + rank, row);",
         CAPTURE + "    if (row < batch) asc_stcg(schedule->order + rank, row);"),
    ])
    kernel = source / "kernel.cpp"
    old = "Simt::VF_CALL<PrepareTerminalTeams>(Simt::Dim3{32,1,1},schedule,c,batch,a);"
    new = ("Simt::VF_CALL<PrepareTerminalTeams>(Simt::Dim3{32,1,1},schedule,c,batch,a, "
           "(r->options&1U)?StageClockPlane(r,0,0,1):nullptr);")
    if new not in kernel.read_text():
        edit(kernel, [(old, new)])

    clock_fn = "__aicore__ inline uint64_t CompleteTerminalPostClock("
    poll = "    auto result = DrainQueue(entity, queue, post->pending, observed);"
    edit(build / "terminal_transport.h", [
        (clock_fn, '#include "visibility.h"\n' + PRIVATE_ACCESS + clock_fn),
        ("__gm__ uint64_t* clocks, __gm__ uint64_t* observed) {",
         "__gm__ uint64_t* clocks, __gm__ uint64_t* observed, FirstWaveProbe& visibility) {"),
        ("        clocks[8+2] = GetSystemCycle();",
         "        visibility.Sample(1,args);\n        clocks[8+2] = GetSystemCycle();"),
        (poll, """
    CqDrainResult result{};
    if (nonempty) {
        const uint64_t headCQ = queue->cq_consumer_index;
        const uint32_t depthCQ = entity->cq_depth;
        FirstPrivateReader reader{{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va),entity->cqe_size,
            reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va),queue}, &visibility,args,
            depthCQ ? uint32_t((headCQ / depthCQ) & 1U) : 0U, 0U};
        result=DrainCq(reader,headCQ,depthCQ,post->pending,
            kvaf_device::kMaxCqPolls*kFusedCqPollMultiplier,kvaf_device::kInvalidArgs,
            kvaf_device::kCqError,kvaf_device::kCqTimeout,observed);
        queue->completed_batch_count+=result.completed;
    }"""),
        ("    if (nonempty) clocks[8+3] = GetSystemCycle();",
         "    if (nonempty) clocks[8+3] = GetSystemCycle();\n"
         "    if (result.completed && !result.error) visibility.Sample(2,args);"),
    ])

    # Profiled callers are the only paths that may access the fourth plane.
    first = " if(profile)ts[15]=GetSystemCycle();"
    edit(build / "row_kernel.h", [
        (first, """
 rotating::FirstWaveProbe wave{ctx,profile ? StageClockPlane(runtime,b,q,3) : nullptr,
                              profile ? StageClockPlane(runtime,b,q,1)+5 : nullptr,b};
 wave.Acquire();
 if(profile && safe && own)wave.Sample(0,args);
""" + first),
        ("originalHead,extra,observed)", "originalHead,extra,observed,wave)"),
        ("if(profile)FlushStageClocks(extra,observed);",
         "if(profile){FlushStageClocks(extra,observed);wave.Flush();}"),
    ])
    first = " if(r->options&1U)ts[15]=GetSystemCycle();"
    edit(build / "stage_rows.h", [
        (first, """
 if(r->options&1U){
     rotating::FirstWaveProbe probe{c,StageClockPlane(r,b,q,3),StageClockPlane(r,b,q,1)+5,b};
     probe.Acquire();
     if(saved.safe && saved.own)probe.Sample(0,args);
 }
""" + first),
    ])

    edit(build / "device.h", [
        ("    uint32_t consumeOrdinal{};", "    uint32_t consumeOrdinal{};\n    rotating::FirstWaveProbe wave{};"),
        ("if(trace){trace[11+4*consumeOrdinal]=GetSystemCycle();++consumeOrdinal;}",
         "if(trace){trace[11+4*consumeOrdinal]=GetSystemCycle();"
         "if(success && consumeOrdinal==0)wave.Sample(2,args);++consumeOrdinal;}"),
        ("if(p.trace)FlushStageClocks(p.trace,p.observed);",
         "if(p.trace){FlushStageClocks(p.trace,p.observed);p.wave.Flush();}"),
    ])
    old = """        if(port[i].trace && !s.stop && s.phase==joint_tail::Phase::Prepared &&
           s.seen<s.issued && s.attempts==0)
            port[i].trace[10+4*s.seen]=GetSystemCycle();"""
    edit(build / "fine_progress.h", [
        ("port[i].observed=StageClockPlane(r,row,q,2);", "port[i].observed=StageClockPlane(r,row,q,2);\n"
         "            port[i].wave={ctx,StageClockPlane(r,row,q,3),port[i].trace+5,row};"),
        (old, """        if(port[i].trace && !s.stop && s.phase==joint_tail::Phase::Prepared && s.seen<s.issued){
            if(s.attempts==0){
                if(!s.seen)port[i].wave.Sample(1,port[i].args);
                port[i].trace[10+4*s.seen]=GetSystemCycle();
            }else if(!s.seen && s.attempts==rotating::kWaveRetrySample){
                port[i].wave.Sample(3,port[i].args);
            }
        }"""),
    ])


if __name__ == "__main__":
    install(*(Path(p).resolve() for p in sys.argv[1:]))
