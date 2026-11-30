# SPDX-License-Identifier: Apache-2.0
"""Instrument the actual fixed team's single-row and two-row paths in a separate build."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

from prepare_stages import replace


def install_transport(base, source, build):
    # Reuse the verified CQ generation/read instrumentation. Leave the original
    # CompleteTerminalPost available to other included helpers and unprofiled calls.
    with tempfile.TemporaryDirectory(dir=build) as temp:
        temp = Path(temp)
        for name in ("row_kernel.h", "terminal_transport.h", "terminal_schedule.h"):
            shutil.copyfile(base / name, temp / name)
        shutil.copyfile(base.parent / "staged_fetch_worker.h", temp / "staged_fetch_worker.h")
        subprocess.run(["patch", "--batch", "--fuzz=0", "-p1", "-i",
                        str(source / "stage_batch_clock.patch")], cwd=temp, check=True)
        shutil.copyfile(temp / "staged_fetch_worker.h", build / "staged_fetch_worker.h")
        transport = (build / "terminal_transport.h").read_text()
        old = "__aicore__ inline uint64_t CompleteTerminalPost("
        observed = (temp / "terminal_transport.h").read_text()
        start = observed.index(old)
        stop = observed.index("\n#endif", start)
        clocked = observed[start:stop].replace(old, old.replace("Post(", "PostClock("))
        (build / "terminal_transport.h").write_text(replace(transport, "\n#endif", "\n" + clocked + "\n#endif"))


# The untouched clock plane has a 32-word line for every (row,Q). The two
# following planes use the same layout. Only that Q's AIV writes its lines.
TRACE_HELPERS = """
__aicore__ inline __gm__ uint64_t* StageClockPlane(__gm__ terminal_runtime::Binding* runtime,
        uint32_t row, uint32_t q, uint32_t plane) {
    return reinterpret_cast<__gm__ uint64_t*>(runtime->times) +
        KVIP_STAGE_BATCH * 4 * 32 * plane + terminal_runtime::QueryTraceOffset(row, q);
}
__aicore__ inline void FlushStageClocks(__gm__ uint64_t* extra, __gm__ uint64_t* observed) {
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(extra), 256);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(observed), 32);
}
"""


def install_single_row(build):
    path = build / "row_kernel.h"
    row = path.read_text()
    row = replace(row, '#include "ahead.h"\n}', '#include "ahead.h"\n}\n' + TRACE_HELPERS)
    first = 'if(profile || runtime->reserved[8])ts[4]=GetSystemCycle();'
    row = replace(row, first, first + """
 auto extra=StageClockPlane(runtime,b,q,1), observed=StageClockPlane(runtime,b,q,2);
 if(profile && own && safe){extra[8]=ts[15];extra[9]=ts[4];}""")
    complete = "rotating::CompleteTerminalPost(args,post,batches,originalHead)"
    row = replace(row, complete, "(profile ? rotating::CompleteTerminalPostClock(args,post,batches,"
                  "originalHead,extra,observed) : " + complete + ")")
    row = replace(row, "if(q==1)rotating::CompleteTerminalPrefetch(ctx,b);", """
 if(q==1){
     if(profile)::CompletePrefetch(ctx,b,false,nullptr,nullptr,nullptr,extra+24);
     else rotating::CompleteTerminalPrefetch(ctx,b);
 }
 if(profile)FlushStageClocks(extra,observed);""")
    path.write_text(row)


def install_paired_rows(source, build):
    generated = build / "stage_rows.h"
    row = generated.read_text()
    first = "if((r->options&1U) || r->reserved[8])ts[4]=GetSystemCycle();"
    row = replace(row, first, first + """
 if((r->options&1U) && saved.own && saved.safe){
     auto extra=StageClockPlane(r,b,q,1);
     extra[0]=saved.batches.count;
     for(uint32_t k=0;k<saved.batches.count;++k)extra[1+k]=saved.batches.ends[k];
     extra[8]=ts[15];extra[9]=ts[4];
 }""")
    generated.write_text(row)
    # Compile quoted includes from the build directory, shadowing only their
    # private diagnostic copies. The ordinary kernel's sources stay untouched.
    path = source / "device.h"
    device = path.read_text()
    anchor = "    __gm__ rotating::FinalPost* post;"
    device = replace(device, anchor, anchor + """
    __gm__ uint64_t* trace{};
    __gm__ uint64_t* observed{};
    uint32_t refillOrdinal{1};
    uint32_t consumeOrdinal{};
""")
    issue = "rotating::PublishTerminalPrefix(args,entity,head);"
    device = replace(device, issue, """
        if(trace)trace[8+4*refillOrdinal]=GetSystemCycle();
        """ + issue + """
        if(trace){trace[9+4*refillOrdinal]=GetSystemCycle();++refillOrdinal;}
        """)
    consumed = "Access().Commit(next);--post->pending;if(success)++queue->completed_batch_count;"
    device = replace(device, consumed, """
        if(trace && success)observed[consumeOrdinal]=GetSystemCycle();
        """ + consumed + """
        if(trace){trace[11+4*consumeOrdinal]=GetSystemCycle();++consumeOrdinal;}
        """)
    prefetch = "if(s.query==1 && !s.prefetched)rotating::CompleteTerminalPrefetch(c,s.row);"
    device = replace(device, prefetch, """
    if(s.query==1 && !s.prefetched){
        if(p.trace)::CompletePrefetch(c,s.row,false,nullptr,nullptr,nullptr,p.trace+24);
        else rotating::CompleteTerminalPrefetch(c,s.row);
    }
    if(p.trace)FlushStageClocks(p.trace,p.observed);""")
    (build / "device.h").write_text(device)
    progress = (source / "fine_progress.h").read_text()
    bind = "port[i] = joint_tail::Bind(r, ctx, row, q);"
    progress = replace(progress, bind, bind + """
        if(r->options&1U){
            port[i].trace=StageClockPlane(r,row,q,1);
            port[i].observed=StageClockPlane(r,row,q,2);
        }""")
    # attempts increments only after Peek returned Empty and resets exactly
    # when PollOne consumes a CQE. Sample once per outstanding batch.
    poll = "joint_tail::PollOne(s, port[i]);"
    progress = replace(progress, poll, """
        if(port[i].trace && !s.stop && s.phase==joint_tail::Phase::Prepared &&
           s.seen<s.issued && s.attempts==0)
            port[i].trace[10+4*s.seen]=GetSystemCycle();
        """ + poll)
    (build / "fine_progress.h").write_text(progress)


def install(base, source, build):
    install_transport(base, source, build)
    install_single_row(build)
    install_paired_rows(source, build)


if __name__ == "__main__":
    install(*(Path(arg).resolve() for arg in sys.argv[1:]))
