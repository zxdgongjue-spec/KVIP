# SPDX-License-Identifier: Apache-2.0
"""Exercise the same device prefix scanner/bridge, including holes at ring wrap."""
import os
from pathlib import Path
import subprocess

import pytest

from test_last_window_gate import SRC, INCLUDE, run_cpp


def test_stream_order_single_read_and_error_owner(tmp_path):
    cpp = tmp_path / "main.cpp"
    cpp.write_text(r'''
#include "ready_prefix_bridge.cpp"
#include "ready_prefix.h"
#include <cassert>
struct Reader {
    uint32_t words[8]{}, seen{}, expected=7;
    uint32_t Read(uint32_t slot) { assert(slot==((expected+seen)%8)); ++seen; return words[slot]; }
};
static unsigned step;
static void *s=(void*)1,*b=(void*)2,*t=(void*)3,*c=(void*)4,*r=(void*)5;
uint32_t h(uint32_t, void*,void*,void*) { return 0; }
uint32_t tail(uint32_t n,void* stream,void* term){ assert(++step==3 && n==64 && stream==s && term==t); return 5; }
uint32_t li(void*,void*,void* stream,const rotating::RuntimeShape*,Hot,Tail skip){
    assert(++step==1 && stream==s); return skip(64,stream,t);
}
extern "C" uint32_t aclrtlaunch_v9_ready_prefix_gate(uint32_t n,void* stream,void* term,void* flag,void* output){
    assert(++step==2 && n==32 && stream==s && term==t && flag==c && output==r); return 0;
}
int main(){
    Reader q;
    q.words[7]=4;q.words[0]=0;q.words[1]=4|(9<<16);q.words[2]=0;
    auto p=ready_prefix::Scan(q,7,4,8);assert(p.status==1 && p.ready==2 && p.probes==3 && q.seen==3);
    q.seen=0;q.words[1]=1<<16; p=ready_prefix::Scan(q,7,4,8);assert(p.status==3 && p.ready==2 && p.probes==3);
    q.seen=0;q.words[1]=0; p=ready_prefix::Scan(q,7,4,8);assert(p.status==1 && p.ready==4 && p.probes==4);
    q.seen=0;assert(ready_prefix::Scan(q,7,0,8).probes==0 && ready_prefix::Scan(q,7,5,8).status==2 && q.seen==0);
    rotating::RuntimeShape shape{};shape.batch=32;shape.rounds=4;shape.finalWorkers=4;
    assert(kvip_ready_prefix_forward(b,t,s,&shape,h,tail,li,c,r)==5 && step==3);
}''')
    run_cpp(tmp_path, cpp)


def test_full_device_kernel_staged_consumer_and_private_queues(tmp_path):
    # The ordinary operator build receives this header from the external KVAF SDK.
    headers=os.environ.get("KVAF_INCLUDE")
    if not headers or not (Path(headers)/"batch_get_abi.h").is_file():
        pytest.skip("Device ABI integration needs KVAF_INCLUDE pointing at KVAF's device headers")
    (tmp_path/"kernel_operator.h").write_text(r'''
#pragma once
#include <cstdint>
#define __gm__
#define __aicore__
#define __global__
#define __CCE_AICORE__ 1
#define KVIP_OUTPUT_WORKER 1
#define ASCEND_IS_AIV (true)
#define KERNEL_TASK_TYPE_DEFAULT(...)
using GM_ADDR=uint8_t*;
inline uint64_t GetSystemCycle(){ static uint64_t t=1;return ++t; }
inline void st_dev(uint32_t val,uint32_t* addr,int){*addr=val;}
namespace AscendC {inline unsigned GetBlockIdx(){return 1;}}
''')
    (tmp_path/"kvaf_batch_get_device.h").write_text(r'''
#pragma once
#include "kernel_operator.h"
#include "batch_get_abi.h"
namespace kvaf_device {
constexpr int kEntityMagic=991,kEntityVersion=1,kQueueMagic=992,kCqeProbeBytes=4,kCqConsumerMask=0x3fffff,
              kMaxCqPolls=6,kInvalidArgs=2,kCqError=3,kCqTimeout=4;
inline void CleanCacheLines(uint8_t*,uint64_t){}
inline void WriteStatus(KvafBatchGetCoreStatus*,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t,uint64_t){}
}
''')
    cpp=tmp_path/"main.cpp"
    cpp.write_text(r'''
#include "ready_prefix_kernel.cpp"
#include <cassert>
#include <cstring>
using namespace rotating;
void test(unsigned mode, unsigned good, bool err, bool invalid) {
    uint32_t words[8]; uint32_t db=777; uint64_t ctl=mode, receipts[48]{};
    for(int i=0;i<8;i++)words[i]=4|(19<<16);
    words[7]=0;  // First entry not ready until explicitly made visible.
    for(unsigned i=0;i<good;i++)words[(7+i)%8]=(i==0?4:0);
    if(err)words[(7+good)%8]=(good==0?4:0)|(11<<16);
    KvafBatchGetQueueState q[4]{},original[4]{};
    KvafBatchGetCoreStatus status[4]{};status[2].completed_batch_count=777;
    KvafBatchGetDirectUrmaEntity e{};e.magic=991;e.version=1;e.cq_va=(uint64_t)words;
    e.cq_depth=8;e.cq_db_va=(uint64_t)&db;e.cqe_size=4;
    q[2].initialized=1;q[2].magic=992;q[2].sq_producer_index=111;q[2].cq_consumer_index=7;q[2].completed_batch_count=91;
    memcpy(original,q,sizeof(q));
    KvafExecuteBatchGetKernelArgs args[4]{};
    for(int i=0;i<4;i++){args[i].queue_state=(uint64_t)&q[i];args[i].channel_entity=(uint64_t)&e;
                           args[i].core_status=(uint64_t)&status[i];}
    rotating::Row row[2]{};
    row[1].pending=invalid?2:3;row[1].epochCount[0]=5;row[1].epochOrder[0]=1;
    row[1].epochCount[2]=7;row[1].epochOrder[2]=2;row[1].epochCount[3]=11;row[1].epochOrder[3]=3;
    Context ctx{};ctx.args=(uint64_t)args;ctx.rows=(uint64_t)row;ctx.shape.batch=2;ctx.shape.rounds=4;
    pipeline_ab::Args a{};a.context=(uint64_t)&ctx;
    terminal_runtime::Binding binding{};binding.pipeline=(uint64_t)&a;
    v9_ready_prefix_gate((GM_ADDR)&binding,(GM_ADDR)&ctl,(GM_ADDR)receipts);
    auto rec=receipts+24;
    assert(rec[3]==(invalid?2:err?3:1) && rec[8]==(invalid?0:good));
    unsigned n=mode&&!invalid&&!err?good:0;
    assert(rec[9]==n && rec[10]==(invalid?0:good==3?3:good+1));
    assert(rec[20]==(n>=1?5:0)+(n>=2?7:0)+(n>=3?11:0));
    assert(rec[23]==(n>=1?1:0)+(n>=2?4:0)+(n>=3?8:0));
    assert(db==(n?7+n:777) && q[2].completed_batch_count==91+n && q[2].cq_consumer_index==7+n);
    assert(row[1].pending==(invalid?2:3)-n && status[2].completed_batch_count==n);
    if(!invalid) assert(rec[4]==7 && rec[5]==7+n && rec[21]==91 && rec[22]==91+n);
    auto expected=original[2];expected.completed_batch_count+=n;expected.cq_consumer_index+=n;
    assert(!memcmp(&expected,q+2,sizeof(expected)));
    for(unsigned i: {0U,1U,3U}) assert(!memcmp(q+i,original+i,sizeof(*q)));
}
int main(){ for(unsigned mode:{0U,1U}){
    for(unsigned n=0;n<=3;++n)test(mode,n,false,false);
    test(mode,0,true,false);test(mode,2,true,false);test(mode,2,false,true);
}}'''.replace('#include <cassert>', '#include <cassert>\n#include <initializer_list>'))
    exe=tmp_path/"kernel"
    op=INCLUDE.parent
    subprocess.run(["c++","-std=c++17","-I",str(tmp_path),"-I",headers,"-I",str(SRC),
                    "-I",str(INCLUDE),"-I",str(op/"op_kernel"),"-I",str(op/"op_kernel/terminal"),
                    str(cpp),"-o",str(exe)],check=True)
    subprocess.run([str(exe)],check=True)
