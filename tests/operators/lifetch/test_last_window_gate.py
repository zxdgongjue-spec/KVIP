# SPDX-License-Identifier: Apache-2.0
"""Read-only window CQ protocol and stream placement, without an NPU."""
from pathlib import Path
import subprocess

import pytest

from support.last_window_gate import decode

SRC = Path(__file__).resolve().parent / "support/last_window_gate_native"
INCLUDE = SRC.parents[4] / "csrc/operators/lightning_indexer_with_fetch/include"


def test_wrap_wait_and_no_consume(tmp_path):
    code = tmp_path/"mock.cpp"
    code.write_text(r'''
#include "observe.h"
#include <cassert>
struct Ring {
    uint32_t words[8]{}, reads{}, slot{}, after{}, ready{};
    uint32_t Read(uint32_t i) {
        assert(i == slot);
        if (++reads == after) words[i]=ready;
        return words[i];
    }
};
int main() {
    using namespace last_window;
    Ring r;
    r.slot=1;
    r.words[1]=4|(7<<16);           // Absolute CQ 9 wraps once; old phase has stale error bits.
    auto p=Observe(r,9,8,false,6);
    assert(p.status==Pending && p.polls==1 && !p.firstVisible);
    r.reads=0; r.after=3; r.ready=0;
    auto v=Observe(r,9,8,true,6);
    assert(v.status==Visible && v.polls==3 && !v.firstVisible);
    auto seen=Observe(r,9,8,false,6);
    assert(seen.status==Visible && seen.firstVisible && seen.polls==1);
    r.words[1]=1U<<16;
    assert(Observe(r,9,8,true,6).status==BadCqe);
    r.words[1]=4; r.after=0;
    auto timeout=Observe(r,9,8,true,6);
    assert(timeout.status==TimedOut && timeout.polls==6);
}''')
    run_cpp(tmp_path,code)


def run_cpp(tmp,source):
    out=tmp/"check"
    subprocess.run(["c++","-std=c++17","-I",str(SRC),"-I",str(INCLUDE),str(source),"-o",str(out)],check=True)
    subprocess.run([str(out)],check=True)


def test_stream_order_and_failure_propagation(tmp_path):
    code=tmp_path/"mock.cpp"
    code.write_text(r'''
#include "bridge.cpp"
#include <cassert>
int step, fail;
void *stream=(void*)10,*b=(void*)11,*terminal=(void*)12,*control=(void*)13,*out=(void*)14;
uint32_t hot(uint32_t,void* s,void* a,void*t){assert(++step==1 && s==stream && a==b && t==terminal);return 0;}
uint32_t tail(uint32_t n,void*s,void*t){assert(++step==4 && n==64 && s==stream && t==terminal);return 0;}
uint32_t li(void* a,void* t,void* s,const rotating::RuntimeShape*, Hot h,Tail no_launch){
    assert(s==stream && a==b && t==terminal);
    h(32,s,a,t);
    assert(++step==2);
    if(fail==2)return 29;
    return no_launch(64,s,t);
}
extern "C" uint32_t aclrtlaunch_v9_last_window_ready_gate(uint32_t n,void*s,void*t,void*c,void*r){
    assert(++step==3 && n==32 && s==stream && t==terminal && c==control && r==out);
    return fail==3 ? 39 : 0;
}
int main(){
    rotating::RuntimeShape shape{};shape.batch=32;shape.rounds=4;shape.finalWorkers=4;
    for(int error: {0,2,3}){
        step=0;fail=error;
        auto rc=kvip_last_window_forward(b,terminal,stream,&shape,hot,tail,li,control,out);
        assert((rc==0 && step==4 && !fail) || (fail==2 && step==2 && rc==29) || (fail==3 && step==3 && rc==39));
    }
}'''.replace('#include <cassert>', '#include <cassert>\n#include <initializer_list>'))
    run_cpp(tmp_path,code)


def test_receipts_accept_sparse_windows_and_reject_timeout_or_wrong_mode():
    empty=[1,2,1,1,0,0,12,0,0,0,0,16,0,0,0,0]
    assert decode(empty,True)["status"]=="empty"
    retired=[1,2,1,2,0,3,12,0,0,0,0,16,9,0,4,0]
    assert decode(retired,True)["status"]=="retired"
    pending=[1,2,0,3,2,3,7,8,1,0,4,8,9,0,4,0]
    assert decode(pending,False)["status"]=="pending"
    ready=[1,2,1,4,2,3,7,8,3,0,0,8,9,0,4,0]
    assert decode(ready,True)["status"]=="visible"
    for k,v in ((2,0),(3,7),(3,3),(7,7),(8,0),(9,1),(10,4)):
        bad=ready.copy()
        bad[k]=v
        with pytest.raises(ValueError):
            decode(bad,True)
