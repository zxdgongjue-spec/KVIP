# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest

from support.prefetch_cq_admission import read_prefetch_credit, stage_prefetch_credit

SUPPORT = Path(__file__).resolve().with_name("support")
NATIVE = SUPPORT / "large_two_cold_native"


def test_real_admission_peeks_without_consuming_including_wrap_and_errors(tmp_path):
    (tmp_path/"staged_fetch_worker.h").write_text("")
    shutil.copy(SUPPORT/"last_window_gate_native/ready_prefix.h", tmp_path/"credit_ready_prefix.h")
    (tmp_path/"check.cpp").write_text(r'''
#include <cassert>
#include <cstdint>
#include <cstddef>
#define __aicore__
#define __gm__
namespace rotating {
struct Context {uint64_t args;};
struct Row {uint32_t head[48], epochSuppressed[32];};
}
struct KvafBatchGetDirectUrmaEntity {uint64_t magic,version,cq_va,cq_db_va;uint32_t cqe_size,cq_depth;};
struct KvafBatchGetQueueState {uint32_t initialized,magic,poisoned,last_error;uint64_t cq_consumer_index;};
struct KvafExecuteBatchGetKernelArgs {uint64_t channel_entity,queue_state;};
namespace kvaf_device {
constexpr uint32_t kInvalidArgs=91,kCqError=92,kQueueMagic=17,kEntityMagic=19,kEntityVersion=2,kCqeProbeBytes=4;
void CleanCacheLines(uint8_t*,size_t) {}
}
static uint32_t reads;
struct CqAccess {
 uint8_t* base;uint32_t stride;uint32_t* doorbell;KvafBatchGetQueueState* queue;
 uint32_t Read(uint32_t i){++reads;return reinterpret_cast<uint32_t*>(base)[i];}
};
#include "prefetch_cq_admission.h"
struct Local {uint32_t* a;uint32_t GetValue(uint32_t i){return a[i];}void SetValue(uint32_t i,uint32_t n){a[i]=n;}};
int main(){
 uint32_t v[256]{},words[8]{},db=98;
 KvafBatchGetQueueState q{1,17,0,0,7};
 KvafBatchGetDirectUrmaEntity e{19,2,(uint64_t)words,(uint64_t)&db,4,8};
 KvafExecuteBatchGetKernelArgs a{(uint64_t)&e,(uint64_t)&q};
 rotating::Context ctx{(uint64_t)&a};
 auto admit=[&](uint32_t w,uint32_t sent,uint32_t pending,uint32_t demand){
   return prefetch_credit::Available(&ctx,Local{v},0,w,sent,pending,256,256,demand);
 };
 assert(admit(0,0,0,60)==256 && reads==0);
 v[16]=100; assert(admit(1,100,1,46)==256 && reads==0);
 // W2 is empty. The stale owner at slot 7 blocks further admission after the cap.
 v[17]=0;assert(admit(2,100,1,200)==156 && reads==1 && v[54]==256);
 v[18]=156; assert(admit(3,256,2,100)==0 && v[55]==256);
 words[7]=4; words[0]=4;
 assert(admit(3,256,2,200)==100 && v[55]==513 && q.cq_consumer_index==7 && db==98);
 words[0]=0;
 assert(admit(3,256,2,200)==256 && v[55]==514 && q.cq_consumer_index==7 && db==98);
 words[0]=1U<<16;
 assert(admit(3,256,2,200)==0 && v[11]==kvaf_device::kCqError && db==98);
}
''')
    subprocess.run(["c++","-std=c++17","-I",str(tmp_path),"-I",str(SUPPORT),str(tmp_path/"check.cpp"),
                    "-o",str(tmp_path/"check")], check=True)
    subprocess.run([str(tmp_path/"check")],check=True)


def test_credit_hook_precedes_union_mapping_and_unchanged_doorbell(tmp_path):
    fingerprints = []
    for pool in (8192, 10240, 12288, 14336, 16384):
        tree=tmp_path/str(pool)
        copied=stage_prefetch_credit(NATIVE,tree,pool)
        text=(tree/"csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h").read_text()
        hook=text.index("available=prefetch_credit::Available(")
        assert hook < text.index("VF_CALL<UnionColdTopk>",hook) < text.index("SetAtomicAdd<int32_t>()",hook)
        assert "natural_w2" not in text and "W2_STEP_TICKS" not in text
        assert "CQ" not in text[hook:text.index("cfg.SetValue(40,0)",hook)]
        fingerprints.append((copied/"prefetch_credit.sha256").read_bytes())
    assert len(set(fingerprints)) == 5


def test_accounting_rejects_unconfirmed_over_admission():
    rows=np.zeros((32,256),dtype=int)
    rows[:,16:20]=[160,0,96,130]
    rows[:,50]=64
    rows[:,54]=256
    rows[:,55]=513
    state=SimpleNamespace(batch=32, large_window_launch=SimpleNamespace(prefetch_pool_tokens=8192),
                          rotating=SimpleNamespace(rows=SimpleNamespace(cpu=lambda:rows)))
    traffic=[dict(row_window_prefetch=rows[:,16:20].tolist())]
    evidence=read_prefetch_credit([state],traffic)
    assert evidence["CQ_reads_by_window"]==[0,0,32,64]
    assert evidence["withheld_tokens_at_this_window"]==[0,0,64*32,0]
    rows[0,55]=256
    with pytest.raises(ValueError,match="Invalid prefetch admission"):
        read_prefetch_credit([state],traffic)
