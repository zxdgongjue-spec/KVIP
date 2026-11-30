# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

import numpy as np

SUPPORT = Path(__file__).resolve().parent / "support"
sys.path.insert(0, str(SUPPORT))
import window_flow_cq as flow


class WindowCQTests(unittest.TestCase):
    @staticmethod
    def trace(enabled):
        ns = np.array([7, 0, 5, 9])
        counts = np.tile(ns, (32, 1))
        raw = np.zeros((32,4,16), dtype=np.uint32)
        f = np.zeros((32,5), dtype=np.uint64)
        for row in range(32):
            pending = []
            cursor = 2**32-1
            for w in range(4):
                n = len(pending)
                k = int(enabled and n and w>1)
                retired = pending[:k]
                mask = sum(1<<i for i in retired)
                end = cursor+k
                a,b = (cursor,end) if enabled and n else (0,0)
                raw[row,w] = [0, flow.MAGIC, n, n-k, k, min(k+1,n) if enabled else 0,
                              mask, sum(ns[i] for i in retired), a & 0xffffffff, a>>32,
                              b & 0xffffffff, b>>32,w,0,np.count_nonzero(ns[:w]),int(enabled)]
                cursor = end
                pending = pending[k:]
                if ns[w]:
                    pending.append(w)
            f[row] = [sum(ns), np.count_nonzero(ns), cursor+len(pending), 0, flow.FINAL_MAGIC]
        return raw,counts,f

    def test_original_private_queue_and_returned_tokens(self):
        off = flow.check_records(*self.trace(False))
        on = flow.check_records(*self.trace(True))
        self.assertEqual(off["tail_cqes"],96)
        self.assertEqual(on["early_tokens_by_window"],[0,0,7*32,5*32])
        self.assertEqual(on["tail_cqes"],32)
        self.assertEqual(on["total_cqes"],96)
        self.assertEqual(on["pending_tokens_after_retire_before_post"],[0,7*32,0,0])

    def test_reject_wrong_final_cursor_and_skipped_completion(self):
        raw,n,f = self.trace(True)
        f[0,2] -= 1
        with self.assertRaises(ValueError):
            flow.check_records(raw,n,f)
        raw,n,f = self.trace(True)
        raw[1,2,6] = 2
        with self.assertRaises(ValueError):
            flow.check_records(raw,n,f)

    def test_device_handoff_when_current_window_empty_and_owner_wraps(self):
        with tempfile.TemporaryDirectory() as tmp:
            d=Path(tmp)
            shutil.copy(SUPPORT/'last_window_gate_native/ready_prefix.h', d/'window_flow_ready_prefix.h')
            (d/'staged_fetch_worker.h').write_text(r"""
#include <stdint.h>
struct CqAccess {
    uint8_t* base; uint32_t stride; uint32_t* db; KvafBatchGetQueueState* q;
    uint32_t Read(uint32_t i) { return reinterpret_cast<uint32_t*>(base)[i]; }
    void Commit(uint64_t n) {q->cq_consumer_index=n; *db=uint32_t(n);}
};
""")
            (d/'main.cpp').write_text(r"""
#include <cassert>
#include <cstdint>
#define __gm__
#define __aicore__
namespace rotating { struct Context { uint64_t args; }; }
struct KvafBatchGetQueueState { uint64_t initialized,magic,last_error,poisoned,completed_batch_count,cq_consumer_index; };
struct KvafBatchGetDirectUrmaEntity { uint64_t magic,version,cq_va,cq_db_va; uint32_t cqe_size,cq_depth; };
struct KvafBatchGetCoreStatus { uint64_t completed_batch_count; };
struct KvafExecuteBatchGetKernelArgs { uint64_t channel_entity,queue_state,core_status; };
namespace kvaf_device {
constexpr uint32_t kInvalidArgs=32,kCqError=16,kQueueMagic=71,kEntityMagic=17,kEntityVersion=3,kCqeProbeBytes=4;
void CleanCacheLines(uint8_t*,size_t) {}
}
#include "window_flow_cq.h"
struct State {uint32_t* a;uint32_t GetValue(int i) {return a[i];} void SetValue(int i,uint32_t n) {a[i]=n;}};
int main(){
    uint32_t words[8]{},db=0;
    uint32_t stats[4][16]{},v[256]{};
    KvafBatchGetQueueState q{1,71,0,0,835,7};
    KvafBatchGetDirectUrmaEntity e{17,3,(uint64_t)words,(uint64_t)&db,4,8};
    KvafBatchGetCoreStatus mailbox{99};
    KvafExecuteBatchGetKernelArgs a{(uint64_t)&e,(uint64_t)&q,(uint64_t)&mailbox};
    struct Header {rotating::Context ctx; uint64_t trailer[4];} h{};
    h.ctx.args=(uint64_t)&a; h.trailer[3]=(uint64_t)stats;
    uint32_t pending=0;
    auto at=[&](uint32_t w){stats[w][15]=1;window_flow_cq::AtWindow(&h.ctx,0,w,State{v},pending);};
    at(0);v[16]=17;++pending;
    at(1);assert(stats[1][5]==1 && !stats[1][4] && q.cq_consumer_index==7 && pending==1);
    // W2 has no work; the old W1 completion becomes visible before W3.
    v[17]=0;words[7]=4;at(2);
    assert(db==8 && pending==0 && q.completed_batch_count==836 && stats[2][6]==1 && stats[2][7]==17);
    v[18]=91;++pending;words[0]=0;at(3);
    assert(db==9 && !pending && stats[3][6]==4 && stats[3][7]==91 && mailbox.completed_batch_count==2);
    // Error CQE is left for quarantine. Never skip a failing entry.
    v[16]=17;v[17]=0;v[18]=91;words[1]=0x110000;pending=1;
    at(3);assert(v[11] && stats[3][13] && pending==1 && db==9);
}
""".replace('#include <cassert>','#include <cassert>\n#include <cstddef>'))
            subprocess.run(['c++','-std=c++17','-I',str(d),'-I',str(SUPPORT),str(d/'main.cpp'),'-o',str(d/'test')],check=True)
            subprocess.run([str(d/'test')],check=True)
