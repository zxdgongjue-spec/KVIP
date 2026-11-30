# SPDX-License-Identifier: Apache-2.0
"""Exercise the same bounded, read-only CQ polling loop as the Ascend kernel."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_prefetch_owner_bit_wrap_errors_and_budgets(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the queue observer")
    source = tmp_path / "observe.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstdint>
#include <initializer_list>
#include "window_gate.h"
using namespace bs20_window_gate;

struct Clock {
    uint64_t tick = UINT64_MAX - 256;
    uint32_t step;
    uint64_t Now() {
        const auto current = tick;
        tick += step;
        return current;
    }
};

// This observer deliberately has no commit method. An unowned slot can still
// contain stale error bits from a prior wrap. Only the current owner may use them.
struct Access {
    uint64_t sequence;
    uint32_t depth, emptyReads;
    bool error;
    uint32_t reads = 0;
    uint32_t Read(uint32_t slot) {
        assert(slot == sequence % depth);
        const bool ready = reads++ >= emptyReads;
        uint32_t owner = ((sequence / depth) & 1) ^ ready;
        return (owner << 2) | ((!ready || error) ? 0x10000U : 0U);
    }
};

int main() {
    for (uint32_t depth : {2U, 7U, 8U}) {
        for (uint64_t sequence : {uint64_t(0),uint64_t(depth-1),uint64_t(depth),
                                  uint64_t(2*depth+1),UINT64_MAX-3}) {
            for (uint32_t misses : {0U,1U,kMaxProbes-1,kMaxProbes}) {
                for (bool error : {false,true}) {
                    Access access{sequence,depth,misses,error};
                    Clock clock{0,1};
                    auto code = ObserveLatest(access,clock,sequence,depth);
                    auto expected = misses==kMaxProbes ? BudgetReached
                                  : error ? Bypass : misses ? BecameReady : AlreadyReady;
                    assert(code==expected);
                    assert(access.reads==(misses==kMaxProbes ? misses : misses+1));
                }
            }
        }
    }
    Access access{3,8,kMaxProbes,false};
    Clock wrapped{UINT64_MAX-1,1024};
    assert(ObserveLatest(access,wrapped,3,8)==BudgetReached);
    assert(access.reads==4);
    for (uint32_t depth : {0U,1U}) {
        Access invalid{3,depth,0,false};
        assert(ObserveLatest(invalid,wrapped,3,depth)==Bypass && invalid.reads==0);
    }
}
""")
    binary = tmp_path / "observe"
    header_dir = Path(__file__).parent / "support" / "bs20_stage_native"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(header_dir),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


def test_row_gate_handles_live_consumption_and_leaves_queue_to_owner(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the row gate")
    source = tmp_path / "row.cpp"
    source.write_text(r"""
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#define __CCE_AICORE__ 1
#define __aicore__
#define __gm__
namespace rotating {
struct Row { uint32_t epochCount[4], epochOrder[4], pending; };
struct Context { struct { uint32_t rounds; } shape; uintptr_t rows,args; };
}
namespace terminal_runtime { struct Binding { uintptr_t reserved[9]; }; }
struct KvafExecuteBatchGetKernelArgs { uintptr_t channel_entity, queue_state; };
struct KvafBatchGetQueueState { uint64_t cq_consumer_index, last_error, poisoned; };
struct KvafBatchGetDirectUrmaEntity { uint64_t cq_depth, cq_va, cqe_size, cq_db_va; };
namespace kvaf_device { void CleanCacheLines(uint8_t*,size_t) {} }
static uint64_t GetSystemCycle() { static uint64_t tick; return ++tick; }
struct CqAccess {
    uint8_t* ring;
    uint64_t stride;
    uint32_t* doorbell;
    KvafBatchGetQueueState* queue;
    static unsigned reads;
    static bool concurrent;
    uint32_t Read(uint32_t slot) {
        ++reads;
        if (concurrent) ++queue->cq_consumer_index;
        return reinterpret_cast<uint32_t*>(ring)[slot];
    }
};
unsigned CqAccess::reads=0;
bool CqAccess::concurrent=false;
#include "window_gate.h"
using namespace bs20_window_gate;
int main() {
    constexpr unsigned rowId=1;
    rotating::Row rows[2]{}; auto& row = rows[rowId];
    row = {{8,0,1,2},{1,0,3,4},3};
    uint32_t ring[8]{}, db=91;
    KvafBatchGetDirectUrmaEntity entity{8,uintptr_t(ring),4,uintptr_t(&db)};
    KvafBatchGetQueueState queue{6,0,0};
    KvafExecuteBatchGetKernelArgs args[4]{};
    args[2*rowId] = {uintptr_t(&entity),uintptr_t(&queue)};
    rotating::Context context{{4},uintptr_t(rows),uintptr_t(args)};
    terminal_runtime::Binding binding{};
    uint64_t words[(1+2*4)*16]{};
    binding.reserved[7]=uintptr_t(words);
    auto check = [&](unsigned q, bool safe, unsigned batches, Receipt expected, unsigned reads) {
        CqAccess::reads=0;
        BeforePost(&binding,&context,rowId,q,safe,batches);
        assert(words[(1+4*rowId+q)*16]==expected && CqAccess::reads==reads && db==91);
    };
    check(3,true,4,Disabled,0);
    words[0]=1;
    for (unsigned q : {0U,1U}) check(q,true,4,NotEligible,0);
    check(3,false,4,NotEligible,0);
    check(2,true,1,NotEligible,0);
    // W3 is the third posted epoch. CQ cursor 6 + two entries wraps to slot 0,
    // owner parity 1; every other slot is intentionally stale or poisoned.
    for (unsigned i=1;i<8;++i) ring[i]=0x10004;
    check(2,true,4,AlreadyReady,1);
    ring[0]=4;
    check(3,true,4,BudgetReached,kMaxProbes);
    ring[0]=0;
    assert(queue.cq_consumer_index==6 && row.pending==3);
    row.epochOrder[2]=5;
    check(3,true,4,Bypass,0);
    row.epochOrder[2]=3;
    row.pending=2;
    check(2,true,4,Bypass,0);
    row.pending=3;
    queue.poisoned=1;
    check(2,true,4,Bypass,0);
    queue.poisoned=0;
    CqAccess::concurrent=true;
    check(3,true,4,Bypass,1);
    assert(queue.cq_consumer_index==7 && row.pending==3);
}
""")
    binary = tmp_path / "row"
    header_dir = Path(__file__).parent / "support" / "bs20_stage_native"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(header_dir),
                    str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
