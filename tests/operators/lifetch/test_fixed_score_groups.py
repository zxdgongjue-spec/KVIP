"""Check the graph's real launch policy, device tile partition and capture-owned ready flags."""
import ctypes
import shutil
import struct
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from kvip.operators.lifetch.terminal import TerminalLeaseBinding
from kvip.operators.lifetch.tiling import RuntimeShape


def test_fixed_score_geometry_and_binding(tmp_path):
    operator = Path(__file__).resolve().parents[3] / "csrc/operators/lightning_indexer_with_fetch"
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for fixed Q4 scheduling")
    source = tmp_path / "policy.cpp"
    source.write_text(
        """
#include "score_reassign.h"
#include <cassert>
#include <initializer_list>
extern "C" uint32_t kvip_fixed_q4_reassign_cold_groups(const rotating::RuntimeShape* s) {
    return fixed_score_reassign::ColdGroups(*s);
}
extern "C" void prove_tiles() {
    for (uint32_t batch : {1u, 2u, 4u, 8u}) {
        const uint32_t parts = fixed_score::GroupsPerRow(batch) / 2;
        for (uint32_t n = 0; n <= 1025; ++n) {
            uint32_t next = 128;
            for (uint32_t p = 0; p < parts; ++p) {
                auto range = fixed_score::Split(128, 128+n, p, parts);
                assert(range.begin == next && range.end >= range.begin);
                assert(range.end - range.begin >= n / parts);
                assert(range.end - range.begin <= (n + parts-1) / parts);
                next = range.end;
            }
            assert(next == 128+n);
        }
    }
}
"""
    )
    lib = tmp_path / "policy.so"
    subprocess.run([compiler, "-std=c++17", "-shared", "-fPIC", "-I", str(operator / "include"),
                    "-I", str(operator / "op_kernel/indexer"), str(source), "-o", str(lib)], check=True)
    library = ctypes.CDLL(str(lib))
    library.prove_tiles()

    class Tensor:
        def __init__(self, dims=None, data=None):
            self.dims, self.data = dims, data

        def data_ptr(self):
            return id(self)

    torch = SimpleNamespace(
        zeros=lambda dims, **kw: Tensor(dims),
        empty=lambda dims, **kw: Tensor(dims),
        tensor=lambda data, **kw: Tensor(data=data),
        int32=None, int64=None, uint8=None,
    )
    shapes = [
        (1, 131072, 16), (2, 131072, 32), (4, 131072, 32), (8, 131072, 32),
        (16, 131328, 0), (20, 131328, 0), (24, 131328, 0), (28, 131328, 0),
        (32, 131328, 0), (4, 524544, 0),
    ]
    for batch, history, expected in shapes:
        shape = RuntimeShape()
        for key, value in dict(batch=batch, history=history, resident=16384, aicCount=32,
                               indexHeads=32, splitQ=1, rounds=min(4, batch*2),
                               liCores=batch*2, finalWorkers=4, tokenBytes=656,
                               serviceAics=(batch+1)//2, serviceLanes=2*((batch+1)//2)).items():
            setattr(shape, key, value)
        lease = object.__new__(TerminalLeaseBinding)
        lease.rotating = SimpleNamespace(runtime_shape=shape, torch=torch, device=None, library=library)
        lease.args, lease.templates = Tensor(), Tensor()
        lease.attach_workspace(SimpleNamespace(rotating=lease.rotating, workspace=Tensor()))
        fields = struct.unpack("<6Q2I9Q", bytes(lease.workspace.data))
        if expected:
            assert lease.fixed_score_ready.dims == (2 * expected, 32)
            assert fields[11] == lease.fixed_score_ready.data_ptr()
            assert fields[13] == lease.window_q1_scratch.data_ptr()
        else:
            assert lease.fixed_score_ready is None
            assert fields[11] == fields[13] == 0


def test_disjoint_windows_return_key_bank_and_keep_query(tmp_path):
    """Run the production range loop against a model of the cube's two-tile K loads."""
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for native LI scheduling")
    operators = Path(__file__).resolve().parents[3] / "csrc/operators"
    indexer = operators / "lightning_indexer_with_fetch/op_kernel/indexer/indexer.h"
    native = indexer.read_text()
    start = native.index("template <typename QLIT>\n__aicore__ inline void QuantLightningIndexerKernel<QLIT>::ScanSequenceHalf(")
    end = native.index("\n#if !V9_UBMEM\n}\n\n// Score the recent range", start)
    source = tmp_path / "bank.cpp"
    source.write_text(
        r"""
#include <algorithm>
#include <cassert>
#include <initializer_list>
#include "fixed_score_groups.h"
namespace rotating {
#include "sequence_schedule.h"
}
#define __aicore__
#define V9_UBMEM 0
#define KVIP_FIXED_SCORE_SHARDS 1
#define ASCEND_IS_AIC (true)
namespace QLICommon {
constexpr unsigned KScaleTiles=4;
struct RunInfo {
    unsigned tile;
    bool isFirstS2InnerLoop, isLastS2InnerLoop, reuseQuery=false, retainQuery=false;
};
}
struct Cube {
    unsigned history, begin=0, end=0, loads=0, releases=0;
    bool occupied=false;
    void ComputeMm1(const QLICommon::RunInfo& i) {
        if (!occupied || i.tile < begin || i.tile >= end) {
            // A cache miss needs the current KEY_MTE1_MTE2 credit.
            assert(!occupied);
            begin=i.tile;
            end=std::min(history, begin+2);
            occupied=true;
        }
        if (i.tile+1 == end || i.isLastS2InnerLoop) occupied=false;
        if (i.isFirstS2InnerLoop && !i.reuseQuery) ++loads;
        if (i.isLastS2InnerLoop && !i.retainQuery) ++releases;
    }
};
template<class T> struct QuantLightningIndexerKernel {
    struct { unsigned s2Start; } splitCoreInfo;
    struct { unsigned s2LoopEnd, validS2Len; } tempLoopInfo;
    Cube matmulService{};
    struct { void ProcessVec1(QLICommon::RunInfo, unsigned, bool) {} } vectorService;
    static constexpr unsigned S2_BASE_SIZE=128;
    void CalcRunInfo(unsigned, unsigned tile, QLICommon::RunInfo& out, unsigned, unsigned) { out.tile=tile; }
    void ScanSequenceHalf(unsigned,unsigned,unsigned,unsigned&,unsigned&,bool,bool=false);
};
"""
        + native[start:end] + "\n}\n"
        + r"""
int main() {
    // A disjoint recent range can reuse the same Q after the hot range.
    QuantLightningIndexerKernel<int> recent;
    recent.matmulService.history = 32;
    unsigned loop = 0, scale = 0;
    recent.ScanSequenceHalf(0, 3, 0, loop, scale, false);
    assert(!recent.matmulService.occupied && !recent.matmulService.releases);
    recent.ScanSequenceHalf(20, 21, 0, loop, scale, true);
    assert(!recent.matmulService.occupied && recent.matmulService.loads == 1 && recent.matmulService.releases == 1);
    for (unsigned history : {131072u,131328u}) for (unsigned batch : {1u,2u,4u,8u}) {
        rotating::RuntimeShape s{};
        s.batch=batch; s.history=history; s.resident=16384; s.indexHeads=32; s.aicCount=32;
        s.rounds=batch==1 ? 2 : 4; s.splitQ=1; s.tokenBytes=656;
        assert(!rotating::PrepareShape(&s));
        auto half=rotating::SequenceHalfWindow(s)/128, parts=fixed_score::LaunchGroups(s)/(2*batch);
        for (unsigned side=0; side<2; ++side) for (unsigned p=0; p<parts; ++p) {
            QuantLightningIndexerKernel<int> op;
            op.matmulService.history=history/128;
            unsigned loop=0, scale=0;
            for (unsigned epoch=1; epoch<s.rounds; ++epoch) {
                auto begin=s.resident/128+(2*(epoch-1)+side)*half;
                auto slice=fixed_score::Split(begin,std::min(begin+half,history/128),p,parts);
                bool last=epoch+1==s.rounds;
                op.ScanSequenceHalf(slice.begin,slice.end,side,loop,scale,last);
                assert(!op.matmulService.occupied);
                assert(op.matmulService.loads==1 && op.matmulService.releases==unsigned(last));
            }
        }
    }
}
"""
    )
    exe = tmp_path / "bank"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(operators / "lightning_indexer_with_fetch/include"),
                    "-I", str(operators / "common/lifetch"), str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True, timeout=5)
