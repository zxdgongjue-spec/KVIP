# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual cube branch with checked mock pipe events and L1 tags."""
from pathlib import Path
import shutil
import subprocess

import pytest


def test_first_w1_loads_are_consumed_once(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the L1 prefill protocol check")
    op = Path(__file__).resolve().parents[3] / "csrc/operators/lightning_indexer_with_fetch"
    cube = (op / "op_kernel/indexer/indexer_cube.h").read_text()
    begin = cube.index("#if KVIP_W1_L1_PREFILL && KVIP_LARGE_BATCH_LI\ntemplate <typename QLIT>")
    end = cube.index("template <typename QLIT>\n__aicore__ inline void QLIMatmul<QLIT>::KeyNd2Nz(", begin)
    alloc = cube.index("template <typename QLIT>\n__aicore__ inline void QLIMatmul<QLIT>::AllocEventID()")
    release = cube.index("} // namespace QLIKernel", alloc)
    source = tmp_path / "w1_protocol.cpp"
    source.write_text(r"""
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

#define __aicore__
#define KVIP_W1_L1_PREFILL 1
#define KVIP_LARGE_BATCH_LI 1
#define KVIP_PIPE_PARAM
#define KVIP_PIPE_SAMPLE(...)
#define KVIP_TRACE_END(...)
#define PAGE_ATTENTION true

enum class HardEvent { MTE1_MTE2, MTE2_MTE1, M_MTE1, MTE1_M, FIX_M };
std::array<std::array<bool, 8>, 5> events{};
template <HardEvent Event> void SetFlag(int slot) {
    auto& state = events.at(unsigned(Event)).at(slot);
    assert(!state);
    state = true;
}
template <HardEvent Event> void WaitFlag(int slot) {
    auto& state = events.at(unsigned(Event)).at(slot);
    assert(state);
    state = false;
}
int credit_waits = 0;
template <int Mode, int Pipe> void CrossCoreWaitFlag(int) { ++credit_waits; }
template <int Mode, int Pipe> void CrossCoreSetFlag(int) {}
constexpr int PIPE_FIX = 0;
void SetMMLayoutTransform(bool) {}
uint64_t CeilDiv(uint64_t n, uint64_t d) { return (n + d - 1) / d; }
uint64_t CeilAlign(uint64_t n, uint64_t d) { return CeilDiv(n, d) * d; }

namespace QLICommon {
struct ConstInfo {
    static constexpr int QLI_SYNC_MODE4 = 4, CROSS_VC_EVENT = 0, CROSS_CV_EVENT = 2, AIV0_AIV1_OFFSET = 16;
};
struct RunInfo {
    uint64_t loop, s2Idx, actS2Size, actualSingleProcessSInnerSize;
    uint64_t actMBaseSize = 128;
    bool isFirstS2InnerLoop = false, isLastS2InnerLoop = false, isValid = true;
    bool LoadQuery() const { return isFirstS2InnerLoop; }
    bool ReleaseQuery() const { return isLastS2InnerLoop; }
};
}
template <class T> struct QLIMatmul {
    using RunInfo = QLICommon::RunInfo;
    void AllocEventID();
    void FreeEventID();
    void PrefillFirstMm1(const RunInfo&);
    void ComputeMm1(const RunInfo&);
    static constexpr uint32_t KEY_BUF_NUM = 3, QUERY_BUF_NUM = 2, L0_BUF_NUM = 2;
    static constexpr uint32_t KEY_MTE1_MTE2_EVENT = 2, QUERY_MTE1_MTE2_EVENT = 5;
    static constexpr uint32_t MTE2_MTE1_EVENT = 2, M_MTE1_EVENT = 3, MTE1_M_EVENT = 2, FIX_M_EVENT = 2;
    static constexpr uint32_t S2_BASIC_BLOCK_L0 = 128;
    struct { uint64_t s2BaseSize = 128, mBaseSize = 128, gSize = 32; } constInfo_;
    uint64_t s2BasicBlock_ = 256, keyGmStart_ = 0, keyLoadedSize_ = 0;
    uint64_t keyL1BufIdx_ = 0, queryL1Mte2BufIdx_ = 0, queryL1Mte1BufIdx_ = 0, l0BufIdx_ = 0;
    bool isKeyCacheValid_ = false, firstMm1Prefilled_ = false;
    std::array<uint64_t, KEY_BUF_NUM> key_starts{};
    std::array<bool, QUERY_BUF_NUM> queries{};
    uint64_t key_l0 = 0;
    int key_loads = 0, query_loads = 0;
    std::vector<uint64_t> mmads;

    void KeyNd2NzForPA(uint64_t n, uint64_t start, const RunInfo& info) {
        assert(n && start + n <= info.actS2Size);
        key_starts[keyL1BufIdx_ % KEY_BUF_NUM] = start;
        ++key_loads;
    }
    void KeyNd2Nz(uint64_t n, uint64_t start, const RunInfo& info) { KeyNd2NzForPA(n, start, info); }
    void QueryNd2Nz(uint64_t, uint64_t, const RunInfo&) {
        queries[queryL1Mte2BufIdx_ % QUERY_BUF_NUM] = true;
        ++query_loads;
    }
    void LoadQueryToL0a(uint64_t, uint64_t, uint64_t, uint64_t, const RunInfo&) {
        assert(queries[queryL1Mte1BufIdx_ % QUERY_BUF_NUM]);
    }
    void LoadKeyToL0b(uint64_t offset, uint64_t, uint64_t, const RunInfo& info) {
        key_l0 = key_starts[keyL1BufIdx_ % KEY_BUF_NUM] + offset;
        assert(key_l0 == info.s2Idx * 128);
    }
    void ComputeL0c(uint64_t, uint64_t, const RunInfo&) { mmads.push_back(key_l0); }
    void Fixp(uint64_t, uint64_t, uint64_t, uint64_t, const RunInfo&) {}
};
""" + cube[begin:end] + cube[alloc:release] + r"""
void run_window(QLIMatmul<int>& op, uint64_t start, uint64_t tiles, uint64_t act, bool prefill) {
    using Info = QLICommon::RunInfo;
    auto info = Info{0, start, act, std::min<uint64_t>(128, act - 128 * start)};
    info.isFirstS2InnerLoop = true;
    info.isLastS2InnerLoop = tiles == 1;
    const int first_wait = credit_waits;
    const size_t first_result = op.mmads.size();
    if (prefill) op.PrefillFirstMm1(info);
    const bool early = op.firstMm1Prefilled_;
    assert(early == (prefill && tiles >= 2 && act >= start * 128 + 256));
    assert(op.mmads.size() == first_result && credit_waits == first_wait);
    if (!early) op.AllocEventID();
    const int q_loads = op.query_loads, k_loads = op.key_loads;
    for (uint64_t t = 0; t < tiles; ++t) {
        info.loop = t;
        info.s2Idx = start + t;
        info.actualSingleProcessSInnerSize = std::min<uint64_t>(128, act - 128 * info.s2Idx);
        info.isFirstS2InnerLoop = t == 0;
        info.isLastS2InnerLoop = t + 1 == tiles;
        op.ComputeMm1(info);
        if (t == 0 && early) {
            assert(op.query_loads == q_loads && op.key_loads == k_loads);
            assert(!op.firstMm1Prefilled_);
        }
    }
    op.FreeEventID();
    assert(credit_waits - first_wait == 2 * tiles);
    for (const auto& pipe : events) for (bool value : pipe) assert(!value);
}

int main() {
    for (uint64_t tiles : {1, 2, 3, 4, 32}) {
        for (uint64_t tail : {0, 100}) {
            const uint64_t start = 32, act = (start + tiles) * 128 - tail;
            QLIMatmul<int> baseline, candidate;
            run_window(baseline, start, tiles, act, false);
            run_window(candidate, start, tiles, act, true);
            run_window(baseline, start + tiles + 1, 3, act + 8 * 128, false);
            run_window(candidate, start + tiles + 1, 3, act + 8 * 128, false);
            assert(baseline.mmads == candidate.mmads);
            assert(baseline.key_loads == candidate.key_loads && baseline.query_loads == candidate.query_loads);
        }
    }
}
""")
    binary = tmp_path / "w1_protocol"
    subprocess.run([compiler, "-std=c++17", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
