# SPDX-License-Identifier: Apache-2.0
import numpy as np
import pytest
from correctness import FETCH_AB_MAGIC, validate_terminal_receipts


def test_request_and_completion_counts_on_bound_queues():
    # Row totals straddle the pacing boundary. Small Qs in a long row can
    # have fewer than four batches, and an empty Q has no CQ to consume.
    counts = np.array([[252, 1, 2, 0], [250, 1, 2, 3]])
    statuses = np.zeros((8, 4), dtype=np.uint64)
    statuses[:, 0] = FETCH_AB_MAGIC
    statuses[:, 1] = counts.ravel()
    statuses[:, 3] = [1, 1, 1, 0, 4, 1, 2, 3]
    validate_terminal_receipts(counts, statuses)

    for field in range(4):
        faulty = statuses.copy()
        faulty[-1, field] ^= np.uint64(1)
        with pytest.raises(RuntimeError, match="row=1 Q=4"):
            validate_terminal_receipts(counts, faulty)


def test_paired_queries_have_independent_receipts():
    counts = np.tile([256, 0, 300, 2], (32, 1))
    statuses = np.zeros((32 * 4, 4), dtype=np.uint64)
    statuses[:, 0] = FETCH_AB_MAGIC
    statuses[:, 1] = counts.ravel()
    statuses[:, 3] = counts.ravel() != 0
    validate_terminal_receipts(counts, statuses)
    statuses[2, 1] = statuses[0, 1]
    with pytest.raises(RuntimeError, match="row=0 Q=3"):
        validate_terminal_receipts(counts, statuses)


def test_active_and_padding_routes_past_query_64(tmp_path):
    import shutil
    import subprocess
    from pathlib import Path

    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the native output router")
    source = tmp_path / "routes.cpp"
    source.write_text(r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
#define __aicore__
#define __gm__
#include "terminal_runtime_abi.h"

enum class HardEvent { MTE3_V, V_MTE3 };
constexpr int EVENT_ID0 = 0;
template<HardEvent> void SetFlag(int) {}
template<HardEvent> void WaitFlag(int) {}
template<class T> struct LocalTensor {
    T* p;
    T GetValue(size_t i) const { return p[i]; }
};
template<class T> struct GlobalTensor {
    T* p;
    void SetGlobalBuffer(T* value) { p = value; }
    T* operator[](size_t i) const { return p+i; }
};
void DataCopy(uint32_t* dst, LocalTensor<uint32_t> src, size_t count) {
    std::copy_n(src.p, count, dst);
}
void Duplicate(LocalTensor<uint32_t> dst, uint32_t value, size_t count) {
    std::fill_n(dst.p, count, value);
}
#include "terminal_output_routes.h"

void check(uint32_t batch) {
    constexpr uint32_t k = 2048, sentinel = 407;
    const uint32_t queries = batch*4;
    const uint32_t words = queries > 64 ? terminal_runtime::kWideRouteWords : terminal_runtime::kSmallRouteWords;
    std::vector<uint32_t> out(queries*k, sentinel), slots(queries*k, sentinel);
    uint64_t update[24]{};
    update[22] = reinterpret_cast<uint64_t>(out.data());
    update[23] = reinterpret_cast<uint64_t>(slots.data());
    // Process in reverse so the destination normally precedes its source.
    // Each destination selects a different Q, with padding in every word.
    for (uint32_t remaining = queries; remaining; --remaining) {
        const uint32_t query = remaining-1;
        uint32_t activeAndPad[2*terminal_runtime::kWideRouteWords]{};
        for (uint32_t row = 0; row < queries; ++row) {
            const bool padding = row%11 == 0;
            if (!padding && (query == (row+41)%queries))
                activeAndPad[row/32] |= uint32_t(1) << (row%32);
            if (padding && query%4 == 0 && row/4 == query/4)
                activeAndPad[words+row/32] |= uint32_t(1) << (row%32);
        }
        std::vector<uint32_t> ids(k, query), positions(k, query+500);
        PublishTerminalOutputs(update,batch,query,{ids.data()},{positions.data()},{activeAndPad},0);
    }
    for (uint32_t row=0; row<queries; ++row) {
        const uint32_t want = (row+41)%queries;
        for (uint32_t i=0; i<k; ++i) {
            assert(out[row*k+i] == (row%11 ? want : UINT32_MAX));
            assert(slots[row*k+i] == (row%11 ? want+500 : UINT32_MAX));
        }
    }
}
int main() { for(auto b: {1,8,16,17,18,23,26,32}) check(b); }
""")
    terminal = (Path(__file__).resolve().parents[3] / "csrc/operators/lightning_indexer_with_fetch"
                / "op_kernel/terminal")
    exe = tmp_path / "routes"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(terminal), str(source), "-o", str(exe)], check=True)
    subprocess.run([str(exe)], check=True)
