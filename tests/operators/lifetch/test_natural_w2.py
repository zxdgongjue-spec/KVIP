# SPDX-License-Identifier: Apache-2.0
"""Exercise exactly the Post fragment inserted in the natural device kernel."""
import hashlib
from pathlib import Path
import shutil
import subprocess

import pytest

from support.large_two_cold import stage_natural_w2


SUPPORT = Path(__file__).resolve().with_name("support")
NATIVE = SUPPORT / "large_two_cold_native"
HEADER = Path("csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h")
BELL = "            st_dev(uint32_t(head),reinterpret_cast<__gm__ uint32_t*>(db),0);"


@pytest.mark.parametrize("selective", [False, True])
def test_only_selected_doorbells_wait(tmp_path, selective):
    before = (SUPPORT.parents[3] / HEADER).read_text()
    copied = stage_natural_w2(NATIVE, tmp_path, 1998, selective=selective)
    after = (tmp_path / HEADER).read_text()
    begin = after.index("            // The caller has already skipped empty rows")
    if selective:
        begin -= len("#if !V9_SIMULATION\n")
        end = after.index("            if(captureIo && !firstDoorbell)", begin)
    else:
        end = after.index(BELL, begin)
    assert after[:begin] + after[end:] == before
    assert "if(!input.GetValue(64))continue;" in before[before.rindex("for(uint32_t b=", 0, begin):begin]
    assert (copied / "natural_w2_post.sha256").read_bytes() == hashlib.sha256(after.encode()).digest()
    assert before == (SUPPORT.parents[3] / HEADER).read_text()

    cxx = shutil.which("c++")
    if not cxx:
        pytest.skip("C++ compiler required for the device fragment")
    fragment = tmp_path / "actual.inc"
    fragment.write_text(after[begin:end] + BELL)
    source = tmp_path / "test.cpp"
    source.write_text("""
#include <cstdint>
#include <initializer_list>
#define __gm__
uint64_t ticks, head, db;
unsigned bells;
struct RowCount { unsigned n; unsigned GetValue(unsigned index) { return index == 64 ? n : 0; } } input;
uint64_t GetSystemCycle() { return ++ticks; }
void st_dev(uint32_t h, uint32_t* p, uint32_t) { *p = h; ++bells; }
int main() {
  for (unsigned size : {1U, 127U, 128U, 129U, 256U})
  for (unsigned rt_batch = 20; rt_batch <= 32; rt_batch += 4)
    for (unsigned epoch = 0; epoch < 4; ++epoch)
      for (unsigned b = 0; b < rt_batch; ++b) {
        input.n=size; uint32_t out = 0;
        db = reinterpret_cast<uintptr_t>(&out);
        head = 17 + b; bells = 0; ticks = 0;
#include "actual.inc"
        const bool enabled = SELECTIVE ? (rt_batch >= 24 && size >= 128) : (rt_batch == 32);
        const auto delay = enabled && epoch == 1 ? (b % 4) * 1998U : 0U;
        if (bells != 1 || out != head || ticks != (delay ? delay + 1 : 0)) return 1;
      }
}
""".replace("SELECTIVE", str(int(selective))))
    binary = tmp_path / "check"
    subprocess.run([cxx, "-std=c++11", str(source), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)


@pytest.mark.parametrize("ticks", [False, 0, -1, 1.5, 10001])
def test_invalid_step_does_not_build(tmp_path, ticks):
    with pytest.raises(ValueError, match="two-microsecond"):
        stage_natural_w2(NATIVE, tmp_path, ticks)
