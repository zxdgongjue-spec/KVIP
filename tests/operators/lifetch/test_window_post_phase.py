# SPDX-License-Identifier: Apache-2.0
"""Exercise the actual doorbell fragment using CPU-backed device registers and a clock."""
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from support import window_post_phase as phase


@pytest.fixture(scope="module")
def device_fragment(tmp_path_factory):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required for the native doorbell fragment")
    folder = tmp_path_factory.mktemp("window-post-phase")
    program = folder / "phase.cpp"
    program.write_text(r"""
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#define __gm__
namespace rotating { struct Context { std::uint64_t padding; }; }
namespace kvaf_device { void CleanCacheLines(uint8_t*, uint32_t) {} }
uint64_t clock_tick{}, observed_issue{}, bells{};
uint32_t core{};
uint64_t GetSystemCycle(){return ++clock_tick;}
uint32_t GetBlockIdx(){return core;}
void st_dev(uint32_t head, uint32_t* p, uint32_t){*p=head; observed_issue=clock_tick; ++bells;}
struct Input { uint32_t count; uint32_t GetValue(uint32_t) const {return count;} };
struct Bound { rotating::Context ctx; uint64_t pointers[4]; };
int main(int argc, char** argv){
    if(argc!=2)return 1;
    const int target=std::atoi(argv[1]);
    alignas(64) uint32_t words[32*4*16]{};
    Bound bound{};bound.pointers[3]=reinterpret_cast<uint64_t>(words);auto ctx=&bound.ctx;
    for(uint32_t b=0;b<32;++b)for(uint32_t epoch=0;epoch<4;++epoch) {
        uint32_t* rec=words+(b*4+epoch)*16;
        core=2*b; clock_tick=1000; observed_issue=bells=0;
        rec[14]=static_cast<int>(epoch)==target?2*(b%4):0;
        Input input{(b+epoch)%9};
        if(!input.count)continue;
        uint32_t doorbell=0;uint64_t db=reinterpret_cast<uint64_t>(&doorbell);
        uint64_t head=1234+input.count;
#include "window_post_phase.inc"
        if(bells!=1 || doorbell!=head || stamps[2]!=observed_issue || clock_tick!=stamps[3])return 2;
    }
    std::fwrite(words, sizeof(words),1,stdout);
}
""")
    exe = folder / "phase"
    subprocess.run([compiler, "-std=c++17", "-O2", "-I", str(Path(phase.__file__).parent),
                    str(program), "-o", str(exe)], check=True)
    return exe


@pytest.mark.parametrize("label", phase.TARGET)
def test_native_doorbell_reports_exact_window_delay_and_owner(device_fragment, label):
    selected = phase.TARGET[label]
    raw = subprocess.check_output([str(device_fragment), str(-1 if selected is None else selected)])
    records = np.frombuffer(raw, np.uint32).reshape(32, 4, 16).copy()
    counts = np.fromfunction(lambda row, window: (row + window) % 9, (32, 4), dtype=int)
    sample = phase.check_phase(records, counts, label, 1.0)
    for r in range(32):
        for w in range(4):
            elapsed = sample["post_ticks"][r][w] - sample["ready_ticks"][r][w]
            expected = max(1, (r % 4)*2 if w == selected else 0) if counts[r, w] else 0
            assert elapsed == expected
    records[1, 1, 9] += 1
    with pytest.raises(ValueError, match="owner"):
        phase.check_phase(records, counts, label, 1.0)
