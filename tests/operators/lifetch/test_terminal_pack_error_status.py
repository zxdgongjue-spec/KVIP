# SPDX-License-Identifier: Apache-2.0
"""Source-level regression guard for the terminal PackUniqueLocal error word."""

from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[3]
TERMINAL = ROOT / "csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal"


def test_pack_error_word_is_reset_before_any_writer_and_early_return():
    pack = (TERMINAL / "parallel_post.h").read_text()
    emit = (TERMINAL / "emit.h").read_text()
    kernel = (TERMINAL / "kernel.cpp").read_text()

    start = pack.index("inline void PackUniqueLocal(")
    end = pack.index("inline void WaitFour(", start)
    body = pack[start:end]

    reset = re.search(r"if\s*\(\s*!tid\s*\)\s*error\s*\[\s*0\s*\]\s*=\s*0\s*;", body)
    barrier = body.find("asc_syncthreads();")
    capacity_return = body.find("if(counter[14])return;")
    first_atomic_writer = body.find("asc_atomic_or(error")
    emit_call = body.find("Emit(fullIds,outputSlots,error")

    assert reset is not None, "PackUniqueLocal must reset its OR-accumulated error word"
    assert reset.start() < barrier < capacity_return
    assert barrier < first_atomic_writer
    assert barrier < emit_call

    writers = pack + "\n" + emit
    values = re.findall(
        r"asc_atomic_or\s*\(\s*error\s*,\s*(0x[0-9a-fA-F]+|\d+)[uU]*\s*\)",
        writers,
    )
    mask = 0
    for value in values:
        mask |= int(value, 0)
    assert mask == 0x0B, f"unexpected pack-error mask: 0x{mask:x}"
    assert 392 & (0xFFFFFFFF ^ mask)

    assert re.search(r"postScratch\s*\[\s*bitmapWords\s*\+\s*8\s*\]\.GetPhyAddr\(\)", kernel)
    call = kernel.index("Simt::VF_CALL<PackUniqueLocal>")
    fence = kernel.index(
        "SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);",
        call,
    )
    read = kernel.index("uint32_t packError=postScratch.GetValue(bitmapWords+8);", call)
    assert call < fence < read
