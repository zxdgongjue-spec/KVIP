"""Exercise the host launch ABI and device descriptor semantics without transport hardware."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest


OPERATOR = Path(__file__).resolve().parents[3] / "csrc/operators/lifetchv2"


def test_read_post_headers_uses_lease_status_and_w64_worker_slots():
    from v2_bench import read_post_headers

    status = (ctypes.c_uint64 * 6)(0x4b56414643435552, 17, 0, 0, 557, 6)
    headers = (ctypes.c_uint64 * (144 * 6))()
    loads = [128, 128, 109, 64, 64, 64]
    for i, n in enumerate(loads):
        headers[144 * i + 6] = n
    args = [0] * 12 + [ctypes.addressof(headers), ctypes.sizeof(headers), ctypes.addressof(status)]

    def copy(dst, capacity, src, size, mode):
        assert mode == 2 and size == capacity
        ctypes.memmove(dst, src, size)
        return 0

    assert read_post_headers(copy, [args]) == [dict(sequence=17, reads=557, active_workers=6, worker_reads=loads)]
    status[2] = 7
    with pytest.raises(AssertionError, match="publication"):
        read_post_headers(copy, [args])
    with pytest.raises(RuntimeError, match="publication"):
        read_post_headers(lambda *args: 1, [args])


@pytest.mark.parametrize("sizes", [(2953, 2981, 2830, 3271, 2464), (383, 0, 2, 766, 1), (0,) * 5])
def test_aligned_post_carry_matches_raw_ledger(sizes):
    from v2_bench import CARRY_WORDS, check_post_carry

    args = [0] * 12
    args[6], args[8], args[10] = 1 << 40, 1 << 42, 1 << 63
    positions = np.arange(sum(sizes), dtype=np.int32)
    bases = np.uint64(args[8]) + np.arange(len(positions) // 128 + 1, dtype=np.uint64) * 128 * 656
    raw = (positions // 128, positions % 128 * 656, positions[::-1])
    ends = np.cumsum(sizes).tolist()
    groups = [tuple(col[a:b] for col in raw) for a, b in zip([0] + ends, ends)]
    carry = np.full((4, CARRY_WORDS), 0xdeadbeef, dtype=np.uint64)
    for i, end in enumerate(ends[:-1]):
        carry[i, 0] = end % 384
        for j, pos in enumerate(range(end - end % 384, end)):
            carry[i, 8 + j * 2] = args[10] + 656 * pos
            carry[i, 9 + j * 2] = args[6] + 656 * (len(positions) - 1 - pos)
    check_post_carry(carry, groups, bases, args)
    for column in (0, 8, 9) if sizes[0] else (0,):
        bad = carry.copy()
        bad[0, column] += np.uint64(1)
        with pytest.raises(AssertionError, match="Incorrect Post carry"):
            check_post_carry(bad, groups, bases, args)


def test_launch_and_descriptor_publication(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required")
    acl = tmp_path / "acl"
    acl.mkdir()
    (acl / "acl.h").write_text("#define ACL_SUCCESS 0\n#define ACL_ERROR_INVALID_PARAM 7\n")
    binary = tmp_path / "export_test"
    subprocess.run([
        compiler, "-std=c++17", "-pthread", "-I", str(tmp_path), "-I", str(OPERATOR / "include"),
        "-I", str(OPERATOR / "op_host"), "-I", str(OPERATOR / "op_kernel"),
        str(Path(__file__).with_name("support") / "v2_export_abi_test.cpp"),
        "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_post_stripe_layout(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required")
    binary = tmp_path / "stripe_test"
    subprocess.run([
        compiler, "-std=c++17", "-O2", "-I", str(OPERATOR / "include"),
        str(Path(__file__).with_name("support") / "v2_post_stripe_test.cpp"), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
