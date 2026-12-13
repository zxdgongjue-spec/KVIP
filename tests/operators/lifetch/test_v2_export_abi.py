"""Exercise the host launch ABI and device descriptor semantics without transport hardware."""
import ctypes
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest


OPERATOR = Path(__file__).resolve().parents[3] / "csrc/operators/lifetchv2"


@pytest.mark.parametrize("workers", [6, 7])
def test_post_worker_completion_bounds_are_per_stream_and_profile_only(workers):
    from v2_bench import read_worker_bounds

    data = (ctypes.c_uint64 * (16 + 2 * 17 * 8))()
    args = [0] * 30
    args[14] = (ctypes.addressof(data) + 63) & ~63
    args[15] = args[14] + 128
    args[24], args[26] = workers, 1
    for i in range(workers):
        ctypes.c_uint64.from_address(args[15] + (17 + i) * 64).value = 1200 - 10 * i

    def copy(dst, capacity, src, size, mode):
        assert mode == 2 and capacity == size == workers * 64
        ctypes.memmove(dst, src, size)
        return 0

    assert read_worker_bounds(copy, args, workers, 1000) == [200 - 10 * i for i in range(workers)]
    with pytest.raises(ValueError, match="stale"):
        read_worker_bounds(copy, args, workers, 1200)
    with pytest.raises(RuntimeError, match="stamp read"):
        read_worker_bounds(lambda *args: 1, args, workers, 1000)
    args[26] = 0
    with pytest.raises(ValueError, match="profiled"):
        read_worker_bounds(copy, args, workers, 1000)


@pytest.mark.parametrize("block", [0, 1, 8, 0x11, 0x21, 0x31, 0x71, 0xB1, 0xF1, 0x131, 0x171, 0x1B1, 0x1F1, 0x331, 0x3B1])
def test_private_stripe_order_round_trip(block):
    from b16_ccu_pipeline import MIX_ARGS
    from v2_bench import apply_post_order, read_post_headers

    status = (ctypes.c_uint64 * 6)(0x4b56414643435552, 11, 0, 0, 448, 7)
    header = (ctypes.c_uint64 * (7 * 144 + 2))()
    for i in range(7):
        header[144 * i + 6] = 64
    header[-1] = block
    row = [0] * 12 + [ctypes.addressof(header), ctypes.sizeof(header), ctypes.addressof(status), 0, 0,
                      32768, 0, 0, 0, 656, 128, 64, 7, 0, 1, 0, 1, 0]
    blob = bytearray(MIX_ARGS.pack(*row) * 5)
    apply_post_order(blob, block)
    leases = list(MIX_ARGS.iter_unpack(blob))
    row[16] = (0x504F535400000000 | block) if block else 0
    assert leases == [tuple(row)] * 5

    def copy(dst, capacity, src, size, mode):
        ctypes.memmove(dst, src, size)
        return 0

    assert read_post_headers(copy, leases, 7, block) == [
        dict(sequence=11, reads=448, active_workers=7, worker_reads=[64] * 7, stripe_block=block)] * 5
    header[-1] = 9
    with pytest.raises(AssertionError, match="stripe_block"):
        read_post_headers(copy, leases, 7, block)
    for index, invalid in ((16, 3), (17, 8192), (24, 6), (25, 2), (29, 1)):
        bad = row.copy()
        bad[16] = 0
        bad[index] = invalid
        with pytest.raises(ValueError, match="private"):
            apply_post_order(bytearray(MIX_ARGS.pack(*bad) * 5), block)
    for invalid in (4, 0x41, 0x101, 0x121, 0x231, 0x2B1, 0x371, 0x3F1, True):
        with pytest.raises(ValueError, match="order"):
            apply_post_order(blob, invalid)


@pytest.mark.parametrize("workers", [6, 7])
def test_read_post_headers_uses_lease_status_and_w64_worker_slots(workers):
    from v2_bench import read_post_headers

    status = (ctypes.c_uint64 * 6)(0x4b56414643435552, 17, 0, 0, 557, workers)
    headers = (ctypes.c_uint64 * (144 * workers))()
    loads = [128, 128, 109, 64, 64, 64] if workers == 6 else [128, 109, 64, 64, 64, 64, 64]
    for i, n in enumerate(loads):
        headers[144 * i + 6] = n
    args = [0] * 12 + [ctypes.addressof(headers), ctypes.sizeof(headers), ctypes.addressof(status)]

    def copy(dst, capacity, src, size, mode):
        assert mode == 2 and size == capacity
        ctypes.memmove(dst, src, size)
        return 0

    assert read_post_headers(copy, [args], workers) == [dict(sequence=17, reads=557, active_workers=workers, worker_reads=loads)]
    status[2] = 7
    with pytest.raises(AssertionError, match="publication"):
        read_post_headers(copy, [args], workers)
    with pytest.raises(RuntimeError, match="publication"):
        read_post_headers(lambda *args: 1, [args])


def test_fast_post_vote_readback_preserves_high_words_and_ub_fallback():
    from v2_bench import fast_post_evidence

    class State(np.ndarray):
        def cpu(self):
            return self

        def numpy(self):
            return np.asarray(self)

    state = np.full((20, 29, 32), -1, dtype=np.int32).view(State)
    votes = np.arange(80, dtype=np.int64).reshape(20, 4) + (1 << 54) + 0xFFFFFFE0
    flags = np.ones((20, 4), dtype=np.int32)
    flags[7, 3] = 0
    state[:, 26, 8:16] = votes.view(np.int32)
    state[:, 26, 16:20] = flags
    fields = fast_post_evidence(state)
    np.testing.assert_array_equal(fields["post_commit_stamps"], votes)
    np.testing.assert_array_equal(fields["post_ub_packed"], flags)
    with pytest.raises(AssertionError, match="evidence layout"):
        fast_post_evidence(state[:19])


@pytest.mark.parametrize("alignment", [384, 448, 896, 64, 128])
@pytest.mark.parametrize("sizes", [(2953, 2981, 2830, 3271, 2464), (895, 0, 2, 766, 1), (0,) * 5])
def test_aligned_post_carry_matches_raw_ledger(sizes, alignment):
    from v2_bench import CARRY_WORDS, POST7_CARRY_WORDS, check_post_carry

    args = [0] * 12
    args[6], args[8], args[10] = 1 << 40, 1 << 42, 1 << 63
    positions = np.arange(sum(sizes), dtype=np.int32)
    bases = np.uint64(args[8]) + np.arange(len(positions) // 128 + 1, dtype=np.uint64) * 128 * 656
    raw = (positions // 128, positions % 128 * 656, positions[::-1])
    ends = np.cumsum(sizes).tolist()
    groups = [tuple(col[a:b] for col in raw) for a, b in zip([0] + ends, ends)]
    words = CARRY_WORDS if alignment == 384 else POST7_CARRY_WORDS
    assert words == 8 + 2 * (384 if alignment == 384 else 896)
    carry = np.full((4, words), 0xdeadbeef, dtype=np.uint64)
    for i, end in enumerate(ends[:-1]):
        carry[i, 0] = end % alignment
        if alignment == 128:
            carry[i, 1] = (end // 128 + 3 * (i + 1)) % 7
        for j, pos in enumerate(range(end - end % alignment, end)):
            carry[i, 8 + j * 2] = args[10] + 656 * pos
            carry[i, 9 + j * 2] = args[6] + 656 * (len(positions) - 1 - pos)
    check_post_carry(carry, groups, bases, args, alignment)
    if alignment == 896:
        # The original protocol ignores carry[1]. Fast896 pins it to zero.
        with pytest.raises(AssertionError, match="cursor"):
            check_post_carry(carry, groups, bases, args, alignment, post_prefetch=True)
        carry[:, 1] = 0
        check_post_carry(carry, groups, bases, args, alignment, post_prefetch=True)
    if alignment == 128:
        bad = carry.copy()
        bad[2, 1] += np.uint64(1)
        with pytest.raises(AssertionError, match="cursor"):
            check_post_carry(bad, groups, bases, args, alignment)
    for column in (0, 8, 9) if sizes[0] else (0,):
        bad = carry.copy()
        bad[0, column] += np.uint64(1)
        with pytest.raises(AssertionError, match="Incorrect Post carry"):
            check_post_carry(bad, groups, bases, args, alignment)
    with pytest.raises(AssertionError, match="Incomplete"):
        check_post_carry(carry[:, :-8], groups, bases, args, alignment)


@pytest.mark.parametrize("alignment,expected", [
    (0, [2953, 2981, 2830, 3271, 2464]),
    (64, [2944, 2944, 2816, 3328, 2467]),
    (448, [2688, 3136, 2688, 3136, 2851]),
    (896, [2688, 2688, 2688, 3584, 2851]),
])
def test_gate_control_prefills_only_the_five_issued_lists(alignment, expected):
    from v2_bench import post_prefill_layouts

    counts = [n for length in (2953, 2981, 2830, 3271, 2464) for n in (length, 0, 0, 0)]
    result = post_prefill_layouts(counts, gate_experiment=True, prefill_whole=False, post_alignment=alignment)
    assert result == {("aligned" if alignment else "rows"): expected}
    for whole in (False, True):
        controls = post_prefill_layouts(counts, gate_experiment=False, prefill_whole=whole, post_alignment=0)
        assert list(controls) == (["rows", "aligned", "whole"] if whole else ["rows", "aligned"])
        assert controls["aligned"] == [2688, 3072, 2688, 3456, 2595]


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
