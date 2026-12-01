#!/usr/bin/env python3
"""Exact baseline-vs-C2.3 MTP planner output and per-thread isolation test."""
import argparse
import ctypes as ct
import hashlib
import json
import struct
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

U = ct.c_uint32
B, Q = 16, 4

class Packed(ct.Structure):
    _fields_ = [
        ("label", U), ("mode", U), ("n", U), ("merge", U), ("gate", U),
        ("offsets", U * 33), ("tasks", (U * 4) * 256), ("visible", U * 64),
        ("row_offsets", U * 65), ("row_ids", U * 512),
        ("features", U * 9), ("loads", U * 32),
        ("predicted", ct.c_double), ("base", ct.c_double),
    ]

CASES = {
    "smoke": (8192, [8192] * 8 + [4096] * 8, [3, 4] * 8),
    "smoke_q2": (8192, [8192] * 8 + [4096] * 8, [2] * 4 + [4] * 12),
    "v05": (196608, [196608] * 2 + [32768] * 14, [4] * 16),
    "v07": (524288, [524288] * 2 + [65536] * 14, [4] * 16),
    "v08": (524288, [524288] + [32768] * 15, [4] * 16),
    "v09": (524288, [524288] * 8 + [131072] * 8, [3, 4] * 8),
    "v10": (524288, [524288] * 2 + [65536] * 14, [3, 4, 4, 4] * 4),
}

def make_fixture(name):
    _, ks, actual_q = CASES[name]
    gap = [0, 128, 129, 255] * 4 if name in ("smoke", "smoke_q2", "v09", "v10") else [0] * 16
    visible = [
        [k - d - n + q + 1 if q < n else 0 for q in range(Q)]
        for k, d, n in zip(ks, gap, actual_q)
    ]
    return ks, actual_q, visible

def snapshot(p):
    n = int(p.n)
    return (
        (int(p.label), int(p.mode), n, int(p.merge), int(p.gate)),
        tuple(int(x) for x in p.offsets),
        tuple(tuple(int(p.tasks[i][j]) for j in range(4)) for i in range(n)),
        tuple(int(x) for x in p.visible),
        tuple(int(x) for x in p.row_offsets),
        tuple(int(p.row_ids[i]) for i in range(2 * n)),
        tuple(int(x) for x in p.features),
        tuple(int(x) for x in p.loads),
        struct.pack("<d", p.predicted),
        struct.pack("<d", p.base),
    )

def load_planner(path):
    lib = ct.CDLL(str(Path(path).resolve()))
    fn = lib.mtp_plan
    fn.argtypes = [ct.POINTER(U), ct.POINTER(U), ct.c_int, ct.POINTER(Packed)]
    fn.restype = ct.c_int
    return lib, fn

def call(fn, name, mode):
    ks, _, visible = make_fixture(name)
    flat = [x for row in visible for x in row]
    ks_c = (U * B)(*ks)
    vis_c = (U * (B * Q))(*flat)
    out = Packed()
    rc = fn(ks_c, vis_c, mode, ct.byref(out))
    assert rc == 0, (name, mode, rc)
    assert 32 <= out.n <= 256
    return snapshot(out)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--baseline", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    assert ct.sizeof(Packed) == 6992, ct.sizeof(Packed)

    _, baseline_fn = load_planner(args.baseline)
    candidate_lib, candidate_fn = load_planner(args.candidate)
    workspace_bytes_fn = getattr(candidate_lib, "mtp_workspace_bytes", None)
    assert workspace_bytes_fn is not None, "candidate lacks mtp_workspace_bytes"
    workspace_bytes_fn.argtypes, workspace_bytes_fn.restype = [], ct.c_uint32
    workspace_bytes = int(workspace_bytes_fn())
    assert 60 * 1024 <= workspace_bytes <= 70 * 1024, workspace_bytes

    expected, records = {}, []
    jobs = [(name, mode) for name in CASES for mode in (0, 1)]
    for name, mode in jobs:
        old = call(baseline_fn, name, mode)
        new = call(candidate_fn, name, mode)
        assert old == new, f"planner semantic output changed: {name}/mode={mode}"
        key = f"{name}/mode={mode}"
        expected[key] = new
        records.append({
            "case": name, "mode": mode,
            "sha256": hashlib.sha256(repr(new).encode()).hexdigest(),
        })

    # CDLL calls release the GIL. Distinct Python worker threads exercise
    # distinct C++ thread_local PlannerWorkspace instances concurrently.
    def parallel_job(job):
        return job, call(candidate_fn, job[0], job[1])

    with ThreadPoolExecutor(max_workers=8) as pool:
        parallel = list(pool.map(parallel_job, jobs * 4))
    for job, actual in parallel:
        assert actual == expected[f"{job[0]}/mode={job[1]}"], f"TLS contamination: {job}"

    result = {
        "status": "PASS",
        "cases": len(CASES),
        "planner_calls_compared": len(jobs),
        "parallel_calls": len(parallel),
        "parallel_workers": 8,
        "planner_workspace_bytes_per_thread": workspace_bytes,
        "all_semantic_fields_exact": True,
        "records": records,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("C23_PLANNER_EXACT_EQUIVALENCE_PASS", json.dumps({
        "cases": len(CASES), "calls": len(jobs),
        "parallel_calls": len(parallel),
        "workspace_bytes_per_thread": workspace_bytes,
    }), flush=True)

if __name__ == "__main__":
    main()
