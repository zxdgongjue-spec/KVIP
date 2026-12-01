#!/usr/bin/env python3
"""C2.5-A Host Planner stage profiling; no CANN/NPU/H2D dependency."""
import argparse
import ctypes as ct
import json
import math
import platform
import statistics
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

U = ct.c_uint32
U64 = ct.c_uint64
B, Q = 16, 4
PACKED_BYTES = 6992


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
    h, ks, actual_q = CASES[name]
    gap = [0, 128, 129, 255] * 4 if name in (
        "smoke", "smoke_q2", "v09", "v10"
    ) else [0] * 16
    visible = [
        [k - d - n + q + 1 if q < n else 0
         for q in range(Q)]
        for k, d, n in zip(ks, gap, actual_q)
    ]
    ks_c = (U * B)(*ks)
    vis_c = (U * (B * Q))(*(x for row in visible for x in row))
    return h, ks_c, vis_c


def pct(values, p):
    xs = sorted(int(x) for x in values)
    if not xs:
        return None
    return xs[max(0, math.ceil(p * len(xs)) - 1)]


def summary(values):
    xs = [int(x) for x in values]
    return {
        "p50_ns": pct(xs, 0.50),
        "p95_ns": pct(xs, 0.95),
        "p99_ns": pct(xs, 0.99),
        "mean_ns": round(statistics.fmean(xs), 1) if xs else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--library", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    ap.add_argument("--samples", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--concurrent-loops", type=int, default=100)
    args = ap.parse_args()

    assert args.samples >= 50, args.samples
    assert args.warmup >= 1, args.warmup
    assert args.workers >= 1, args.workers
    assert args.concurrent_loops >= 1, args.concurrent_loops
    assert ct.sizeof(Packed) == PACKED_BYTES, ct.sizeof(Packed)

    lib = ct.CDLL(str(args.library.resolve()))

    normal = lib.mtp_plan
    normal.argtypes = [
        ct.POINTER(U), ct.POINTER(U), ct.c_int, ct.POINTER(Packed)
    ]
    normal.restype = ct.c_int

    profile = lib.mtp_plan_profile
    profile.argtypes = [
        ct.POINTER(U), ct.POINTER(U), ct.c_int,
        ct.POINTER(Packed), ct.POINTER(U64)
    ]
    profile.restype = ct.c_int

    ws_fn = lib.mtp_workspace_bytes
    ws_fn.argtypes, ws_fn.restype = [], U
    workspace_bytes = int(ws_fn())
    assert 60 * 1024 <= workspace_bytes <= 70 * 1024, workspace_bytes

    def call_normal(fn, ks_c, vis_c, mode):
        out = Packed()
        t0 = time.perf_counter_ns()
        rc = fn(ks_c, vis_c, mode, ct.byref(out))
        wall = time.perf_counter_ns() - t0
        assert rc == 0, ("mtp_plan", rc)
        return wall, ct.string_at(ct.byref(out), ct.sizeof(out))

    def call_profile(ks_c, vis_c, mode):
        out = Packed()
        stages = (U64 * 6)()
        t0 = time.perf_counter_ns()
        rc = profile(ks_c, vis_c, mode, ct.byref(out), stages)
        wall = time.perf_counter_ns() - t0
        assert rc == 0, ("mtp_plan_profile", rc)
        return wall, list(stages), ct.string_at(ct.byref(out), ct.sizeof(out))

    records = []
    print("WORKSPACE_BYTES_PER_THREAD =", workspace_bytes, flush=True)

    for name in CASES:
        h, ks_c, vis_c = make_fixture(name)
        for mode in (0, 1):
            # A fresh native thread measures first-use TLS construction.
            cold = {}

            def cold_worker():
                wall, stages, _ = call_profile(ks_c, vis_c, mode)
                cold.update(wall_ns=wall, stages_ns=stages)

            thread = threading.Thread(target=cold_worker)
            thread.start()
            thread.join()
            assert "stages_ns" in cold

            # Warm both paths before measuring. They own separate TLS
            # workspaces but execute the same planner algorithm.
            for _ in range(args.warmup):
                _, a = call_normal(normal, ks_c, vis_c, mode)
                _, _, b = call_profile(ks_c, vis_c, mode)
                assert a == b, f"warm-up output mismatch: {name}/mode={mode}"

            normal_wall, profile_wall = [], []
            stage_samples = [[] for _ in range(6)]
            for i in range(args.samples):
                if i & 1:
                    nw, nb = call_normal(normal, ks_c, vis_c, mode)
                    pw, stages, pb = call_profile(ks_c, vis_c, mode)
                else:
                    pw, stages, pb = call_profile(ks_c, vis_c, mode)
                    nw, nb = call_normal(normal, ks_c, vis_c, mode)
                assert nb == pb, f"normal/profile output mismatch: {name}/mode={mode}"
                normal_wall.append(nw)
                profile_wall.append(pw)
                for j, value in enumerate(stages):
                    stage_samples[j].append(value)

            stage_names = [
                "tls_init", "geometry", "select_plan", "pack_mtp",
                "post_tls_total", "full_internal_total"
            ]
            stage_stats = {
                stage_names[i]: summary(stage_samples[i])
                for i in range(6)
            }
            normal_p50 = summary(normal_wall)["p50_ns"]
            profile_p50 = summary(profile_wall)["p50_ns"]
            overhead = profile_p50 - normal_p50

            rec = {
                "case": name,
                "mode": mode,
                "h_cap": h,
                "cold_first_call": {
                    "wall_ns": cold["wall_ns"],
                    "tls_init_ns": cold["stages_ns"][0],
                    "geometry_ns": cold["stages_ns"][1],
                    "select_plan_ns": cold["stages_ns"][2],
                    "pack_mtp_ns": cold["stages_ns"][3],
                    "full_internal_ns": cold["stages_ns"][5],
                },
                "warm": {
                    "normal_mtp_plan_wall": summary(normal_wall),
                    "profile_mtp_plan_wall": summary(profile_wall),
                    "instrumentation_overhead_p50_ns": overhead,
                    "instrumentation_overhead_pct": round(
                        100.0 * overhead / normal_p50, 3
                    ) if normal_p50 else None,
                    "stages": stage_stats,
                },
            }
            records.append(rec)
            print(
                f"C25_CASE_PASS {name} mode={mode} "
                f"normal_p50_ns={normal_p50} "
                f"profile_p50_ns={profile_p50} "
                f"geometry_p50_ns={stage_stats['geometry']['p50_ns']} "
                f"select_p50_ns={stage_stats['select_plan']['p50_ns']} "
                f"pack_p50_ns={stage_stats['pack_mtp']['p50_ns']} "
                f"tls_cold_ns={cold['stages_ns'][0]}",
                flush=True,
            )

    # CDLL calls release the GIL; separate Python threads exercise separate
    # C++ thread_local PlannerWorkspace instances concurrently.
    workers = args.workers
    barrier = threading.Barrier(workers + 1)

    def concurrent_worker(worker_id):
        _, ks_c, vis_c = make_fixture("v07")
        out = Packed()
        stages = (U64 * 6)()
        barrier.wait(timeout=60)
        t0 = time.perf_counter_ns()
        rc = profile(ks_c, vis_c, 1, ct.byref(out), stages)
        cold_wall = time.perf_counter_ns() - t0
        assert rc == 0, ("parallel cold call", worker_id, rc)
        cold_tls = int(stages[0])
        warm_wall, warm_internal = [], []
        for _ in range(args.concurrent_loops):
            out = Packed()
            stages = (U64 * 6)()
            t0 = time.perf_counter_ns()
            rc = profile(ks_c, vis_c, 1, ct.byref(out), stages)
            wall = time.perf_counter_ns() - t0
            assert rc == 0, ("parallel warm call", worker_id, rc)
            warm_wall.append(wall)
            warm_internal.append(int(stages[4]))
        return {
            "worker": worker_id,
            "cold_wall_ns": cold_wall,
            "cold_tls_init_ns": cold_tls,
            "warm_wall": summary(warm_wall),
            "warm_post_tls_internal": summary(warm_internal),
        }

    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = [pool.submit(concurrent_worker, i) for i in range(workers)]
        concurrent_start = time.perf_counter_ns()
        barrier.wait(timeout=60)
        concurrent = [f.result() for f in futures]
        concurrent_wall = time.perf_counter_ns() - concurrent_start
    total_calls = workers * (args.concurrent_loops + 1)

    result = {
        "status": "PASS",
        "scope": (
            "Host-only MTP Planner profiling. Stage timers call the exact "
            "geometry/select_plan/pack_mtp functions in mtp_planner.cpp. "
            "No DevicePlan Pack, H2D, ACL, CANN, or NPU launch is included."
        ),
        "workspace_bytes_per_thread": workspace_bytes,
        "samples_per_case_mode": args.samples,
        "warmup_per_case_mode": args.warmup,
        "cases": records,
        "concurrency": {
            "workers": workers,
            "warm_loops_per_worker": args.concurrent_loops,
            "total_calls_including_cold": total_calls,
            "wall_ns": concurrent_wall,
            "calls_per_second": round(total_calls / (concurrent_wall / 1e9), 2),
            "workers_detail": concurrent,
        },
        "platform": platform.platform(),
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n")
    print("C25_CONCURRENT_PASS", json.dumps({
        "workers": workers,
        "loops": args.concurrent_loops,
        "calls_per_second": result["concurrency"]["calls_per_second"],
        "wall_ns": concurrent_wall,
    }), flush=True)
    print("C25_HOST_PLANNER_PROFILE_PASS", flush=True)


if __name__ == "__main__":
    main()
