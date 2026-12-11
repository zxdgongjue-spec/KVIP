# SPDX-License-Identifier: Apache-2.0
"""Pair LIFetchV2's fused four-AIV fetch with two device-plan CCU variants."""
import argparse
from dataclasses import fields, replace
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reporting import atomic_json, timing_summary
from workloads import BLOCK, QUERIES, ROOT, TOKEN_BYTES, TOPK, ReplayPagePlan, ReplayRound, ReplaySequence

ARMS = ("aiv", "ccu-fixed", "ccu")
CALLS = 10


def digest_arrays(arrays):
    digest = hashlib.sha256()
    for name, array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def read_input(path, group):
    """Accept the existing eight-rank case, merged manifest, or mmap donor bank."""
    path = path.resolve()
    base = path.parent if path.is_file() else path
    bank = base / "source.json"
    if bank.exists():
        index = json.loads(bank.read_text())
        if index["group"] != group or index["source_round"] != 1:
            raise ValueError("Prepared bank group or round differs from the requested donor")
        ranks = [ref["dp_rank"] for ref in index["refs"]]
        if ranks != list(range(8)):
            raise ValueError("Incomplete prepared donor bank")
        values = dict(index["attributes"])
        values["identities"] = tuple(map(tuple, values["identities"]))
        values["page_keys"] = tuple(tuple(None if k is None else tuple(k) for k in row)
                                    for row in values["page_keys"])
        values["source_paths"] = tuple(values["source_paths"])
        for name in index["arrays"]:
            if name not in ReplayRound.__dataclass_fields__:
                raise ValueError(f"Unexpected donor array {name}")
            values[name] = np.load(base / (name + ".npy"), allow_pickle=False, mmap_mode="r")
        source = ReplayRound(**values)
    elif (base / "manifest.json").exists():
        from b16_merged_capture import merged_refs, merged_round
        manifest = base / "manifest.json"
        source = merged_round(merged_refs(manifest, json.loads(manifest.read_text()), group))
    else:
        sequence = ReplaySequence(base, group, (1, 1))
        if [ref.dp_rank for ref in sequence.rounds[0]] != list(range(8)):
            raise ValueError("Expected eight captured DP ranks")
        source = next(iter(sequence))
    geometry = source.geometry
    if (tuple(geometry[k] for k in ("batch", "heads", "history", "resident", "token_bytes", "output_stride"))
            != (16, 32, 131328, 16384, 656, 16896) or source.query_ends.shape != (16, 4)
            or not np.all(np.diff(source.query_ends, axis=1) == 1)):
        raise ValueError(f"Expected the captured BS16 128K Q4 donor geometry, got {geometry}")
    return source


def expand_bs20(source, phase):
    if phase not in range(4):
        raise ValueError("Donor phase must be 0..3")
    donors = list(range(16)) + list(range(phase, 16, 4))
    arrays = {f.name: getattr(source, f.name)[donors] for f in fields(source)
              if isinstance(getattr(source, f.name), np.ndarray)}
    identities = tuple((i // 16, *source.identities[row]) for i, row in enumerate(donors))
    keys = tuple(tuple(None if key is None else (i // 16, *key) for key in source.page_keys[row])
                 for i, row in enumerate(donors))
    return replace(source, **arrays, geometry=dict(source.geometry, batch=len(donors)),
                   identities=identities, page_keys=keys), donors


class Probe:
    def __init__(self, arm):
        self.arm = arm
        self.uses_ccu = arm != "aiv"
        self.checks = []
        self.retained = False

    @staticmethod
    def ccu_get_resources(kvaf, kernel_path, capacity):
        # The SDK selects its CCU transport resources internally. Explicit Jetty
        # settings are accepted only for URMA AIV or AICPU Gather.
        return kvaf.ExecutionResources(request_capacity=capacity, kernel_path=str(kernel_path))

    @staticmethod
    def check_row_publication(record, counts):
        counts = np.asarray(counts, dtype=np.int64)
        expected = np.column_stack((np.cumsum(counts) - counts, counts, np.ones_like(counts)))
        if not np.array_equal(record, expected):
            raise AssertionError(f"Post descriptor prefix / count / ready differs: {record.tolist()}")

    @staticmethod
    def check_fetch_queues(before, after, expected):
        # KvafBatchGetQueueState is persistent across graph replays. SQ counts
        # WQEs, CQ counts signalled groups, and each active Jetty completes one batch.
        if len(before) != len(after) or not before:
            raise AssertionError("AIV transport queue snapshot is incomplete")
        reads = 0
        for previous, current in zip(before, after):
            magic, initialized, sq, cq, batches, error, poisoned = current
            posted = sq - previous[2]
            completed = cq - previous[3]
            if ((magic, initialized) != (0x4B564151, 1) or error or poisoned or posted < 0
                    or posted == 0 and (completed != 0 or batches != previous[4])
                    or posted > 0 and (not 0 < completed <= posted or batches != previous[4] + 1)):
                raise AssertionError(f"AIV Jetty failed to complete GETs: {previous} -> {current}")
            reads += posted
        if reads != expected:
            raise AssertionError(f"AIV transport posted {reads} WQEs for {expected} misses")

    def check_replay(self, step, picked, placed, mapping, inverse, output, counts, payload,
                     physical_slots, torch, resident):
        maps = mapping.cpu().long()
        inverse_rows = inverse.cpu().long()
        kv = output.cpu()
        for row in range(len(counts)):
            ids, slots = picked[row].reshape(-1).long(), placed[row].reshape(-1).long()
            if not bool(((slots >= 0) & (slots < resident)).all()):
                raise AssertionError(f"Invalid output slot at row {row}")
            if not torch.equal(maps[row][ids], slots) or not torch.equal(inverse_rows[row][slots], ids):
                raise AssertionError(f"Forward/inverse Index and published slots disagree at row {row}")
            if not torch.equal(kv[physical_slots(row, slots)], payload[row, ids]):
                raise AssertionError(f"Fetched KV bytes disagree with the captured page mapping at row {row}")
        signature = digest_arrays((name, tensor.numpy()) for name, tensor in (
            ("topk", picked), ("slots", placed), ("forward", maps), ("inverse", inverse_rows), ("kv", kv)))
        if step is None:
            if any(counts) or not self.checks or signature != self.checks[-1]["result_sha256"]:
                raise AssertionError("Retained graph replay changed results or issued GETs")
            self.retained = True
            return
        if step != len(self.checks) or not sum(counts):
            raise AssertionError("Measured replay is out of order or contains no GETs")
        self.checks.append(dict(counts=list(counts), result_sha256=signature))


def run_case(args):
    import acl
    import kvaf
    import torch
    import torch_npu  # Register torch.npu when backend autoloading is disabled.
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from kvip.runtime.device import query_device_resources
    from v2_bench import captured_residency, measure_v2_case

    sdk = args.kvaf_root.resolve()
    if not Path(kvaf.__file__).resolve().is_relative_to(sdk / "build-npu/python"):
        raise ValueError("Loaded KVAF module does not belong to the requested build")
    torch.npu.set_device(args.device)
    cann, headers = kvaf_build_paths(sdk / "build-npu")
    cores = query_device_resources(cann, args.device)["effective_aic"]
    if cores != 32:
        raise ValueError(f"Expected the 32-AIC B16 schedule; device reports {cores}")
    (library,) = build_libraries(cache_dir=ROOT / "build/lifetch", cann=cann, headers=headers,
                                 soc=acl.get_soc_name(), operator="lifetchv2")
    source = read_input(args.snapshot, args.group)
    replay, donors = expand_bs20(source, args.donor_phase)
    del source
    pages = ReplayPagePlan((replay,))
    operands = [(f.name, getattr(replay, f.name)) for f in fields(replay)
                if isinstance(getattr(replay, f.name), np.ndarray)]
    input_hash = digest_arrays([*operands, ("pages", pages.page_indices)])
    seeded = max(map(len, captured_residency(replay)))
    resident = (max(replay.geometry["output_stride"], seeded + QUERIES * TOPK) + BLOCK - 1) // BLOCK * BLOCK
    probe = Probe(args.arm)
    config = SimpleNamespace(device=args.device, kvaf_root=sdk, kvaf_server=args.peer, library=library,
                             batch=args.batch, history=replay.geometry["history"], resident=resident,
                             batch_per_round=4, aic_count=32, post_aiv_count=16,
                             fetch_aiv_count=0 if args.arm == "ccu" else 4, fetch_jettys_per_core=1,
                             fetch_pipeline_depth=4, fetch_submit_gap_ticks=0, fetch_inflight_total=1280,
                             iterations=CALLS, warmup=2, ccu_probe=probe)
    if probe.uses_ccu:
        expected = dict(KVAF_CCU_EXEC_MODE="loop", KVAF_CCU_RESOLVER="aiv", KVAF_CCU_AIV_CORES="2",
                        KVAF_CCU_PIPELINE="1", KVAF_CCU_WORKERS="0")
        for key, value in expected.items():
            if os.environ.setdefault(key, value) != value:
                raise ValueError(f"{key} must be {value} for this paired probe")
    timing = {}
    def publish(values, counts):
        if len(probe.checks) != CALLS or any(check["counts"] != counts for check in probe.checks):
            raise AssertionError("Incomplete replay set or nonrepeatable miss counts")
        timing.update(values)

    measure_v2_case(config, publish, replay=replay, replay_pages=pages, stateful=True)
    if not probe.retained or not timing:
        raise AssertionError("Missing retained replay or full graph timing")
    identity = dict(group=args.group, batch=args.batch, donors=donors, operands_sha256=input_hash,
                    requests=replay.identities, scheduler_round=replay.scheduler_round, peer=args.peer,
                    payload_source="deterministic 656-byte records using captured DDR page identities",
                    residency="captured hot and tail tokens compacted into seeded slots with spare capacity",
                    resident=resident, device=args.device, physical_npu=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    host=os.uname().nodename, library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    sdk_kernel_sha256=hashlib.sha256(
                        (sdk / "build-npu/bin/kvaf_execute_batch_get_kernels.o").read_bytes()).hexdigest())
    reads = sum(probe.checks[0]["counts"])
    atomic_json(args.out, dict(arm=args.arm, identity=identity, correctness="PASS", timing=timing,
                               checked=probe.checks, retained_gets=0, reads=reads, payload_bytes=reads * TOKEN_BYTES,
                               execution="one same-stream full graph per event pair"))
    print(f"RESULT arm={args.arm} reads={reads} checked={CALLS}/{CALLS} retained_reads=0 "
          f"graph_mean/P50_us={timing['mean_us']:.2f}/{timing['p50_us']:.2f} correctness=PASS", flush=True)


def compare(records):
    if tuple(r["arm"] for r in records) != ARMS:
        raise ValueError(f"Expected ordered arms {ARMS}")
    first = records[0]
    timings = {}
    for r in records:
        if (r["identity"] != first["identity"] or r["checked"] != first["checked"]
                or r["correctness"] != "PASS" or r["retained_gets"] != 0 or len(r["checked"]) != CALLS
                or r["reads"] <= 0 or r["reads"] != sum(r["checked"][0]["counts"])
                or r["payload_bytes"] != r["reads"] * TOKEN_BYTES):
            raise ValueError(f"Input, output, or correctness evidence differs for {r['arm']}")
        samples = r["timing"]["samples_us"]
        if len(samples) != CALLS:
            raise ValueError(f"Missing graph times for {r['arm']}")
        timings[r["arm"]] = timing_summary(samples)
    return dict(identity=first["identity"], reads=first["reads"], checked_per_arm=CALLS, timing=timings,
                saved_mean_us={name: timings["aiv"]["mean_us"] - timings[name]["mean_us"]
                               for name in ARMS[1:]},
                ccu_fixed_minus_ccu_us=timings["ccu-fixed"]["mean_us"] - timings["ccu"]["mean_us"],
                correctness="PASS")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=ARMS, required=True)
    run.add_argument("--snapshot", type=Path, required=True)
    run.add_argument("--group", choices=(4, 7), type=int, required=True)
    run.add_argument("--batch", choices=(20,), type=int, required=True)
    run.add_argument("--kvaf-root", type=Path, required=True)
    run.add_argument("--peer", required=True)
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--donor-phase", choices=range(4), type=int, default=2)
    run.add_argument("--out", type=Path, required=True)
    report = sub.add_parser("compare")
    report.add_argument("records", type=Path, nargs=3)
    report.add_argument("--out", type=Path)
    args = parser.parse_args()
    if args.command == "run":
        run_case(args)
        return
    result = compare([json.loads(path.read_text()) for path in args.records])
    if args.out:
        atomic_json(args.out, result)
    print(f"COMPARE reads={result['reads']} checked_per_arm={CALLS} "
          f"aiv_minus_ccu_fixed_us={result['saved_mean_us']['ccu-fixed']:.2f} "
          f"aiv_minus_ccu_us={result['saved_mean_us']['ccu']:.2f} "
          f"ccu_fixed_minus_ccu_us={result['ccu_fixed_minus_ccu_us']:.2f} correctness=PASS", flush=True)


if __name__ == "__main__":
    main()
