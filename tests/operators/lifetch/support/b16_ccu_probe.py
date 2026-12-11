# SPDX-License-Identifier: Apache-2.0
"""Compare embedded AIV Fetch with whole-batch and pipelined CCU graphs."""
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
# The resolver2 variant gives the two resolver AIVs room to run alongside
# the producer MIX. Other CCU variants launch the original 32 AIC / 64 AIV.
CHUNK_ROWS = {"ccu-serial4": 4, "ccu-overlap4": 4, "ccu-overlap8": 8,
              "ccu-overlap4-prime2": 4, "ccu-overlap4-resolver2": 4}
OPTIMIZE_ARMS = ("aiv", "ccu", *CHUNK_ROWS)
CALLS = 10
QUERY_DIGEST_FIELDS = ("selected_sha256", "logical_kv_sha256", "topk_order_sha256", "physical_slots_sha256")


def digest_arrays(arrays):
    digest = hashlib.sha256()
    for name, array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        if value.size:
            digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def query_output_evidence(tokens, physical_slots, actual_kv):
    """Hash per-query results read from the output HBM buffer after replay."""
    order = np.argsort(tokens)
    sorted_ids = tokens[order]
    logical = ("logical_token", sorted_ids)
    return dict(
        selected_sha256=digest_arrays([logical]),
        logical_kv_sha256=digest_arrays([logical, ("actual_kv", actual_kv[order])]),
        topk_order_sha256=digest_arrays([("logical_token", tokens)]),
        physical_slots_sha256=digest_arrays([logical, ("physical_slot", physical_slots[order])]),
    )


def cache_row_evidence(row, forward, inverse, output, physical_slots, torch):
    """Check the complete live cache and hash its readback in logical-token order."""
    if np.any(forward < -1) or np.any(forward >= len(inverse)):
        raise AssertionError(f"Invalid forward cache slot at row {row}")
    tokens = np.flatnonzero(forward >= 0)
    slots = forward[tokens]
    if (np.any(inverse < -1) or np.count_nonzero(inverse >= 0) != len(tokens)
            or not np.array_equal(inverse[slots], tokens)):
        raise AssertionError(f"Forward/inverse live cache membership disagrees at row {row}")
    physical = physical_slots(row, torch.from_numpy(slots)).numpy()
    if np.any(physical < 0) or np.any(physical >= len(output)):
        raise AssertionError(f"Live cache physical slot outside output buffer at row {row}")
    return digest_arrays([("logical_token", tokens), ("actual_kv", output[physical])])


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
        self.chunk_rows = CHUNK_ROWS.get(arm, 0)
        self.producer_aics = 31 if arm == "ccu-overlap4-resolver2" else 32
        self.serial_chunks = arm == "ccu-serial4"
        self.prime_waves = 2 if arm == "ccu-overlap4-prime2" else 8
        self.collect_diagnostics = False
        self.diagnostic = None
        self.checks = []
        self.query_evidence = []
        self.cache_evidence = []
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
        evidence = []
        cache = []
        for row in range(len(counts)):
            ids, slots = picked[row].reshape(-1).long(), placed[row].reshape(-1).long()
            if not bool(((slots >= 0) & (slots < resident)).all()):
                raise AssertionError(f"Invalid output slot at row {row}")
            if not torch.equal(maps[row][ids], slots) or not torch.equal(inverse_rows[row][slots], ids):
                raise AssertionError(f"Forward/inverse Index and published slots disagree at row {row}")
            physical = physical_slots(row, slots)
            actual_kv = kv[physical]
            if not torch.equal(actual_kv, payload[row, ids]):
                raise AssertionError(f"Fetched KV bytes disagree with the captured page mapping at row {row}")
            if step is not None:
                cache.append(cache_row_evidence(row, maps[row].numpy(), inverse_rows[row].numpy(),
                                                kv.numpy(), physical_slots, torch))
                query_tokens = picked[row].numpy()
                query_slots = physical.numpy().reshape(query_tokens.shape)
                query_kv = actual_kv.numpy().reshape(*query_tokens.shape, kv.shape[-1])
                evidence.append([query_output_evidence(ids, slots, records)
                                 for ids, slots, records in zip(query_tokens, query_slots, query_kv)])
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
        self.query_evidence.append(evidence)
        self.cache_evidence.append(cache)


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
    probe.collect_diagnostics = args.diagnostics
    config = SimpleNamespace(device=args.device, kvaf_root=sdk, kvaf_server=args.peer, library=library,
                             batch=args.batch, history=replay.geometry["history"], resident=resident,
                             batch_per_round=4, aic_count=probe.producer_aics, post_aiv_count=16,
                             fetch_aiv_count=4 if args.arm in ("aiv", "ccu-fixed") else 0, fetch_jettys_per_core=1,
                             fetch_pipeline_depth=4, fetch_submit_gap_ticks=0, fetch_inflight_total=1280,
                             iterations=CALLS, warmup=2, ccu_probe=probe)
    if probe.uses_ccu:
        expected = dict(KVAF_CCU_EXEC_MODE="loop", KVAF_CCU_RESOLVER="aiv", KVAF_CCU_AIV_CORES="2",
                        KVAF_CCU_PIPELINE="1", KVAF_CCU_WORKERS="0")
        if args.diagnostics or probe.chunk_rows:
            os.environ["KVAF_CCU_PIPELINE_PRIME_WAVES"] = str(probe.prime_waves)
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
                               checked=probe.checks, query_evidence=probe.query_evidence, cache_evidence=probe.cache_evidence,
                               retained_gets=0, reads=reads, payload_bytes=reads * TOKEN_BYTES,
                               chunk_rows=probe.chunk_rows, producer_aics=probe.producer_aics, prime_waves=probe.prime_waves if probe.uses_ccu else None,
                               diagnostic=probe.diagnostic, execution="one complete graph per event pair"))
    print(f"RESULT arm={args.arm} reads={reads} checked={CALLS}/{CALLS} retained_reads=0 "
          f"graph_mean/P50_us={timing['mean_us']:.2f}/{timing['p50_us']:.2f} correctness=PASS", flush=True)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_record(record, reference):
    arm = record["arm"]
    identity = record["identity"]
    for key in sorted(identity.keys() | reference["identity"].keys()):
        if key not in identity or key not in reference["identity"] or identity[key] != reference["identity"][key]:
            raise ValueError(f"{arm}: identity.{key} differs from aiv "
                             f"(aiv={repr(reference['identity'].get(key))[:160]}, "
                             f"{arm}={repr(identity.get(key))[:160]})")
    if record["correctness"] != "PASS" or record["retained_gets"] != 0:
        raise ValueError(f"{arm}: per-arm correctness or zero-GET retained replay failed")
    if len(record["checked"]) != CALLS:
        raise ValueError(f"{arm}: expected {CALLS} checked replays, got {len(record['checked'])}")
    reads = record["reads"]
    if type(reads) is not int or reads <= 0 or record["payload_bytes"] != reads * TOKEN_BYTES:
        raise ValueError(f"{arm}: invalid reads or payload_bytes")
    batch = identity["batch"]
    for step, check in enumerate(record["checked"]):
        counts = check["counts"]
        if (len(counts) != batch or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != reads):
            raise ValueError(f"{arm}: inconsistent per-row GET counts at replay {step + 1}")
        for row, (actual, expected) in enumerate(zip(counts, reference["checked"][0]["counts"])):
            if actual != expected:
                raise ValueError(f"{arm}: GET count differs at replay {step + 1}, row {row + 1}: "
                                 f"aiv={expected}, {arm}={actual}")
        if not is_digest(check["result_sha256"]):
            raise ValueError(f"{arm}: invalid result_sha256 at replay {step + 1}")
    # The first B16 runs saved only result_sha256 for each replay.
    if "query_evidence" in record or "cache_evidence" in record:
        queries, cache = record.get("query_evidence"), record.get("cache_evidence")
        if not isinstance(queries, list) or not isinstance(cache, list) or len(queries) != CALLS or len(cache) != CALLS:
            raise ValueError(f"{arm}: incomplete logical evidence for {CALLS} replays")
        for step, (query_rows, cache_rows) in enumerate(zip(queries, cache), 1):
            if len(query_rows) != batch or len(cache_rows) != batch:
                raise ValueError(f"{arm}: incomplete logical evidence at replay {step}")
            for row, (items, live) in enumerate(zip(query_rows, cache_rows), 1):
                if (len(items) != QUERIES or not is_digest(live)
                        or any(not isinstance(item, dict) or not all(is_digest(item.get(k)) for k in QUERY_DIGEST_FIELDS)
                               for item in items)):
                    raise ValueError(f"{arm}: invalid logical evidence at replay {step}, row {row}")
    samples = record["timing"]["samples_us"]
    if len(samples) != CALLS:
        raise ValueError(f"{arm}: expected {CALLS} graph times")
    return timing_summary(samples)


def compare_outputs(reference, record):
    arm = record["arm"]
    raw_diffs, unverified = [], []
    reordered = moved = 0
    for step, (a, other) in enumerate(zip(reference["checked"], record["checked"])):
        same_bytes = a["result_sha256"] == other["result_sha256"]
        if not same_bytes:
            raw_diffs.append(step + 1)
        if "query_evidence" not in reference or "query_evidence" not in record:
            if not same_bytes:
                unverified.append(step + 1)
            continue
        for row, (expected_queries, actual_queries) in enumerate(
                zip(reference["query_evidence"][step], record["query_evidence"][step])):
            for q, (expected, actual) in enumerate(zip(expected_queries, actual_queries), 1):
                for field in ("selected_sha256", "logical_kv_sha256"):
                    if expected[field] != actual[field]:
                        raise ValueError(f"{arm}: {field} differs from aiv at replay {step + 1}, row {row + 1}, Q{q}")
                reordered += expected["topk_order_sha256"] != actual["topk_order_sha256"]
                moved += expected["physical_slots_sha256"] != actual["physical_slots_sha256"]
            if reference["cache_evidence"][step][row] != record["cache_evidence"][step][row]:
                raise ValueError(f"{arm}: live cache token/KV digest differs from aiv at replay {step + 1}, row {row + 1}")
    has_details = "query_evidence" in reference and "query_evidence" in record
    return dict(raw_digest_diff_replays=raw_diffs, unverified_legacy_replays=unverified,
                reordered_queries=reordered if has_details else None,
                remapped_queries=moved if has_details else None)


def compare(records):
    if tuple(r["arm"] for r in records) != ARMS:
        raise ValueError(f"Expected ordered arms {ARMS}")
    first = records[0]
    timings = {r["arm"]: validate_record(r, first) for r in records}
    output_checks = {r["arm"]: compare_outputs(first, r) for r in records[1:]}
    verified = all(not evidence["unverified_legacy_replays"] for evidence in output_checks.values())
    return dict(identity=first["identity"], reads=first["reads"], checked_per_arm=CALLS, timing=timings,
                saved_mean_us={arm: timings["aiv"]["mean_us"] - timings[arm]["mean_us"] for arm in ARMS[1:]},
                ccu_fixed_minus_ccu_us=timings["ccu-fixed"]["mean_us"] - timings["ccu"]["mean_us"],
                output_checks=output_checks, per_arm_correctness="PASS",
                logical_output_match="MATCH" if verified else "UNVERIFIED_LEGACY",
                correctness="PASS" if verified else "INCONCLUSIVE")


def compare_optimization(records):
    if tuple(record["arm"] for record in records) != OPTIMIZE_ARMS:
        raise ValueError(f"Expected ordered optimization arms {OPTIMIZE_ARMS}")
    reference = records[0]
    timings = {r["arm"]: validate_record(r, reference) for r in records}
    for record in records:
        settings = Probe(record["arm"])
        expected = {"chunk_rows": settings.chunk_rows, "producer_aics": settings.producer_aics,
                    "prime_waves": settings.prime_waves if settings.uses_ccu else None}
        for key, value in expected.items():
            if key not in record or record[key] != value:
                raise ValueError(f"{settings.arm}: expected {key}={value}")
        if "query_evidence" not in record or "cache_evidence" not in record:
            raise ValueError(f"{settings.arm}: optimization requires per-query and live cache evidence")
    evidence = {r["arm"]: compare_outputs(reference, r) for r in records[1:]}
    comparisons = {}
    for arm in CHUNK_ROWS:
        item = timings[arm]
        comparisons[arm] = dict(
            versus_aiv_mean_saved_us=timings["aiv"]["mean_us"] - item["mean_us"],
            versus_aiv_p50_saved_us=timings["aiv"]["p50_us"] - item["p50_us"],
            versus_ccu_mean_saved_us=timings["ccu"]["mean_us"] - item["mean_us"],
            versus_ccu_p50_saved_us=timings["ccu"]["p50_us"] - item["p50_us"])
    return dict(identity=reference["identity"], timing=timings, reads=reference["reads"],
                output_checks=evidence, comparison=comparisons, correctness="PASS",
                # Ordered decisions for diagnosing the net cost of splitting, overlap and priming.
                split_cost_mean_us=timings["ccu-serial4"]["mean_us"] - timings["ccu"]["mean_us"],
                overlap_saved_mean_us=timings["ccu-serial4"]["mean_us"] - timings["ccu-overlap4"]["mean_us"],
                prime_saved_mean_us=timings["ccu-overlap4"]["mean_us"] - timings["ccu-overlap4-prime2"]["mean_us"],
                resolver_room_saved_mean_us=(timings["ccu-overlap4"]["mean_us"]
                                             - timings["ccu-overlap4-resolver2"]["mean_us"]),
                beat_aiv=[arm for arm, d in comparisons.items()
                          if d["versus_aiv_mean_saved_us"] > 0 and d["versus_aiv_p50_saved_us"] > 0],
                beat_original_ccu=[arm for arm, d in comparisons.items()
                                   if d["versus_ccu_mean_saved_us"] > 0 and d["versus_ccu_p50_saved_us"] > 0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=(*ARMS, *CHUNK_ROWS), required=True)
    run.add_argument("--snapshot", type=Path, required=True)
    run.add_argument("--group", choices=(4, 7), type=int, required=True)
    run.add_argument("--batch", choices=(20,), type=int, required=True)
    run.add_argument("--kvaf-root", type=Path, required=True)
    run.add_argument("--peer", required=True)
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--donor-phase", choices=range(4), type=int, default=2)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--diagnostics", action="store_true")
    report = sub.add_parser("compare")
    report.add_argument("records", type=Path, nargs=3)
    report.add_argument("--out", type=Path)
    report.add_argument("--require-logical-match", action="store_true")
    optimize = sub.add_parser("compare-optimization")
    optimize.add_argument("records", type=Path, nargs=len(OPTIMIZE_ARMS))
    optimize.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run_case(args)
        return
    try:
        records = [json.loads(path.read_text()) for path in args.records]
        if args.command == "compare-optimization":
            result = compare_optimization(records)
            atomic_json(args.out, result)
            for arm, values in result["comparison"].items():
                print(f"OPTIMIZATION arm={arm} " + " ".join(f"{k}={v:.2f}" for k, v in values.items()))
            print(f"ABLATION split_cost_mean_us={result['split_cost_mean_us']:.2f} "
                  f"overlap_saved_mean_us={result['overlap_saved_mean_us']:.2f} "
                  f"prime_saved_mean_us={result['prime_saved_mean_us']:.2f} "
                  f"resolver_room_saved_mean_us={result['resolver_room_saved_mean_us']:.2f}")
            print("TARGET metric=mean_and_p50 beat_aiv=" + (",".join(result["beat_aiv"]) or "NONE")
                  + " beat_original_ccu=" + (",".join(result["beat_original_ccu"]) or "NONE")
                  + " logical_output_match=MATCH correctness=PASS")
            return
        result = compare(records)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"COMPARE FAILED: {exc}") from exc
    if args.out:
        atomic_json(args.out, result)
    for arm, checks in result["output_checks"].items():
        if checks["raw_digest_diff_replays"]:
            print(f"OUTPUT_CHECK arm={arm} raw_digest_diff_replays={checks['raw_digest_diff_replays']} "
                  f"unverified_legacy_replays={checks['unverified_legacy_replays']} "
                  f"reordered_queries={checks['reordered_queries']} remapped_queries={checks['remapped_queries']}")
    print(f"COMPARE reads={result['reads']} checked_per_arm={CALLS} "
          f"aiv_minus_ccu_fixed_us={result['saved_mean_us']['ccu-fixed']:.2f} "
          f"aiv_minus_ccu_us={result['saved_mean_us']['ccu']:.2f} "
          f"ccu_fixed_minus_ccu_us={result['ccu_fixed_minus_ccu_us']:.2f} "
          f"per_arm_correctness=PASS logical_output_match={result['logical_output_match']} "
          f"correctness={result['correctness']}", flush=True)
    if args.require_logical_match and result["logical_output_match"] != "MATCH":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
