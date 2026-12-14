# SPDX-License-Identifier: Apache-2.0
"""Paired fused graphs on the pinned main LIFetchV2 synthetic benchmark matrix."""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

from b16_ccu_probe import (HISTORICAL, ALL_HYBRID, PIPELINE_ORDERS, TAIL_ORDERS, Probe, check_post_headers, prepare_audit,
                           read_ccu_ready, read_graph_order, run_case)
from reporting import atomic_json, timing_summary
from workloads import QUERIES, ROOT, TOKEN_BYTES, TOPK, configuration

AIV = "historical-aiv"
CCU = "ccu-post7-fast896-c16-a15"
MAIN, MAIN_TREE = HISTORICAL["aiv"]
KVAF = "612aac3610ab2e957fa9a0b9e2fbd80edd907218"
WORKLOAD = "tests/operators/lifetch/support/workloads.py"
SETTINGS = ("input", "operator", "transport", "seed", "queries", "index_heads", "history", "resident",
            "batch_per_round", "post_aiv_count", "fetch_jettys_per_core", "fetch_pipeline_depth",
            "fetch_submit_gap_ticks", "fetch_inflight_total", "iterations", "warmup")


def defaults():
    return configuration(["bench", "--operator", "lifetchv2"])


def cases():
    cfg = defaults()
    return {f"miss{miss:g}-bs{batch}": (batch, miss) for miss in cfg.miss_percent for batch in cfg.batches}


def plan(pipeline=False):
    if pipeline:
        # Each arm occupies each position exactly once per target miss.
        arms = (AIV, *PIPELINE_ORDERS)
        return "".join(f"{case} {' '.join(arms[i % 3:] + arms[:i % 3])}\n" for i, case in enumerate(cases()))
    return "".join(f"{case} {AIV} {CCU}\n" if i % 2 == 0 else f"{case} {CCU} {AIV}\n"
                   for i, case in enumerate(cases()))


def prepare(folder, pipeline=False, *, hybrid=False, unified=False, tail=False):
    directory = folder / "operators"
    rev = prepare_audit(directory, targeted=True, fast_ccu=True)
    repo = directory / "history.git"
    original = subprocess.check_output(["git", "-C", str(repo if repo.exists() else ROOT), "show", f"{MAIN}:{WORKLOAD}"])
    # Real-capture loading differs on the development branch. The benchmark
    # parser, its defaults, validation and synthetic generators must be identical.
    prefix = b"class ReplayRound:"
    if prefix not in original or original.split(prefix)[0] != (ROOT / WORKLOAD).read_bytes().split(prefix)[0]:
        raise ValueError("Synthetic workload definitions differ from main")
    cfg = defaults()
    if (tuple(cfg.batches), tuple(cfg.miss_percent), cfg.batch_per_round, cfg.fetch_aiv_count) != (
            (16, 24, 32), (5, 10, 20), 2, 4):
        raise ValueError("Unsupported main benchmark geometry")
    if hybrid or unified or tail:
        from b16_hybrid import screen_plan
        (folder / "hybrid-ccu").write_text(screen_plan(unified, tail))
    else:
        (folder / ("pipeline-ccu" if pipeline else "official-ccu")).write_text(plan(pipeline))
    print(f"OFFICIAL main={MAIN} current={rev} cases={len(cases())} input={cfg.input} "
          f"batches={cfg.batches} miss_pct={cfg.miss_percent} warmup={cfg.warmup} samples={cfg.iterations} "
          f"rows_per_round={cfg.batch_per_round} seed={cfg.seed} history={cfg.history} resident={cfg.resident}")


def tail_policy(batch, miss):
    # Frozen before this sweep from KW9Jug screening. Compare only the
    # join topology on each shape, with identical W64 ownership.
    return 4 if miss == 5 or (miss == 20 and batch == 24) else 5


def configure(arm, batch):
    probe = Probe(arm).enable_fast_suite()
    probe.official, probe.official_batch = True, batch
    probe.seed_cpu_pull = probe.post_suite = probe.targeted = probe.persistent_suite = True
    flags = probe.microcode_flags(False, True)
    # Each worker runs in a fresh process. Do not let user settings select a
    # different chain on either side of the pair.
    for name in list(os.environ):
        if name.startswith("KVAF_CCU_POST_"):
            del os.environ[name]
    for name, value in flags.items():
        if name != "post_step":
            os.environ["KVAF_CCU_" + name.upper()] = str(int(value))
    if probe.uses_ccu:
        os.environ.update(KVAF_CCU_GRAPH_DISJOINT_WORKER_LOOKAHEAD="1", KVAF_CCU_OUTPUT_TOKEN_MODE="process",
                          KVAF_CCU_PIPELINE_PRIME_WAVES=str(probe.prime_waves), KVAF_CCU_WORKERS=str(probe.ccu_workers),
                          KVAF_CCU_WAVE_READS=str(probe.wave_reads), KVAF_CCU_SQ_WQE_BLOCKS=str(probe.sq_wqe_blocks),
                          KVAF_CCU_POST_STRIPE="1", KVAF_CCU_POST_GROUPS=str(batch // 4))
    if arm == "ccu-hybrid-fanin":
        os.environ["KVAF_CCU_POST_FANIN"] = "1"
    return probe


def read_transport(log, key, batch, card, profile=False, *, hybrid_confirm=False):
    probe = Probe("aiv" if key == AIV else key).enable_fast_suite()
    # Legacy suites replay the clean graph. Only the new hybrid confirmation
    # acquires a second, profiled chain after releasing the clean one.
    probe.official_profile = profile or (hybrid_confirm and probe.hybrid_tickets >= 4)
    probe.official, probe.official_batch = True, batch
    ready = read_ccu_ready(log, key, uses_ccu=probe.uses_ccu, physical_device=card,
                           post_groups=batch // 4 if probe.uses_ccu else None, **probe.microcode_flags(False, True))
    if ready:
        expected = dict(workers=7, mode="loop", resolver="aiv", pipeline=1, aiv_cores=2, wave_reads=64,
                        sq_wqe_blocks=512, sq_depth=128, cq_depth=256, prime_waves=8)
        if any(ready[k] != v for k, v in expected.items()):
            raise ValueError(f"{key}: unexpected transport configuration {ready}")
    transport = dict(ready=ready, graph=read_graph_order(log, key, probe))
    if key in ALL_HYBRID:
        from b16_hybrid import read_hybrid_transport
        transport["hybrid"] = read_hybrid_transport(log)
    if key in TAIL_ORDERS:
        fences = [line for line in log.read_text(errors="replace").splitlines()
                  if line.startswith("[KVAF_CCU] GRAPH_FANIN")]
        expected = (1 + int(hybrid_confirm)) if key == "ccu-hybrid-fanin" else 0
        if fences != ["[KVAF_CCU] GRAPH_FANIN workers=7 root_waits=1"] * expected:
            raise ValueError(f"{key}: unexpected graph fan-in evidence")
        transport["root_worker_waits"] = 1 if expected else 7
    return transport


def run_worker(args, library, source, harness):
    from v2_bench import measure_v2_case

    case = args.out.parent.name
    batch, miss = cases()[case]
    root = args.out.parent.parent
    pipeline = (root / "pipeline-ccu").is_file()
    hybrid = (root / "hybrid-ccu").is_file()
    key = AIV if args.historical else args.arm
    candidates = ALL_HYBRID if hybrid else PIPELINE_ORDERS if pipeline else (CCU,)
    if ((hybrid and pipeline) or key not in (AIV, *candidates)
            or args.arm != ("aiv" if key == AIV else key) or args.out.name != key + ".json"
            or os.environ["ASCEND_RT_VISIBLE_DEVICES"] != str(args.physical_device)):
        raise ValueError("Unexpected benchmark arm or physical card")
    if hybrid:
        from b16_hybrid import trial
        marker = trial(root, case, key)
    probe = configure(args.arm, batch)
    if key in TAIL_ORDERS:
        probe.hybrid_tickets = tail_policy(batch, miss)
    probe.official_profile = pipeline
    probe.hybrid_suite = hybrid
    probe.hybrid_confirm = hybrid and marker["phase"] == "confirm"
    cfg = defaults()
    cfg.batch, cfg.miss_percent = batch, miss
    cfg.device, cfg.kvaf_root, cfg.kvaf_server = args.device, args.kvaf_root.resolve(), args.peer
    cfg.library, cfg.aic_count, cfg.ccu_probe = library, 32, probe
    cfg.fetch_aiv_count = probe.fetch_aiv_count
    timing = {}

    def publish(values, counts):
        if timing or counts != probe.official_evidence["counts"]:
            raise AssertionError("Unexpected timing publication or per-row reads")
        timing.update(values)

    measure_v2_case(cfg, publish, stateful=True)
    if pipeline and len(probe.diagnostic_samples) != 3:
        raise AssertionError("Incomplete separate profiling replays")
    if probe.uses_ccu and not probe.captured_direct_join:
        raise AssertionError("Missing direct CCU join")
    sdk_kernel = cfg.kvaf_root / "build-npu/bin/kvaf_execute_batch_get_kernels.o"
    platform = dict(host=os.uname().nodename, physical_npu=args.physical_device, device=args.device, peer=args.peer,
                    harness=harness, kvaf=KVAF, sdk_kernel_sha256=hashlib.sha256(sdk_kernel.read_bytes()).hexdigest())
    operator = dict(**source, library_sha256=hashlib.sha256(library.read_bytes()).hexdigest())
    record = dict(case=case, arm=key, platform=platform, operator=operator, fetch_aivs=cfg.fetch_aiv_count,
                  settings={k: getattr(cfg, k) for k in SETTINGS}, evidence=probe.official_evidence, timing=timing,
                  transport=read_transport(args.audit_log, key, batch, args.physical_device, pipeline,
                                           hybrid_confirm=probe.hybrid_confirm))
    if hybrid:
        record["trial"] = marker
        if getattr(probe, "confirm_trace", None):
            record["confirm_trace"] = probe.confirm_trace
        if getattr(probe, "delivery_probe", None):
            record["delivery_probe"] = probe.delivery_probe
    if pipeline:
        record["diagnostic_samples"] = probe.diagnostic_samples
        if probe.uses_ccu:
            record["producer_only"] = probe.producer_only
            print(f"PRODUCER_ONLY case={case} arm={key} graph_mean_us={probe.producer_only['timing']['mean_us']:.2f} "
                  "embedded_descriptors=1 captured_gets=0")
    validate(record, case, key)
    atomic_json(args.out, record)
    print(f"OPERATOR arm={key} revision={source['revision']} tree={source['tree']} library_sha256={operator['library_sha256']}")
    print(f"RESULT case={case} arm={key} reads={sum(probe.official_evidence['counts'])} "
          f"graph_mean/P50/P99_us={timing['mean_us']:.2f}/{timing['p50_us']:.2f}/{timing['p99_us']:.2f} "
          f"samples={timing['samples']} retained_reads=0 correctness=PASS")


def validate(record, case, key):
    cfg = defaults()
    batch, _ = cases()[case]
    p, op, proof, timing = (record[k] for k in ("platform", "operator", "evidence", "timing"))
    fetch_aivs = 4 if key == AIV or key in ALL_HYBRID else 0
    if (record["case"] != case or record["arm"] != key or record["fetch_aivs"] != fetch_aivs
            or record["settings"] != {k: getattr(cfg, k) for k in SETTINGS}
            or p["physical_npu"] not in range(8) or p["device"] != 0 or p["kvaf"] != KVAF
            or not p["host"] or not p["peer"] or not re.fullmatch("[0-9a-f]{40}", p["harness"])
            or not re.fullmatch("[0-9a-f]{40}", op["tree"])
            or op["revision"] != (MAIN if key == AIV else p["harness"])
            or (key == AIV and op["tree"] != MAIN_TREE)):
        raise ValueError(f"{case}/{key}: invalid benchmark identity")
    for digest in (p["sdk_kernel_sha256"], op["library_sha256"], op["builder_sha256"], op["source_sha256"],
                   proof["input_sha256"], proof["initial_sha256"], proof["logical_sha256"]):
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError(f"{case}/{key}: missing digest")
    if timing["samples"] != cfg.iterations or timing != timing_summary(timing["samples_us"]):
        raise ValueError(f"{case}/{key}: incomplete or inconsistent timings")
    counts, cold = proof["counts"], proof["cold_per_query"]
    if (len(counts) != batch or not sum(counts) or len(cold) != batch
            or any(len(q) != QUERIES or any(type(x) is not int or not 0 <= x <= TOPK for x in q)
                   or type(n) is not int or not max(q) <= n <= sum(q) for q, n in zip(cold, counts))
            or proof["actual_miss_pct"] != sum(map(sum, cold)) * 100 / (batch * QUERIES * TOPK)
            or proof["checked_replay"] != cfg.iterations or proof["retained_gets"] != 0
            or proof["retained_unchanged"] is not True):
        raise ValueError(f"{case}/{key}: invalid cold counts or replay proof")
    ranges = [[i, i + 4] for i in range(0, batch, 4)] if key != AIV else []
    if proof["captured_launches"] != dict(mix=[[0, batch]], ccu_get=ranges):
        raise ValueError(f"{case}/{key}: unexpected graph topology")
    clean, retained = proof["post_headers"], proof["retained_headers"]
    if key == AIV:
        if clean or retained or proof["aiv_posted"] != sum(counts) * cfg.iterations:
            raise ValueError(f"{case}: invalid AIV completion count")
    elif key in ALL_HYBRID:
        from b16_hybrid import check_split
        check_split(proof, key, cfg.iterations, case=case)
    else:
        if proof["aiv_posted"] != 0:
            raise ValueError(f"{case}: unexpected AIV fetch")
        order = PIPELINE_ORDERS.get(key, 0x3B1)
        check_post_headers(clean, None, counts, order != 0x731, 7, order)
        check_post_headers(retained, clean, [0] * batch, order != 0x731, 7, order)


def load_case(folder, pipeline=False, *, hybrid_keys=None):
    name = folder.name
    batch, _ = cases()[name]
    records = {}
    for key in (hybrid_keys or ((AIV, *PIPELINE_ORDERS) if pipeline else (AIV, CCU))):
        record = json.loads((folder / f"{key}.json").read_text())
        validate(record, name, key)
        observed = read_transport(folder / f"{key}.log", key, batch, record["platform"]["physical_npu"], pipeline,
                                  hybrid_confirm=bool(hybrid_keys) and folder.parent.name == "confirm")
        if observed != record["transport"]:
            raise ValueError(f"{name}/{key}: transport evidence differs from the worker log")
        records[key] = record
    if pipeline:
        local, aligned = PIPELINE_ORDERS
        if records[local]["operator"] != records[aligned]["operator"]:
            raise ValueError(f"{name}: CCU library changed between layouts")
        for key, order in PIPELINE_ORDERS.items():
            producer = records[key]["producer_only"]
            timing = producer["timing"]
            if (producer["captured_gets"] != 0 or producer["embedded_descriptors"] is not True
                    or timing["samples"] != records[key]["timing"]["samples"]
                    or timing != timing_summary(timing["samples_us"])):
                raise ValueError(f"{name}/{key}: unexpected isolated producer graph")
            check_post_headers(producer["post_headers"], None, records[key]["evidence"]["counts"],
                               order != 0x731, 7, order)
    return records


def pair(folder, candidate=CCU, records=None):
    name = folder.name
    batch, miss = cases()[name]
    if records is None:
        records = load_case(folder)
    a, c = records[AIV], records[candidate]
    if a["platform"] != c["platform"] or a["operator"]["builder_sha256"] != c["operator"]["builder_sha256"]:
        raise ValueError(f"{name}: host, device, service, SDK or build mismatch")
    data = a["evidence"]
    for field in ("input_sha256", "initial_sha256", "logical_sha256", "cold_per_query", "counts"):
        if data[field] != c["evidence"][field]:
            raise ValueError(f"{name}: AIV and CCU disagree on {field}")
    reads = sum(data["counts"])
    row = dict(case=name, batch=batch, target_miss_pct=miss, actual_miss_pct=data["actual_miss_pct"],
               reads=reads, payload_bytes=reads * TOKEN_BYTES)
    for metric in ("mean_us", "p50_us", "p90_us", "p99_us"):
        left, right = a["timing"][metric], c["timing"][metric]
        row["aiv_" + metric], row["ccu_" + metric] = left, right
        row["ccu_minus_aiv_" + metric] = right - left
    row.update(speedup=row["aiv_mean_us"] / row["ccu_mean_us"],
               ccu_latency_change_pct=100 * row["ccu_minus_aiv_mean_us"] / row["aiv_mean_us"],
               aiv_graph_GBps=row["payload_bytes"] / row["aiv_mean_us"] / 1000,
               ccu_graph_GBps=row["payload_bytes"] / row["ccu_mean_us"] / 1000,
               mean_and_p50_win=row["ccu_minus_aiv_mean_us"] < 0 and row["ccu_minus_aiv_p50_us"] < 0)
    if candidate in PIPELINE_ORDERS:
        producer = c["producer_only"]["timing"]
        row.update(producer_mean_us=producer["mean_us"], producer_p50_us=producer["p50_us"],
                   producer_minus_aiv_mean_us=producer["mean_us"] - row["aiv_mean_us"],
                   ccu_minus_producer_mean_us=row["ccu_mean_us"] - producer["mean_us"])
    return row, dict(platform=a["platform"], settings=a["settings"],
                     operators={key: record["operator"] for key, record in records.items()})


def compare(folder):
    if (folder / "hybrid-ccu").exists():
        from b16_hybrid import compare_hybrid
        return compare_hybrid(folder)
    if (folder / "pipeline-ccu").exists():
        from b16_pipeline import compare_pipeline
        return compare_pipeline(folder, cases(), plan(True), load_case, pair)
    if (folder / "official-ccu").read_text() != plan():
        raise ValueError("Unexpected case list or benchmark order")
    rows, identity = [], None
    for name in cases():
        row, common = pair(folder / name)
        if identity is not None and common != identity:
            raise ValueError(f"{name}: device, run, settings or operator changed between cases")
        identity = common
        rows.append(row)
    wins = sum(r["mean_and_p50_win"] for r in rows)
    mean_wins = sum(r["ccu_minus_aiv_mean_us"] < 0 for r in rows)
    p50_wins = sum(r["ccu_minus_aiv_p50_us"] < 0 for r in rows)
    summary = dict(cases=len(rows), mean_wins=mean_wins, p50_wins=p50_wins, mean_and_p50_wins=wins,
                   correctness="PASS")
    csv_path = folder / "results.csv"
    temporary = folder / "results.csv.tmp"
    with temporary.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    temporary.replace(csv_path)
    atomic_json(folder / "compare.json", dict(**identity, summary=summary, cases=rows))
    print("  BS target actual   GETs    AIV mean/P50/P99 (us)     CCU mean/P50/P99 (us)   CCU-AIV us  AIV/CCU")
    for r in rows:
        print(f"{r['batch']:4} {r['target_miss_pct']:5g}% {r['actual_miss_pct']:5.2f}% {r['reads']:6}  "
              f"{r['aiv_mean_us']:8.2f}/{r['aiv_p50_us']:7.2f}/{r['aiv_p99_us']:7.2f}   "
              f"{r['ccu_mean_us']:8.2f}/{r['ccu_p50_us']:7.2f}/{r['ccu_p99_us']:7.2f}   "
              f"{r['ccu_minus_aiv_mean_us']:+10.2f}  {r['speedup']:7.3f}x")
    print(f"OFFICIAL_COMPARE cases={len(rows)} ccu_mean_wins={mean_wins} ccu_p50_wins={p50_wins} "
          f"ccu_both_wins={wins} correctness=PASS CSV={csv_path}")
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    for action in ("prepare", "pair", "compare", "select"):
        sub = commands.add_parser(action)
        sub.add_argument("folder", type=Path)
        if action == "prepare":
            modes = sub.add_mutually_exclusive_group()
            modes.add_argument("--pipeline", action="store_true")
            modes.add_argument("--hybrid", action="store_true")
            modes.add_argument("--unified", action="store_true")
            modes.add_argument("--tail", action="store_true")
    worker = commands.add_parser("run")
    worker.add_argument("--arm", required=True, choices=("aiv", CCU, *PIPELINE_ORDERS, *ALL_HYBRID))
    worker.add_argument("--historical", action="store_true")
    worker.add_argument("--peer", required=True)
    worker.add_argument("--physical-device", type=int, required=True, choices=range(8))
    for arg in ("kvaf-root", "audit-root", "out", "audit-log"):
        worker.add_argument("--" + arg, type=Path, required=True)
    worker.set_defaults(post_ccu=True, cpu_pull_seed=True, device=0)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.folder, args.pipeline, hybrid=args.hybrid, unified=args.unified, tail=args.tail)
    elif args.action == "select":
        from b16_hybrid import select
        select(args.folder)
    elif args.action == "run":
        run_case(args, official_worker=run_worker)
    elif args.action == "pair":
        pipeline = (args.folder.parent / "pipeline-ccu").is_file()
        records = load_case(args.folder, pipeline)
        for key in (PIPELINE_ORDERS if pipeline else (CCU,)):
            row, _ = pair(args.folder, key, records)
            print(f"PAIR case={row['case']} arm={key} reads={row['reads']} "
                  f"ccu_minus_aiv_us={row['ccu_minus_aiv_mean_us']:+.2f} speedup={row['speedup']:.3f}x "
                  f"aiv/ccu_graph_GBps={row['aiv_graph_GBps']:.2f}/{row['ccu_graph_GBps']:.2f} correctness=PASS")
    else:
        compare(args.folder)


if __name__ == "__main__":
    main()
