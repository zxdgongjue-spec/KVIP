# SPDX-License-Identifier: Apache-2.0
"""Paired ten-invocation graph measurements on the five historical Q4 traces."""
import argparse
from dataclasses import fields, replace
from functools import lru_cache
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
from types import SimpleNamespace

import numpy as np

from reporting import atomic_json
from workloads import BLOCK, QUERIES, ROOT, TOPK, ReplayPagePlan, ReplaySequence, assemble_round, load_score_capture, validate_v2_geometry

MERGE = "9c08e2842feb97b0672b309b37a34521daae4cd7"
GROUPS = (10, 4, 17, 7, 2)
BATCHES = (1, 2, 4, 8, 16, 20, 24, 28, 32)
ARMS = ("serial", "fused")
METRICS = ("graph_mean_us", "LI_mean_us", "tail_mean_us")
PROTOCOL = "main-lifetchv2-vs-serial-liv2-fixed-metadata-q4-paired-ten-v1"
SERIAL_LI = "QuantLightningIndexerV2"
METADATA_POLICY = "fixed_cohort"


def cohort_count(batch):
    if batch not in BATCHES:
        raise ValueError(f"Unsupported BS {batch}")
    return max(1, 16 // batch)


def donor_rows(batch, cohort):
    count = cohort_count(batch)
    if not 0 <= cohort < count:
        raise ValueError(f"Invalid cohort {cohort} for BS{batch}")
    if batch <= 16:
        return list(range(cohort, 16, count))
    extra = batch - 16
    return list(range(16)) + [16 * i // extra for i in range(extra)]


def selected_cold_count(capture):
    arrays = capture.arrays
    resident = capture.manifest["geometry"]["resident"]
    selected = cold = 0
    for pos, layout, hot, (lo, hi) in zip(arrays["post.topk"], arrays["pre.logical_ids"],
                                            arrays["pre.hot_valid"], arrays["pre.tail_bounds"]):
        all_ids = np.unique(pos)
        hit = all_ids < resident
        hit[hit] = hot[all_ids[hit]] != 0
        selected += len(all_ids)
        logical = layout[all_ids]
        cold += int(np.count_nonzero(~(hit | ((lo <= logical) & (logical < hi)))))
    return selected, cold


def read_trace(trace, group):
    meta_path = trace / "manifest.json"
    manifest = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    if manifest.get("metadata", {}).get("merged_from"):
        from pr55_merged import merged_refs, merged_round
        result = merged_round(merged_refs(meta_path, manifest, group))
    else:
        # Reduced series always contain one round. Native series are indexed
        # by the source round, independently of the scheduler decode counter.
        series_meta = json.loads((trace / "dp0" / "series.json").read_text())
        original = 51 if group == 10 else 2
        local_round = 1 if len(series_meta["rounds"]) == 1 else original
        series = ReplaySequence(trace, group, (local_round, local_round))
        if len(series.rounds) != 1 or [ref.dp_rank for ref in series.rounds[0]] != list(range(8)):
            raise ValueError(f"Expected eight original DPs for G{group}, local round {local_round}")
        # Authenticate the actual operands with the captured TopK and cache membership.
        # Preserve the scheduler round, while matching the archived local round index.
        from pr55_merged import COUNTS
        refs = series.rounds[0]
        captures = {ref.dp_rank: load_score_capture(ref.manifest_path) for ref in refs}
        counts = tuple(sum(a) for a in zip(*(selected_cold_count(cap) for cap in captures.values())))
        if counts != COUNTS[group]:
            raise ValueError(f"G{group} chose the wrong capture: selected/cold={counts}, expected {COUNTS[group]}")
        result = replace(assemble_round(refs, captures=captures), source_round=1)
    g = result.geometry
    if (g["batch"], g["heads"], g["history"], g["resident"], g["token_bytes"], g["output_stride"]) != (
        16, 32, 131328, 16384, 656, 16896
    ) or result.query_ends.shape != (16, 4) or not np.all(np.diff(result.query_ends, axis=1) == 1):
        raise ValueError(f"Unexpected real Q4 trace geometry for G{group}: {g}")
    return result


def expand(source, donors):
    arrays = {f.name: getattr(source, f.name)[donors] for f in fields(source)
              if isinstance(getattr(source, f.name), np.ndarray)}
    # Rows added above BS16 belong to a second, independent request bank.
    # Aliases between donors in the same bank are preserved.
    identities = tuple((index // 16, *source.identities[donor]) for index, donor in enumerate(donors))
    keys = tuple(tuple(None if key is None else (index // 16, *key) for key in source.page_keys[donor])
                 for index, donor in enumerate(donors))
    return replace(source, **arrays, geometry=dict(source.geometry, batch=len(donors)),
                   identities=identities, page_keys=keys)


def fingerprint(replay, pages, donors):
    # Matches the old fixed-length matrix's input_digest, including page aliases.
    digest = hashlib.sha256(json.dumps((replay.geometry, replay.identities, replay.source_round,
                                        replay.scheduler_round, donors), sort_keys=True).encode())
    for name, array in [(f.name, getattr(replay, f.name)) for f in fields(replay)] + [
        ("page_indices", pages.page_indices)
    ]:
        if isinstance(array, np.ndarray):
            digest.update(json.dumps((name, array.shape, array.dtype.str)).encode())
            digest.update(memoryview(np.ascontiguousarray(array)).cast("B"))
    return digest.hexdigest()


def runtime_config(args):
    import acl
    import torch
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from kvip.runtime.device import query_device_resources
    torch.npu.set_device(args.device)
    cann, _ = kvaf_build_paths(args.kvaf_root / "build-npu")
    aics = query_device_resources(cann, args.device)["effective_aic"]
    if 2 * aics <= 16:
        raise ValueError(f"Not enough compute AICs for 16 Post AIVs: {aics}")
    (library,) = build_libraries(cache_dir=ROOT / "build/lifetch", cann=cann, soc=acl.get_soc_name(),
                                 operator="lifetchv2")
    return dict(device=args.device, kvaf_root=args.kvaf_root, kvaf_server=args.kvaf_server,
                aic_count=aics, library=library, batch_per_round=4, post_aiv_count=16,
                iterations=1, measured_replays=1, warmup=4, level=1, pr55_packed=True,
                pr55_serial_workers=2, pr55_calibration_cache=ROOT / "build/lifetch",
                input="real", mode="bench", miss_percent=None)


@lru_cache(maxsize=8)
def _provider_digest(path, inode, size, mtime_ns):
    # A changed installation must invalidate checkpoints even within one boot.
    from native_li_v2 import _digest
    return _digest(path)


def serial_identity(record, *, check_file=False):
    if record.get("serial_li_version") != SERIAL_LI or record.get("metadata_policy") != METADATA_POLICY:
        raise ValueError("Expected native QuantLightningIndexerV2 with fixed-cohort metadata")
    path = Path(record.get("li_v2_provider") or "")
    digest = record.get("li_v2_provider_sha256")
    if (not path.is_absolute() or not isinstance(digest, str) or len(digest) != 64
            or any(c not in "0123456789abcdef" for c in digest)):
        raise ValueError("Missing or malformed LI-v2 provider path or SHA256")
    if check_file:
        stat = path.stat()
        if digest != _provider_digest(path, stat.st_ino, stat.st_size, stat.st_mtime_ns):
            raise ValueError(f"LI-v2 provider changed since measurement: {path}")
    return str(path), digest


def check_arm(arm, record, batch, expected_key=None, *, expected_mask=3):
    if record.get("correctness") != "PASS" or record.get("graph_calls") != 10:
        raise ValueError(f"{arm} did not validate all ten independent invocation states")
    if (record.get("measured_replays") != 1 or record.get("checked_calls") != 10
            or record.get("checked_rows") != 10 * batch):
        raise ValueError(f"{arm} requires one measured graph and validation of all {10 * batch} rows")
    if arm == "serial":
        if record.get("serial_get_workers") != 2 or record.get("li_v2_launches") != 10:
            raise ValueError("Serial reference requires ten LI-v2 launches and two GET workers")
        serial_identity(record, check_file=True)
        if (record.get("li_v2_mask") != expected_mask or len(record.get("actual_key", [])) != batch
                or (expected_key is not None and record["actual_key"] != expected_key)):
            raise ValueError("Serial LI-v2 mask or visible key lengths differ from the Q4 input")
    elif arm != "fused" or record.get("phase_diagnostic_calls") != 10:
        raise ValueError("Expected ten mainline fused phase samples")
    for name in METRICS:
        value = record.get(name)
        samples = record.get(name.replace("_mean", "_samples"), [])
        expected = 1 if name == "graph_mean_us" else 10
        if (len(samples) != expected or any(not math.isfinite(x) or x < 0 for x in samples)
                or not isinstance(value, (int, float)) or not math.isclose(value, statistics.mean(samples))
                or (name == "graph_mean_us" and value <= 0)):
            raise ValueError(f"{arm}: inconsistent {name}={value!r}, {len(samples)} samples")
    events = record.get("graph_event_us", [])
    if len(events) != 1 or not math.isclose(events[0] / 10, record["graph_mean_us"]):
        raise ValueError(f"{arm}: expected a single ten-call graph event, normalized once")


def checked_block(path, identity):
    item = json.loads(path.read_text())
    order = ARMS if identity["block"] == 1 else ARMS[::-1]
    if (item.get("identity") != identity or item.get("protocol") != PROTOCOL
            or item.get("order") != list(order)):
        raise ValueError(f"Saved result belongs to a different workload: {path}")
    for arm in ARMS:
        check_arm(arm, item["arms"][arm], identity["batch"], identity["actual_key"])
    return item


def summarize(records):
    providers = {serial_identity(r["arms"]["serial"]) for r in records}
    if len(providers) != 1:
        raise ValueError("Mixed LI-v2 providers in one case")
    provider, digest = providers.pop()
    output = {arm: {} for arm in ARMS}
    for arm in ARMS:
        for key in METRICS:
            sample_key = key.replace("_mean", "_samples")
            values = [v for r in records for v in r["arms"][arm][sample_key]]
            output[arm][key] = statistics.mean(values)
            output[arm][key.replace("_mean", "_p50")] = statistics.median(values)
    saved = {name: output["serial"][name] - output["fused"][name] for name in METRICS}
    gain = 100 * saved["graph_mean_us"] / output["serial"]["graph_mean_us"]
    return dict(arms=output, saved_us=saved, graph_gain_pct=gain,
                serial_li_version=SERIAL_LI, metadata_policy=METADATA_POLICY,
                li_v2_provider=provider, li_v2_provider_sha256=digest,
                li_v2_launches=sum(r["arms"]["serial"]["li_v2_launches"] for r in records))


def run(args):
    from v2_bench import captured_residency, measure_v2_case
    from socket import gethostname

    source = read_trace(args.trace.resolve(), args.group)
    common = runtime_config(args)
    binary_sha = hashlib.sha256(common["library"].read_bytes()).hexdigest()
    case_dir = args.output / f"g{args.group}" / f"bs{args.batch}"
    case_dir.mkdir(parents=True, exist_ok=True)
    records = []
    for cohort in range(cohort_count(args.batch)):
        donors = donor_rows(args.batch, cohort)
        replay = expand(source, donors)
        pages = ReplayPagePlan((replay,))
        digest = fingerprint(replay, pages, donors)
        geometry = replay.geometry
        seeded = max(map(len, captured_residency(replay)))
        capacity = min(geometry["history"], 65536, max(geometry["output_stride"], seeded + QUERIES * TOPK))
        if capacity < seeded:
            raise ValueError("Captured hot set exceeds V2 capacity")
        resident = (capacity + BLOCK - 1) // BLOCK * BLOCK
        validate_v2_geometry((args.batch,), geometry["history"], resident, geometry["heads"])
        for block, order in enumerate((ARMS, ARMS[::-1]), 1):
            identity = dict(group=args.group, batch=args.batch, cohort=cohort, donor_rows=donors,
                            block=block, merge=MERGE, library_sha256=binary_sha,
                            actual_key=replay.query_ends[:, -1].tolist(),
                            host=gethostname(), physical_npu=args.card, boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                            sequence_sha256=digest, scheduler_round=source.scheduler_round, pages=pages.page_count,
                            resident=resident, captured_resident=geometry["resident"], row_max_seeded=seeded)
            folder = case_dir / f"cohort{cohort}" / f"block{block}"
            folder.mkdir(parents=True, exist_ok=True)
            checkpoint = folder / "pair.json"
            if checkpoint.is_file():
                records.append(checked_block(checkpoint, identity))
                print(f"REUSED G{args.group} BS{args.batch} cohort={cohort} block={block}", flush=True)
                continue
            arms = {}
            for arm in order:
                diag = folder / arm
                diag.mkdir(exist_ok=True)
                print(f"CASE_BEGIN G{args.group} BS{args.batch} cohort={cohort} block={block} arm={arm}", flush=True)
                config = SimpleNamespace(**common, batch=args.batch, history=geometry["history"], resident=resident,
                                         pr55_block=block, pr55_arm=arm)
                result = measure_v2_case(config, lambda *_: None, replay=replay, replay_pages=pages,
                                         diagnostic_folder=diag)
                check_arm(arm, result, args.batch, identity["actual_key"])
                arms[arm] = result
            record = dict(protocol=PROTOCOL, identity=identity, order=list(order), arms=arms)
            atomic_json(checkpoint, record)
            records.append(record)
    summary = dict(protocol=PROTOCOL, execution="COMPLETED", correctness="PASS", merge=MERGE, group=args.group,
                   batch=args.batch, card=args.card, host=records[0]["identity"]["host"],
                   boot_id=records[0]["identity"]["boot_id"], library_sha256=binary_sha,
                   cohorts=cohort_count(args.batch), paired_blocks=len(records),
                   measured_calls_per_arm=10 * len(records), **summarize(records))
    atomic_json(case_dir / "case.json", summary)
    for arm, timing in summary["arms"].items():
        name = "serial_LI_v2" if arm == "serial" else "mainline_fused"
        print(f"G{args.group} BS{args.batch} {name} graph/LI/tail_mean_us="
              + "/".join(f"{timing[m]:.2f}" for m in METRICS), flush=True)
    print(f"G{args.group} BS{args.batch} PASS calls_per_arm={summary['measured_calls_per_arm']} "
          f"graph_gain_pct={summary['graph_gain_pct']:+.2f} graph/LI/tail_saved_us="
          + "/".join(f"{summary['saved_us'][m]:+.2f}" for m in METRICS), flush=True)
    return summary


def report(root):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    completed = []
    keys = ("graph", "LI", "tail")
    for group in GROUPS:
        for batch in BATCHES:
            candidate = root / f"g{group}" / f"bs{batch}" / "case.json"
            prefix = f"| G{group} | {batch} |"
            if not candidate.is_file():
                rows.append(prefix + " — | — | — | — | — | — | — | — | — | — | 待完成 |")
                continue
            case = json.loads(candidate.read_text())
            if ((case["group"], case["batch"], case["merge"], case["protocol"]) != (group, batch, MERGE, PROTOCOL)
                or case["execution"] != "COMPLETED" or case["correctness"] != "PASS"
                or case.get("cohorts") != cohort_count(batch) or case.get("paired_blocks") != 2 * cohort_count(batch)
                or case.get("li_v2_launches") != 20 * cohort_count(batch)
                or case["measured_calls_per_arm"] != 20 * cohort_count(batch)):
                raise ValueError(f"Unexpected or incomplete cell: {candidate}")
            cells = []
            for stage in keys:
                for arm in ARMS:
                    timing = case["arms"][arm]
                    cells.append(f"{timing[stage+'_mean_us']:.2f} / {timing[stage+'_p50_us']:.2f}")
            rows.append(prefix + " " + " | ".join([*cells, f"{case['saved_us']['graph_mean_us']:+.2f}",
                                                     f"{case['graph_gain_pct']:+.2f}%", f"{case['saved_us']['LI_mean_us']:+.2f}",
                                                     f"{case['saved_us']['tail_mean_us']:+.2f}", "PASS"]) + " |")
            completed.append(case)
    placements = {(c["host"], c["card"], c["boot_id"], c["library_sha256"], *serial_identity(c))
                  for c in completed}
    if len(placements) > 1:
        raise ValueError("Mixed hosts, cards, boots or V2 libraries in one matrix")
    md = ["# KVIP 主线融合与 LI-v2 强串行对比", "", f"主线版本 `{MERGE}`。已通过 {len(completed)}/45 格。"]
    if placements:
        p = next(iter(placements))
        md.extend(["", f"串行 LI-v2 由 `{p[4]}` 提供，SHA256 为 `{p[5]}`。"])
        at15 = sum(c["graph_gain_pct"] >= 15 for c in completed)
        at20 = sum(c["graph_gain_pct"] >= 20 for c in completed)
        md.extend(["", f"服务器 {p[0]}，物理 NPU{p[1]}。已完成的 {len(completed)} 格中，"
                   f"有 {at15} 格整图均值比同卡强串行快至少 15%，其中 {at20} 格达到 20%。"])
    md.extend(["", "单位为 µs，表内为均值 / P50。每张正式计时图含十个独立初态调用，设备事件测得的整图时间除以十。"
               "每组请求测两轮，第二轮交换串行和融合的顺序。整图均值和 P50 按各轮单张图均摊值等权统计。"
               "节省时间等于强串行耗时减主线融合耗时，正数表示融合更快。"
               "LI 和尾部两列汇总每轮十个调用的独立诊断样本，报告这些样本的均值和 P50。TopK 允许截止分同分，整组通过还要求实际输出 KV 与 Index 校验通过。"
               "BS 小于 16 时，各组请求合计覆盖全部 16 条原始请求。",
               "", "同一组请求的长度和页表固定，串行在图外生成一次 Metadata，图内十次调用各自执行原生 QuantLightningIndexerV2、LIDU 和两核 GET。"
               "整图不含 Metadata 生成时间，此结果只适用于可以复用 Metadata 的固定输入。"
               "主线融合使用 LIFetchV2，每轮最多处理四行，16 个 AIV 用于 Post。"
               "输入沿用各 trace 的查询、K、量化系数和初始驻留集合。DDR 传输使用按真实页映射生成的可校验 KV 字节，每个 token 656 B。"
               "串行 LI 包含原生 TopK，串行尾部包含 LIDU 与 GET。融合 LI 标记从开始打分到最后一行分数就绪，尾部标记其后至提交完成的剩余时间。"
               "分段诊断单独执行，打分期间已重叠的 Post 计入 LI 的墙钟跨度。可加总的部分和整图事件边沿分别计量。",
               "", "| Trace | BS | LI-v2 强串行整图 | 主线融合整图 | 串行 LI-v2 | 融合 LI | 串行尾部 | 融合剩余尾部 | 整图省 µs | 整图收益 | LI 省 µs | 尾部省 µs | 正确性 |",
               "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|", *rows, ""])
    path = root / "summary.md"
    stage = path.with_name(f".summary.{os.getpid()}.tmp")
    stage.write_text("\n".join(md), encoding="utf-8")
    stage.replace(path)
    print(f"REPORT={path} COMPLETED={len(completed)}/45", flush=True)
    return len(completed)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    job = sub.add_parser("run")
    for name in ("trace", "output", "kvaf-root"):
        job.add_argument("--" + name, type=Path, required=True)
    job.add_argument("--group", type=int, choices=GROUPS, required=True)
    job.add_argument("--batch", type=int, choices=BATCHES, required=True)
    job.add_argument("--kvaf-server", required=True)
    job.add_argument("--device", type=int, default=0)
    job.add_argument("--card", type=int, required=True)
    summary = sub.add_parser("report")
    summary.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "run":
        args.output.mkdir(parents=True, exist_ok=True)
        with (args.output / f".g{args.group}-bs{args.batch}.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            run(args)
    report(args.output)


if __name__ == "__main__":
    main()
