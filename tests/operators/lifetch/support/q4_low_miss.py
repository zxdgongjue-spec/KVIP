# SPDX-License-Identifier: Apache-2.0
"""Compare Q4 schedules with the B16 four-row synthetic reference."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

import q4_miss_matrix as matrix
from reporting import atomic_json

LENGTHS = (65536, 131072, 262144)
ROWS_64K = {8: 8, 16: 6, 20: 5, 24: 6, 28: 6, 32: 5}
REF_128 = "main-li-v2-q4-miss-9a10871f26f7eeda2705415ad738d904dde5a120"
REF_OTHER = "main-li-v2-q4-miss-lengths-f282d246e419b8579db3d976708b941961c727e1"
PREVIOUS = "main-li-v2-q4-low-miss-4edb7ceafb10daa7d99de91cbfb6cde70bec6638"
UNIFORM = dict(batch_per_round=6, post_aiv_count=24)
HASHES = ("input_sha256", "initial_selection_sha256", "score_sha256")


def schedule(history, batch):
    rows = ROWS_64K[batch] if history == 65536 else (8 if batch == 8 else 4)
    return dict(batch_per_round=rows, post_aiv_count=4 * rows)


def load_reference(folder, base, rate):
    case = folder / f"bs{base['batch']}"
    paths = [case / f"miss{rate}" / f"block{i}" / "pair.json" for i in (1, 2)]
    seed_path = case / "official_seed.npy"
    if not seed_path.is_file() or not all(p.is_file() for p in paths):
        return None
    records = [matrix.checked_pair(json.loads(p.read_text()), dict(base, block=i, target_miss_pct=rate))
               for i, p in enumerate(paths, 1)]
    seed = np.load(seed_path, allow_pickle=False)
    if matrix._digest(seed) != records[0]["initial_selection_sha256"]:
        raise ValueError("Reference seed mismatch")
    return records, seed, matrix.aggregate(records)


def reference(args, base, rate):
    name = REF_128 if args.history == matrix.HISTORY else REF_OTHER
    archive = args.output.parent.parent / f"{name}-npu{args.card}-{base['boot_id']}"
    if args.history != matrix.HISTORY:
        archive /= args.output.name
    local = args.output / "control"
    for folder in (local, archive):
        try:
            data = load_reference(folder, base, rate)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if folder == local:
                raise
            print(f"CONFIG reference_rejected={folder} reason={exc}", flush=True)
            continue
        if data:
            print(f"REUSED control={folder} BS{args.batch}", flush=True)
            return folder, data
    print(f"CONFIG missing_matching_reference measuring_same_card_serial_and_default miss={rate}%", flush=True)
    control = SimpleNamespace(**vars(args))
    control.output = local
    matrix.run(control, rates=(rate,))
    return local, load_reference(local, base, rate)


def checked_fused(saved, control, identity):
    if saved["identity"] != identity or any(saved[k] != control[k] for k in HASHES):
        raise ValueError("Schedule, device, Q/K, initial residency or full scores differ")
    fused = saved["fused"]
    matrix.check_arm("fused", fused, identity["batch"])
    matrix.validate_counts(fused, identity["batch"])
    return fused


def candidate_block(common, seed, control, folder, shape, previous=None):
    from v2_bench import measure_v2_case
    identity = dict(control["identity"], **shape)
    path = folder / "candidate.json"
    batch = identity["batch"]
    rate = identity["target_miss_pct"]
    if not path.exists() and previous is not None and previous.is_file():
        try:
            fused = checked_fused(json.loads(previous.read_text()), control, identity)
        except (KeyError, ValueError, TypeError, OSError) as exc:
            print(f"CONFIG previous_candidate_rejected={previous} reason={exc}", flush=True)
        else:
            print(f"REUSED {previous}", flush=True)
            return fused
    if path.is_file():
        saved = json.loads(path.read_text())
        print(f"REUSED {path}", flush=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        oracle = matrix.PairOracle(batch, rate, seed, history=identity["history"])
        config = SimpleNamespace(**dict(common, **shape), miss_percent=rate, miss_oracle=oracle,
                                 pr55_block=identity["block"], pr55_arm="fused")
        print(f"CASE_BEGIN {identity['history']//1024}K BS{batch} miss={rate}% block={identity['block']} "
              f"rows={config.batch_per_round} post_AIV={config.post_aiv_count}", flush=True)
        result = measure_v2_case(config, lambda *_: None, diagnostic_folder=folder)
        if oracle.scores is None or oracle.pending:
            raise ValueError("Incomplete candidate score validation")
        result["union_per_call"] = oracle.denominators["fused"]
        saved = dict(identity=identity, fused=result, input_sha256=oracle.input_hash,
                     initial_selection_sha256=matrix._digest(oracle.seed), score_sha256=matrix._digest(oracle.scores))
    fused = checked_fused(saved, control, identity)
    if not path.exists():
        atomic_json(path, saved)
    return fused


def run(args):
    common, base = matrix.synthetic_config(args)
    if common["aic_count"] != 32:
        raise ValueError(f"Schedule expects 32 AIC, found {common['aic_count']}")
    if getattr(args, "uniform_64k", False):
        for rate in matrix.RATES:
            run_case(args, common, base, rate, UNIFORM, uniform=True)
    else:
        run_case(args, common, base, 5, schedule(args.history, args.batch))


def run_case(args, common, base, rate, shape, *, uniform=False):
    folder, (records, seed, original) = reference(args, base, rate)
    case = args.output / f"bs{args.batch}"
    previous = None
    if uniform:
        case /= f"miss{rate}"
        if rate == 5 and schedule(args.history, args.batch) == shape:
            prior_root = args.output.parent.parent / f"{PREVIOUS}-npu{args.card}-{base['boot_id']}"
            previous = prior_root / "64K" / f"bs{args.batch}"
    source = "default"
    result = original
    block_savings = []
    if shape["batch_per_round"] != 4:
        source = "candidate"
        pairs = []
        for i, record in enumerate(records, 1):
            subdir = Path(f"block{i}") / "fused"
            prior = previous / subdir / "candidate.json" if previous else None
            fused = candidate_block(common, seed, record, case / subdir, shape, prior)
            block_savings.append(record["arms"]["fused"]["graph_mean_us"] - fused["graph_mean_us"])
            pairs.append(dict(record, arms=dict(serial=record["arms"]["serial"], fused=fused)))
        result = matrix.aggregate(pairs)
    serial, selected = (result["arms"][arm] for arm in matrix.ARMS)
    default = original["arms"]["fused"]
    label = f"{args.history//1024}K BS{args.batch} miss={rate}%"
    saved = default["graph_mean_us"] - selected["graph_mean_us"]
    item = dict(base, **shape, target_miss_pct=rate, block_savings=block_savings, source=source, reference=str(folder), serial=serial,
                default=default, selected=selected, gain=result["graph_gain_pct"], saved=saved,
                provider=result["li_v2_provider_sha256"], correctness="PASS")
    atomic_json(case / "summary.json", item)
    print(f"CHECK {label} TopK_score/KV/slot_maps=PASS calls=20/20 source={source} "
          f"rows={shape['batch_per_round']} post_AIV={shape['post_aiv_count']}", flush=True)
    for arm, values in (("serial_v2", serial), ("default", default), ("selected", selected)):
        print(f"TIMING {label} {arm} graph/LI/tail_mean_us=" +
              "/".join(f"{values[k]:.2f}" for k in matrix.METRICS), flush=True)
    deltas = "/".join(f"{x:+.2f}" for x in block_savings) or "same_config"
    print(f"RESULT {label} vs_default_saved_us={saved:+.2f} vs_serial_gain={item['gain']:+.2f}% "
          f"block_saved_us={deltas} gap_to_15_us={selected['graph_mean_us']-.85*serial['graph_mean_us']:+.2f}", flush=True)


def save_report(out, lines, sources, refs):
    if len(sources) != 1:
        raise ValueError("Mixed hosts, devices, boots or binaries")
    host, card, boot, binary, provider = sources.pop()
    lines.extend(["", f"{host} NPU{card}，启动标识 {boot}，融合库 {binary}，LI-v2 库 {provider}。", "",
                  "对照目录", "", *(f"- `{path}`" for path in sorted(refs)), ""])
    tmp = out / "summary.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out / "summary.md")


def report(out, history=None):
    lengths = (history,) if history else LENGTHS
    lines = ["# Q4 定长分核对照 · 5% miss", "",
             "每个配置两张十调用图，单位 µs/调用。默认每轮 4 行、16 个后处理 AIV。"
             "按同卡归档或本次补测的对照计算，正数表示节省。分段来自独立诊断。", "",
             "| 长度 | BS | 行/后处理核 | LI-v2 串行整图 | 默认融合整图 | 所选整图 | 所选打分 | 所选尾部 | 比默认省 | 比串行快 | 距15%还差 |",
             "|" + "---|" * 11]
    sources, refs = set(), set()
    for h in lengths:
        root = out if history else out / f"{h//1024}K"
        for b in ROWS_64K:
            item = json.loads((root / f"bs{b}/summary.json").read_text())
            expected = dict(history=h, batch=b, correctness="PASS", merge=matrix.MERGE, **schedule(h, b))
            if any(item[k] != v for k, v in expected.items()):
                raise ValueError(f"Wrong schedule or incomplete result for {h} BS{b}")
            sources.add(tuple(item[k] for k in ("host", "physical_npu", "boot_id", "library_sha256", "provider")))
            refs.add(item["reference"])
            s, old, f = (item[k]["graph_mean_us"] for k in ("serial", "default", "selected"))
            lines.append(f"| {h//1024}K | {b} | {item['batch_per_round']}/{item['post_aiv_count']} | "
                         f"{s:.2f} | {old:.2f} | {f:.2f} | {item['selected']['LI_mean_us']:.2f} | "
                         f"{item['selected']['tail_mean_us']:.2f} | {old-f:+.2f} | {item['gain']:+.2f}% | {f-.85*s:+.2f} |")
    save_report(out, lines, sources, refs)
    print(f"MATRIX_COMPLETE cases={len(lengths)*len(ROWS_64K)} REPORT={out/'summary.md'}")


def uniform_report(out):
    lines = ["# 64K Q4 统一分核 · 每轮 6 请求，24 个后处理 AIV", "",
             "默认融合每轮 4 请求，16 个后处理 AIV。每版两张十调用图，单位 µs/调用。"
             "整图使用事件均值，打分和尾部来自独立诊断。正数表示耗时下降。"
             "两轮差值按同卡对照的轮次编号相减，历史归档和本次测试的时间不同。", "",
             "| miss | BS | 实测 miss | LI-v2 串行 | 默认融合 | 统一融合 | 相对默认省 | 两轮各省 | 打分省 | 尾部省 | 比串行快 | 距15%还差 |",
             "|" + "---|" * 12]
    sources, refs = set(), set()
    for rate in matrix.RATES:
        faster, slower = [], []
        for batch in ROWS_64K:
            item = json.loads((out / f"bs{batch}/miss{rate}/summary.json").read_text())
            expected = dict(history=65536, batch=batch, target_miss_pct=rate, correctness="PASS",
                            merge=matrix.MERGE, **UNIFORM)
            if any(item[k] != v for k, v in expected.items()):
                raise ValueError(f"Unexpected 64K schedule or input for BS{batch}, miss={rate}%")
            sources.add(tuple(item[k] for k in ("host", "physical_npu", "boot_id", "library_sha256", "provider")))
            refs.add(item["reference"])
            old, new = item["default"], item["selected"]
            serial = item["serial"]["graph_mean_us"]
            graph = new["graph_mean_us"]
            first, second = item["block_savings"]
            if min(first, second) > 0:
                faster.append(batch)
            if max(first, second) < 0:
                slower.append(batch)
            lines.append(f"| {rate}% | {batch} | {new['actual_miss_pct']:.3f}% | {serial:.2f} | "
                         f"{old['graph_mean_us']:.2f} | {graph:.2f} | {item['saved']:+.2f} | "
                         f"{first:+.2f} / {second:+.2f} | {old['LI_mean_us']-new['LI_mean_us']:+.2f} | "
                         f"{old['tail_mean_us']-new['tail_mean_us']:+.2f} | {item['gain']:+.2f}% | "
                         f"{graph-.85*serial:+.2f} |")
        print(f"RESULT 64K miss={rate}% both_faster_BS={faster} both_slower_BS={slower} "
              f"mixed_or_tied={len(ROWS_64K)-len(faster)-len(slower)}", flush=True)
    save_report(out, lines, sources, refs)
    print(f"MATRIX_COMPLETE cases={len(matrix.RATES)*len(ROWS_64K)} REPORT={out/'summary.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "report", "combine"):
        p = commands.add_parser(command)
        p.add_argument("--output", type=Path, required=True)
        if command != "combine":
            p.add_argument("--uniform-64k", action="store_true")
            p.add_argument("--history", type=int, choices=LENGTHS, required=True)
        if command == "run":
            p.add_argument("--batch", type=int, choices=ROWS_64K, required=True)
            p.add_argument("--kvaf-root", type=Path, required=True)
            p.add_argument("--kvaf-server", required=True)
            p.add_argument("--device", type=int, default=0)
            p.add_argument("--card", type=int, required=True)
    args = parser.parse_args()
    if getattr(args, "uniform_64k", False) and args.history != 65536:
        parser.error("--uniform-64k requires --history 65536")
    if args.command == "run":
        run(args)
    elif args.command == "report" and args.uniform_64k:
        uniform_report(args.output)
    else:
        report(args.output, getattr(args, "history", None))
