# SPDX-License-Identifier: Apache-2.0
"""Compare the length/BS schedule with the B16 4-row schedule at 5% synthetic miss."""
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
HASHES = ("input_sha256", "initial_selection_sha256", "score_sha256")


def schedule(history, batch):
    rows = ROWS_64K[batch] if history == 65536 else (8 if batch == 8 else 4)
    return dict(batch_per_round=rows, post_aiv_count=4 * rows)


def load_reference(folder, base):
    case = folder / f"bs{base['batch']}"
    paths = [case / "miss5" / f"block{i}" / "pair.json" for i in (1, 2)]
    seed_path = case / "official_seed.npy"
    if not seed_path.is_file() or not all(p.is_file() for p in paths):
        return None
    records = [matrix.checked_pair(json.loads(p.read_text()), dict(base, block=i, target_miss_pct=5))
               for i, p in enumerate(paths, 1)]
    seed = np.load(seed_path, allow_pickle=False)
    if matrix._digest(seed) != records[0]["initial_selection_sha256"]:
        raise ValueError("Reference seed mismatch")
    return records, seed, matrix.aggregate(records)


def reference(args, base):
    name = REF_128 if args.history == matrix.HISTORY else REF_OTHER
    archive = args.output.parent.parent / f"{name}-npu{args.card}-{base['boot_id']}"
    if args.history != matrix.HISTORY:
        archive /= args.output.name
    local = args.output / "control"
    for folder in (local, archive):
        try:
            data = load_reference(folder, base)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            if folder == local:
                raise
            print(f"CONFIG reference_rejected={folder} reason={exc}", flush=True)
            continue
        if data:
            print(f"REUSED control={folder} BS{args.batch}", flush=True)
            return folder, data
    print("CONFIG missing_matching_reference measuring_same_card_serial_and_default miss=5%", flush=True)
    control = SimpleNamespace(**vars(args))
    control.output = local
    matrix.run(control, rates=(5,))
    return local, load_reference(local, base)


def candidate_block(common, seed, control, folder, shape):
    from v2_bench import measure_v2_case
    identity = dict(control["identity"], **shape)
    path = folder / "candidate.json"
    batch = identity["batch"]
    if path.is_file():
        saved = json.loads(path.read_text())
        print(f"REUSED {path}", flush=True)
    else:
        folder.mkdir(parents=True, exist_ok=True)
        oracle = matrix.PairOracle(batch, 5, seed, history=identity["history"])
        config = SimpleNamespace(**dict(common, **shape), miss_percent=5, miss_oracle=oracle,
                                 pr55_block=identity["block"], pr55_arm="fused")
        print(f"CASE_BEGIN {identity['history']//1024}K BS{batch} block={identity['block']} "
              f"rows={config.batch_per_round} post_AIV={config.post_aiv_count}", flush=True)
        result = measure_v2_case(config, lambda *_: None, diagnostic_folder=folder)
        if oracle.scores is None or oracle.pending:
            raise ValueError("Incomplete candidate score validation")
        result["union_per_call"] = oracle.denominators["fused"]
        saved = dict(identity=identity, fused=result, input_sha256=oracle.input_hash,
                     initial_selection_sha256=matrix._digest(oracle.seed), score_sha256=matrix._digest(oracle.scores))
    if saved["identity"] != identity or any(saved[k] != control[k] for k in HASHES):
        raise ValueError(f"Schedule, device, Q/K, initial residency or full scores differ: {folder}")
    fused = saved["fused"]
    matrix.check_arm("fused", fused, batch)
    matrix.validate_counts(fused, batch)
    if not path.exists():
        atomic_json(path, saved)
    return fused


def run(args):
    common, base = matrix.synthetic_config(args)
    if common["aic_count"] != 32:
        raise ValueError(f"Schedule expects 32 AIC, found {common['aic_count']}")
    shape = schedule(args.history, args.batch)
    folder, (records, seed, original) = reference(args, base)
    case = args.output / f"bs{args.batch}"
    source = "default"
    result = original
    if shape["batch_per_round"] != 4:
        source = "candidate"
        pairs = []
        for i, record in enumerate(records, 1):
            fused = candidate_block(common, seed, record, case / f"block{i}" / "fused", shape)
            pairs.append(dict(record, arms=dict(serial=record["arms"]["serial"], fused=fused)))
        result = matrix.aggregate(pairs)
    serial, selected = (result["arms"][arm] for arm in matrix.ARMS)
    default = original["arms"]["fused"]
    label = f"{args.history//1024}K BS{args.batch}"
    saved = default["graph_mean_us"] - selected["graph_mean_us"]
    item = dict(base, **shape, source=source, reference=str(folder), serial=serial,
                default=default, selected=selected, gain=result["graph_gain_pct"], saved=saved,
                provider=result["li_v2_provider_sha256"], correctness="PASS")
    atomic_json(case / "summary.json", item)
    print(f"CHECK {label} TopK_score/KV/slot_maps=PASS calls=20/20 source={source} "
          f"rows={shape['batch_per_round']} post_AIV={shape['post_aiv_count']}", flush=True)
    for arm, values in (("serial_v2", serial), ("default", default), ("selected", selected)):
        print(f"TIMING {label} {arm} graph/LI/tail_mean_us=" +
              "/".join(f"{values[k]:.2f}" for k in matrix.METRICS), flush=True)
    print(f"RESULT {label} vs_default_saved_us={saved:+.2f} vs_serial_gain={item['gain']:+.2f}% "
          f"gap_to_15_us={selected['graph_mean_us']-.85*serial['graph_mean_us']:+.2f}", flush=True)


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
    if len(sources) != 1:
        raise ValueError("Mixed hosts, devices, boots or binaries")
    host, card, boot, binary, provider = sources.pop()
    lines.extend(["", f"{host} NPU{card}，启动标识 {boot}，融合库 {binary}，LI-v2 库 {provider}。", "",
                  "对照目录", "", *(f"- `{path}`" for path in sorted(refs)), ""])
    tmp = out / "summary.md.tmp"
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(out / "summary.md")
    print(f"MATRIX_COMPLETE cases={len(lengths)*len(ROWS_64K)} REPORT={out/'summary.md'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for command in ("run", "report", "combine"):
        p = commands.add_parser(command)
        p.add_argument("--output", type=Path, required=True)
        if command != "combine":
            p.add_argument("--history", type=int, choices=LENGTHS, required=True)
        if command == "run":
            p.add_argument("--batch", type=int, choices=ROWS_64K, required=True)
            p.add_argument("--kvaf-root", type=Path, required=True)
            p.add_argument("--kvaf-server", required=True)
            p.add_argument("--device", type=int, default=0)
            p.add_argument("--card", type=int, required=True)
    args = parser.parse_args()
    if args.command == "run":
        run(args)
    else:
        report(args.output, getattr(args, "history", None))
