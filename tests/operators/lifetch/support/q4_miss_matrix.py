# SPDX-License-Identifier: Apache-2.0
"""PR55 synthetic Q4 inputs, comparing mainline LIFetchV2 to native LI-v2 + LIDU + two GET workers."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from socket import gethostname
from types import SimpleNamespace

import numpy as np

from pr55_matrix import ARMS, BATCHES, MERGE, METRICS, check_arm, runtime_config, summarize
from reporting import atomic_json
from workloads import TOPK, validate_v2_geometry

HISTORY, RESIDENT, SEED = 131072, 16384, 43
EXTRA_LENGTHS = (65536, 262144)
RATES = (5, 10, 15, 20)
PROTOCOL = "pr55-synthetic-shared-k-li-v2-m0-ab-ba-ten-v1"


def _digest(*arrays):
    h = hashlib.sha256()
    for a in arrays:
        h.update(str((a.shape, a.dtype.str)).encode())
        h.update(memoryview(np.ascontiguousarray(a)).cast("B"))
    return h.hexdigest()


class PairOracle:
    """Check both arms against all sortable score keys, even for serial-first order."""

    def __init__(self, batch, miss, seed=None, *, history=HISTORY):
        self.history = history
        self.batch, self.miss = batch, miss
        self.query_ends = np.full((batch, 4), history, dtype=np.int32)
        self.seed = seed
        self.input_hash = self.arm = self.scores = None
        self.denominators = {}
        self.selections = {}
        self.pending = []

    def _check_ids(self, ids):
        if (ids.shape != (self.batch, 4, TOPK) or ids.dtype.kind not in "iu"
                or ids.min() < 0 or ids.max() >= self.history
                or np.any(np.diff(np.sort(ids, axis=-1), axis=-1) == 0)):
            raise ValueError("Invalid, duplicate or out-of-range synthetic TopK")

    def seed_selection(self, ids):
        # LI-v1 is the official fixture generator only. Never use its output as
        # a measured serial result, or construct different hot sets for the arms.
        if self.seed is None:
            self.seed = ids.copy()
        self._check_ids(self.seed)
        return self.seed

    def bind(self, arm, payload, query, key, inverse):
        if arm not in ARMS or arm in self.denominators:
            raise ValueError("Missing or duplicate synthetic arm")
        for row, ids in enumerate(self.seed):
            union = np.unique(ids)
            n = min(RESIDENT, round(len(union) * (1 - self.miss / 100)))
            if not np.array_equal(inverse[row, :n], union[:n]) or np.any(inverse[row, n:] != -1):
                raise ValueError("Initial residency differs from the PR55 prefix")
        digest = _digest(payload, query, key, inverse)
        if self.input_hash is not None and self.input_hash != digest:
            raise ValueError("Paired Q/K, KV or initial residency differs")
        self.input_hash, self.arm = digest, arm
        self.denominators[arm] = []

    def set_scores(self, scores):
        if (self.arm != "fused" or scores.shape != (self.batch, 4, self.history)
                or scores.dtype != np.uint16 or self.scores is not None):
            raise ValueError("Expected one complete synthetic LI score table")
        self.scores = scores
        self.cut = np.partition(scores, self.history - TOPK, axis=-1)[:, :, -TOPK:].copy()
        self.cut.sort(axis=-1)
        for ids in self.pending:
            self._rank(ids)
        self.pending.clear()

    def _rank(self, ids):
        selected = np.take_along_axis(self.scores, ids, axis=-1)
        if not np.array_equal(np.sort(selected, axis=-1), self.cut):
            raise AssertionError("LI-v2 / fusion selected below-cutoff scores or omitted strict winners")

    def validate_topk(self, ids):
        key = _digest(ids)
        if key in self.selections:
            return
        self._check_ids(ids)
        if self.scores is None:
            self.pending.append(ids.copy())
        else:
            self._rank(ids)
        self.selections[key] = [int(np.unique(row).size) for row in ids]

    def record_call(self, ids):
        self.denominators[self.arm].append(self.selections[_digest(ids)])

    def seal(self, arms):
        if self.scores is None or self.pending or set(self.denominators) != set(ARMS):
            raise ValueError("Both arms must finish full-score validation")
        for arm in ARMS:
            arms[arm]["union_per_call"] = self.denominators[arm]
            validate_counts(arms[arm], self.batch)
        return dict(input_sha256=self.input_hash, initial_selection_sha256=_digest(self.seed),
                    score_sha256=_digest(self.scores), score_check="PASS")


def validate_counts(record, batch):
    misses, union = (np.asarray(record[key]) for key in ("misses_per_call", "union_per_call"))
    if (misses.shape != (10, batch) or union.shape != misses.shape
            or misses.dtype.kind not in "iu" or union.dtype.kind not in "iu"
            or np.any(union < TOPK) or np.any(union > 4 * TOPK)
            or np.any(misses < 0) or np.any(misses > union)):
        raise ValueError("Invalid per-row Q4 miss/union counts")


def checked_pair(item, identity):
    order = ARMS if identity["block"] == 1 else ARMS[::-1]
    if (item.get("protocol") != PROTOCOL or item.get("identity") != identity
            or item.get("order") != list(order) or item.get("score_check") != "PASS"
            or any(len(item.get(k, "")) != 64 for k in ("input_sha256", "initial_selection_sha256", "score_sha256"))):
        raise ValueError("Wrong synthetic input, measurement order or incomplete checkpoint")
    for arm in ARMS:
        result = item["arms"][arm]
        check_arm(arm, result, identity["batch"], [identity["history"]] * identity["batch"], expected_mask=0)
        validate_counts(result, identity["batch"])
    return item


def aggregate(records):
    if len(records) != 2 or [r["identity"]["block"] for r in records] != [1, 2]:
        raise ValueError("Expected a forward and a reverse block")
    for key in ("input_sha256", "initial_selection_sha256", "score_sha256"):
        if records[0][key] != records[1][key]:
            raise ValueError(f"Input or score drift between blocks: {key}")
    summary = summarize(records)
    for arm in ARMS:
        misses, union = (sum(int(np.sum(r["arms"][arm][k])) for r in records)
                         for k in ("misses_per_call", "union_per_call"))
        summary["arms"][arm].update(actual_miss_pct=100 * misses / union,
                                   miss_tokens_per_call=misses / 20, union_per_call=union / 20)
    return summary


def synthetic_config(args):
    batch, history = args.batch, args.history
    validate_v2_geometry((batch,), history, RESIDENT, 32)
    common = runtime_config(args)
    common.pop("miss_percent")
    common.update(input="synthetic", seed=SEED, batch=batch, history=history, resident=RESIDENT)
    base = dict(batch=batch, merge=MERGE, host=gethostname(), physical_npu=args.card,
                boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
                history=history, resident=RESIDENT, seed=SEED, batch_per_round=4, post_aiv_count=16,
                library_sha256=hashlib.sha256(common["library"].read_bytes()).hexdigest())
    return common, base


def run(args, *, rates=RATES):
    from v2_bench import measure_v2_case
    batch, out, history = args.batch, args.output, args.history
    common, base = synthetic_config(args)
    seed_path = out / f"bs{batch}" / "official_seed.npy"
    seed = np.load(seed_path, allow_pickle=False) if seed_path.is_file() else None
    for rate in rates:
        records = []
        case = out / f"bs{batch}" / f"miss{rate}"
        for block, order in enumerate((ARMS, ARMS[::-1]), 1):
            identity = dict(base, block=block, target_miss_pct=rate)
            folder = case / f"block{block}"
            folder.mkdir(parents=True, exist_ok=True)
            path = folder / "pair.json"
            label = f"{history // 1024}K BS{batch} miss={rate}% block={block}"
            if path.is_file():
                saved = checked_pair(json.loads(path.read_text()), identity)
                if seed is None or _digest(seed) != saved["initial_selection_sha256"]:
                    raise ValueError("Missing or foreign hot-cache seed at resume")
                records.append(saved)
                print(f"REUSED {label}", flush=True)
                continue
            oracle = PairOracle(batch, rate, seed, history=history)
            arms = {}
            for arm in order:
                print(f"CASE_BEGIN {label} arm={arm}", flush=True)
                diag = folder / arm
                diag.mkdir(exist_ok=True)
                config = SimpleNamespace(**common, miss_percent=rate, miss_oracle=oracle,
                                         pr55_block=block, pr55_arm=arm)
                arms[arm] = measure_v2_case(config, lambda *_: None, diagnostic_folder=diag)
            evidence = oracle.seal(arms)
            if seed is None:
                seed = oracle.seed
                tmp = seed_path.with_suffix(".tmp")
                with tmp.open("wb") as f:
                    np.save(f, seed, allow_pickle=False)
                tmp.replace(seed_path)
            record = checked_pair(dict(protocol=PROTOCOL, identity=identity, order=list(order),
                                       arms=arms, **evidence), identity)
            if records:
                aggregate([records[0], record])
            atomic_json(path, record)
            records.append(record)
            del oracle, config
        result = dict(protocol=PROTOCOL, **base, target_miss_pct=rate, correctness="PASS",
                      input_sha256=records[0]["input_sha256"], **aggregate(records))
        atomic_json(case / "summary.json", result)
        print(f"CHECK {history // 1024}K BS{batch} miss={rate}% TopK_score/KV/Index=PASS calls=20/20 per_arm", flush=True)
        for arm, values in result["arms"].items():
            print(f"TIMING {history // 1024}K BS{batch} miss={rate}% {arm} actual_miss={values['actual_miss_pct']:.3f}% "
                  f"graph/LI/tail_mean_us=" + "/".join(f"{values[k]:.2f}" for k in METRICS), flush=True)
        print(f"RESULT {history // 1024}K BS{batch} miss={rate}% graph_saved_us={result['saved_us']['graph_mean_us']:+.2f} "
              f"gain={result['graph_gain_pct']:+.2f}%", flush=True)
        if rates == RATES:
            report(out, history, final=False)


def _load_cases(folder, history, final):
    cases = []
    for batch in BATCHES:
        for rate in RATES:
            path = folder / f"bs{batch}" / f"miss{rate}" / "summary.json"
            if not path.exists() and not final:
                continue
            if not path.is_file():
                raise ValueError(f"Incomplete synthetic matrix: {path}")
            v = json.loads(path.read_text())
            expected = dict(protocol=PROTOCOL, merge=MERGE, batch=batch, target_miss_pct=rate,
                            history=history, resident=RESIDENT, seed=SEED, batch_per_round=4,
                            post_aiv_count=16, correctness="PASS", li_v2_launches=20)
            if any(v.get(k) != value for k, value in expected.items()):
                raise ValueError(f"Foreign summary: {path}")
            cases.append(v)
    return cases


def _write_report(out, cases, expected, final):
    sources = {(v["host"], v["physical_npu"], v["boot_id"], v["library_sha256"],
                v["li_v2_provider_sha256"]) for v in cases}
    if len(sources) != 1 or (final and len(cases) != expected):
        raise ValueError(f"Mixed binaries/devices or incomplete synthetic matrix ({len(cases)}/{expected})")
    host, card, boot, binary, provider = sources.pop()
    rows = []
    for v in cases:
        s, f = (v["arms"][a] for a in ARMS)
        cells = [f"{v['history'] // 1024}K", str(v["batch"]), f"{v['target_miss_pct']}%",
                 f"{s['actual_miss_pct']:.3f}% / {f['actual_miss_pct']:.3f}%"]
        for k in METRICS:
            for arm in (s, f):
                cells.append(f"{arm[k]:.2f} / {arm[k.replace('_mean', '_p50')]:.2f}")
        cells += [f"{v['saved_us'][k]:+.2f}" for k in METRICS]
        cells.append(f"{v['graph_gain_pct']:+.2f}%")
        rows.append("| " + " | ".join(cells) + " |")
    lines = ["# 主线融合与原生 LI-v2 强串行 · Q4 合成输入", "",
             f"{host} 物理 NPU{card}，通过 {len(rows)}/{expected} 组。主线 `{MERGE}`。", "",
             "按 PR55 生成共享 K 页和 KV。1K 为 1024 个 token，热槽 16384，seed 43，每轮 4 行，16 个 Post AIV。",
             "仅在计时外用原生 LI-v1 生成共同初态。实测 miss 按每行四个 Q 去重后的缺失数与总数汇总计算。",
             "串行图使用原生 LI-v2、LIDU 和两个 GET 核。每版正反序各测一张十调用图。每张图预热 4 次。",
             "单位 µs，均值 / P50。整图每次事件除以 10 后共两个样本，P50 等于均值。分段来自独立诊断的 20 次调用。",
             "串行 LI 含 TopK，融合 LI 截至全批打分完成，融合尾部只统计此后到最后提交的时间。节省量为串行均值减融合均值，正数表示融合更快。", ""]
    if final:
        lines += ["## 各长度整图对比", "", "每组权重相同，整图降幅按两列均值计算。", "",
                  "| 实际长度 | 组数 | 串行均值 | 融合均值 | 整图降幅 | 融合更快 | 达到 15% | 达到 20% |",
                  "|" + "---|" * 8]
        for history in sorted({v["history"] for v in cases}):
            items = [v for v in cases if v["history"] == history]
            n = len(items)
            serial, fused = (sum(v["arms"][a]["graph_mean_us"] for v in items) / n for a in ARMS)
            gains = [v["graph_gain_pct"] for v in items]
            lines.append(f"| {history} | {n} | {serial:.2f} | {fused:.2f} | {100*(1-fused/serial):+.2f}% | "
                         f"{sum(g > 0 for g in gains)} | {sum(g >= 15 for g in gains)} | {sum(g >= 20 for g in gains)} |")
        lines += ["", "## 逐项结果", ""]
    lines += ["| 长度 | BS | 目标 miss | 实测串行 / 融合 | 串行整图 | 融合整图 | 串行 LI | 融合 LI | 串行尾部 | 融合尾部 | 整图省 | LI 省 | 尾部省 | 整图降幅 |",
              "|" + "---|" * 14, *rows, "", f"启动标识 `{boot}`，融合库 SHA256 `{binary}`，LI-v2 库 SHA256 `{provider}`。", ""]
    dest = out / "summary.md"
    tmp = dest.with_suffix(f".{os.getpid()}.tmp")
    tmp.write_text("\n".join(lines), encoding="utf-8")
    tmp.replace(dest)
    if final:
        print(f"MATRIX_COMPLETE {len(rows)}/{expected} REPORT={dest}")


def report(out, history=HISTORY, *, final=True):
    _write_report(out, _load_cases(out, history, final), len(BATCHES) * len(RATES), final)


def combine(out):
    cases = [v for h in EXTRA_LENGTHS for v in _load_cases(out / f"{h // 1024}K", h, True)]
    _write_report(out, cases, len(EXTRA_LENGTHS) * len(BATCHES) * len(RATES), True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    run_p = sub.add_parser("run")
    for name in ("output", "kvaf-root"):
        run_p.add_argument("--" + name, type=Path, required=True)
    run_p.add_argument("--batch", type=int, choices=BATCHES, required=True)
    run_p.add_argument("--kvaf-server", required=True)
    run_p.add_argument("--device", type=int, default=0)
    run_p.add_argument("--card", type=int, required=True)
    report_p = sub.add_parser("report")
    report_p.add_argument("--output", type=Path, required=True)
    for parser in (run_p, report_p):
        parser.add_argument("--history", type=int, choices=(HISTORY, *EXTRA_LENGTHS), default=HISTORY)
    sub.add_parser("combine").add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.command == "run":
        run(args)
    elif args.command == "report":
        report(args.output, args.history)
    else:
        combine(args.output)


if __name__ == "__main__":
    main()
