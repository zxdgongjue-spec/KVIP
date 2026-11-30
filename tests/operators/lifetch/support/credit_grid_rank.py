# SPDX-License-Identifier: Apache-2.0
"""Select one rule per batch on five traces, then validate the locked rule independently."""
import json
from math import isclose, isfinite
from pathlib import Path
from statistics import mean

from cq_credit_arms import credit_arms
from large_q4_combined_report import GROUPS, portable_summary
from reporting import atomic_json


def read_cell(root, site, card, group, batch, scorer):
    path = root / f"g{group}-bs{batch}-cq-credit-flow.json"
    data = json.loads(path.read_bytes())
    if (data["site"], data["card"], data["group"], data["batch"], data["scorer"],
            data["study"], data["mode"]) != (site, card, group, batch, scorer, "cq-credit-flow", "natural"):
        raise ValueError(f"Foreign credit cell at {path}")
    arms = set(data["aggregate"])
    if not arms or len(data["blocks"]) != 2 or any(set(b["arms"]) != arms for b in data["blocks"]):
        raise ValueError(f"Incomplete reversed blocks at {path}")
    for arm in arms:
        times = [b["arms"][arm]["profiled_graph"] for b in data["blocks"]]
        if (not all(isfinite(t) and t > 0 for t in times)
                or not isclose(mean(times), data["aggregate"][arm]["profiled_graph"], rel_tol=1e-10)):
            raise ValueError(f"Inconsistent profiled timing for {arm} at {path}")
    return data


def policy(data, arm):
    row = data["aggregate"][arm]
    image = data["versions"][arm]
    return (row["prefetch_pool_tokens"], row["terminal_long_row_batches"],
            image["li_binary_sha256"], image["tail_binary_sha256"])


def archived(row):
    ref = row["same_card_archived_serial"]
    if ref is None:
        return None
    blocks = ref["blocks"]
    if set(blocks) != {"1", "2"}:
        raise ValueError("Incomplete same-card serial blocks in a checked cell")
    graph = [blocks[n]["graph"] for n in ("1", "2")]
    if (not all(isfinite(t) and t > 0 for t in graph)
            or not isclose(mean(graph), ref["mean_us"]["graph"])):
        raise ValueError("Inconsistent same-card serial timing")
    return dict(root=ref["root"], graph_us=graph)


def evaluate(cells, scorer, arm, references, same_card):
    rule = policy(cells[GROUPS[0]], arm)
    rows = []
    for g in GROUPS:
        cell = cells[g]
        if policy(cell, arm) != rule:
            raise ValueError(f"{scorer}/{arm} varies by trace at BS{cell['batch']}")
        ref = references[g]["graph_us"]
        blocks = [b["arms"][arm] for b in cell["blocks"]]
        graph = [b["profiled_graph"] for b in blocks]
        gain = [100 * (r - c) / r for c, r in zip(graph, ref)]
        rows.append(dict(group=g, batch=cell["batch"], serial=references[g],
                         graph_us=graph, LI_us=[b["LI"] for b in blocks], tail_us=[b["tail"] for b in blocks],
                         gain_pct=gain, mean_gain_pct=100*(mean(ref)-mean(graph))/mean(ref),
                         gap_to_15_us=[t-.85*r for t, r in zip(graph, ref)],
                         gap_to_20_us=[t-.80*r for t, r in zip(graph, ref)]))
    return dict(scorer=scorer, arm=arm, reference="same_card" if same_card else "historical_mean_only",
                prefetch_pool_tokens=rule[0], terminal_long_row_batches=rule[1], kernel_sha256=rule[2:],
                cells=rows, min_gain_pct=min(min(r["gain_pct"]) for r in rows),
                mean_gain_pct=mean(r["mean_gain_pct"] for r in rows),
                worst_gap_to_15_us=max(max(r["gap_to_15_us"]) for r in rows),
                worst_gap_to_20_us=max(max(r["gap_to_20_us"]) for r in rows))


def rank_grid(search_root_for_scorer, confirm_roots, historical_path, site, card, batches, output_dir, *, arms=None):
    """Return the locked search winners eligible for a same-card confirmation."""
    site = site.upper()
    search = {scorer: Path(root).resolve() for scorer, root in search_root_for_scorer.items()}
    if set(search) != {"current"}:
        raise ValueError("The flow search requires the fixed current LI scorer")
    all_rules = credit_arms(full=True)
    requested = tuple(all_rules) if arms is None else tuple(arms)
    if not requested or len(set(requested)) != len(requested) or not set(requested) <= all_rules.keys():
        raise ValueError(f"Invalid flow arms for this ranking: {requested}")
    published = portable_summary(next(iter(search.values())), Path(historical_path))
    selected, results = [], []
    for bs in batches:
        groups_by_scorer = {s: {g: read_cell(root, site, card, g, bs, s) for g in GROUPS}
                            for s, root in search.items()}
        controls = {s: {g: archived(v) for g, v in groups.items()} for s, groups in groups_by_scorer.items()}
        local = all(r is not None for c in controls.values() for r in c.values())
        if local:
            references = next(iter(controls.values()))
            if any(c != references for c in controls.values()):
                raise ValueError(f"Different archived controls between scorers at BS{bs}")
        else:
            # This published reference contains only rounded two-block means.
            references = {g: dict(root=str(historical_path), graph_us=[published[g, bs]["mean_us"]["serial"]["graph"]]*2)
                          for g in GROUPS}
        candidates = []
        for s, groups in groups_by_scorer.items():
            if any(not set(requested) <= v["aggregate"].keys() for v in groups.values()):
                raise ValueError(f"Incomplete five-trace arm matrix for {s} at BS{bs}")
            for arm in requested:
                candidate = evaluate(groups, s, arm, references, local)
                if (candidate["prefetch_pool_tokens"], candidate["terminal_long_row_batches"]) != all_rules[arm]:
                    raise ValueError(f"Wrong flow parameters for {arm} at BS{bs}")
                candidates.append(candidate)
        ranked = sorted(candidates, key=lambda x: (-x["min_gain_pct"], -x["mean_gain_pct"], x["scorer"], x["arm"]))
        winner = ranked[0]
        s, a = winner["scorer"], winner["arm"]
        choice = dict(batch=bs, scorer=s, arm=a, ranking=ranked)
        if not local:
            choice["status"] = "HISTORICAL_SCREEN_ONLY"
        elif winner["worst_gap_to_15_us"] > 0:
            choice["status"] = "BELOW_15"
        else:
            selected.append((bs, s, a))
            choice["status"] = "AWAITING_CONFIRMATION"
            confirm = confirm_roots.get((bs, s), confirm_roots.get(s))
            if confirm is not None:
                root = Path(confirm).resolve()
                if root in search.values():
                    raise ValueError("Confirmation reused a search run")
                cells = {g: read_cell(root, site, card, g, bs, s) for g in GROUPS}
                for g in GROUPS:
                    report_file = f"g{g}-bs{bs}-cq-credit-flow.json"
                    if (root/report_file).samefile(search[s]/report_file):
                        raise ValueError("Confirmation reused a search report")
                    for block in (1, 2):
                        measured = Path(a)/f"g{g}/bs{bs}/block{block}/fused/packed_result.json"
                        if (root/measured).is_file() and (root/measured).samefile(search[s]/measured):
                            raise ValueError("Confirmation reused profiled calls from search")
                if any(archived(v) != references[g] or policy(v, a) != policy(groups_by_scorer[s][g], a)
                       for g, v in cells.items()):
                    raise ValueError(f"Confirmation changed the measured rule or serial reference at BS{bs}")
                confirm_result = evaluate(cells, s, a, references, True)
                choice["confirmation"] = confirm_result
                choice["status"] = ("CONFIRMED_20" if max(winner["worst_gap_to_20_us"], confirm_result["worst_gap_to_20_us"]) <= 0
                                    else "CONFIRMED_15" if confirm_result["worst_gap_to_15_us"] <= 0
                                    else "CONFIRMATION_BELOW_15")
        results.append(choice)
        print(f"BS{bs} scorer={s} arm={a} reference={winner['reference']} min_block_gain_pct={winner['min_gain_pct']:+.2f}"
              f" worst_gap_to_15_us={winner['worst_gap_to_15_us']:+.2f} status={choice['status']}")
    target = Path(output_dir)
    atomic_json(target / "credit-grid-rank.json", dict(site=site, card=card, groups=GROUPS, arms=requested, batches=results,
                                                      search_roots={s: str(p) for s, p in search.items()}))
    write_markdown(target / "credit-grid-rank.md", site, card, results)
    return selected


def write_markdown(path, site, card, results):
    lines = [f"# {site} NPU{card} 定长 Q4 流控对照", "",
             "每轮在一张图内完成十次独立调用。整图列取带 profiler 的设备事件均值，与强串行归档口径一致。"
             "每个 BS 的五条 trace 共用一套参数，按五条 trace、两轮中最低的整图收益排序。"
             "同卡归档缺失时，历史筛选仅以 B24 NPU3 的两轮总均值作参照。各时长单位为 µs。", ""]
    def pair(values):
        return " / ".join(f"{v:.2f}" for v in values)
    for batch in results:
        lines += [f"## BS{batch['batch']} · {batch['status']}", "",
                  f"打分实现 `{batch['scorer']}`，流控方案 `{batch['arm']}`。", ""]
        entries = [("搜索", batch["ranking"][0])]
        if "confirmation" in batch:
            entries.append(("独立复验", batch["confirmation"]))
        for label, entry in entries:
            lines += [f"### {label}", "", f"参照 `{entry['reference']}`，最低收益 {entry['min_gain_pct']:+.2f}%。"
                      f"最差一轮距离 15% 和 20% 的差值分别为 {entry['worst_gap_to_15_us']:+.2f} 和 "
                      f"{entry['worst_gap_to_20_us']:+.2f} µs，正值表示还需缩短。", "",
                      "| Trace | 串行整图 | 候选整图 | LI | 尾部 | 整图收益 % |",
                      "|---|---:|---:|---:|---:|---:|"]
            for row in entry["cells"]:
                lines.append(f"| G{row['group']} | {pair(row['serial']['graph_us'])} | {pair(row['graph_us'])} | "
                             f"{pair(row['LI_us'])} | {pair(row['tail_us'])} | {pair(row['gain_pct'])} |")
            lines.append("")
    temp = path.with_suffix(".md.tmp")
    temp.write_text("\n".join(lines), encoding="utf-8")
    temp.replace(path)
