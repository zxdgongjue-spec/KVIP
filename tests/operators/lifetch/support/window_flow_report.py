# SPDX-License-Identifier: Apache-2.0
"""Review the independent effects of a four-window token cap and early CQ consumption."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean
from tempfile import NamedTemporaryFile

from large_batch_placement import field, placement
from last_window_gate_report import SHA, require, valid_work
from ready_prefix_report import private_first_coverage

ORDER = ("full", "cap", "cap_cq", "cq")
CAP = {"full": 1024, "cq": 1024, "cap": 384, "cap_cq": 384}
CQ_ARM = {"cq", "cap_cq"}
PAIRS = (("cap", "full"), ("cq", "full"), ("cap_cq", "cap"), ("cap_cq", "full"))
STAGES = ("graph", "LI", "tail")
CQ_VECTORS = ("early_cqes_by_window", "early_tokens_by_window", "probes_by_window",
              "pending_tokens_before_window", "pending_tokens_after_retire_before_post")


def count(x):
    return type(x) is int and x >= 0


def vector(x):
    return isinstance(x, list) and len(x) == 4 and all(count(v) for v in x)


def same_calls(left, right):
    return sum(l == r for l, r in zip(left, right, strict=True))


def arm_summary(arm, a):
    require(a["correctness"] == "PASS" and a["rows"] == 320 and a["queries"] == 1280,
            "Missing TopK/KV/Index completion or a complete BS32, Q4 replay")
    require(a["protocol"]["calls"] == 10 and a["protocol"]["submissions"] == 1 and
            all(len(a[k]) == 10 for k in ("samples", "cq", "work", "traffic")), "Expected one ten-call graph")
    require(all(valid_work(x) for x in a["work"]), "Missing a work identity")
    event = a["graph_event_us"]
    require(math.isfinite(event) and event > 0 and math.isclose(a["graph_mean_us"], event / 10, abs_tol=.01),
            "Missing synchronized graph time")
    samples = a["samples"]
    for s in samples:
        require(all(math.isfinite(s[k]) and s[k] > 0 for k in ("LI1", "LI23", "tail"))
                and math.isclose(s["LI1"] + s["LI23"], s["LI"], abs_tol=.01), "Bad per-invocation LI/tail")
    for t, c in zip(a["traffic"], a["cq"], strict=True):
        require(vector(t["windows"]) and count(t["final"]) and count(t["peak_row"]) and t["peak_row"] <= CAP[arm]
                and count(t["saturated_rows"]) and t["saturated_rows"] <= 32, "Invalid traffic or row cap")
        require(c["enabled"] is (arm in CQ_ARM) and all(vector(c[k]) for k in CQ_VECTORS)
                and count(c["tail_cqes"]) and count(c["total_cqes"]) and c["total_cqes"] <= 128,
                "Invalid window CQ receipt")
        early = c["early_cqes_by_window"]
        tokens = c["early_tokens_by_window"]
        before, after = c["pending_tokens_before_window"], c["pending_tokens_after_retire_before_post"]
        require(early[0] == tokens[0] == before[0] == 0 and after[0] == 0
                and all(n >= r and n-r == m for n, r, m in zip(before, tokens, after, strict=True))
                and all(early[w] <= c["probes_by_window"][w] for w in range(4))
                and all(before[w] == after[w-1] + t["windows"][w-1] for w in (1, 2, 3))
                and sum(early) + c["tail_cqes"] == c["total_cqes"]
                and (arm in CQ_ARM or not any(early + tokens + c["probes_by_window"])), "Inconsistent CQ accounting")
    return dict(graph=event/10, LI=mean(s["LI"] for s in samples), tail=mean(s["tail"] for s in samples),
                windows=[mean(t["windows"][w] for t in a["traffic"]) for w in range(4)],
                final=mean(t["final"] for t in a["traffic"]), peak_row=max(t["peak_row"] for t in a["traffic"]),
                saturated_rows=mean(t["saturated_rows"] for t in a["traffic"]),
                cq={k:[mean(c[k][w] for c in a["cq"]) for w in range(4)] for k in CQ_VECTORS},
                private_first=private_first_coverage(a), tail_cqes=mean(c["tail_cqes"] for c in a["cq"]),
                total_cqes=mean(c["total_cqes"] for c in a["cq"]))


def summarize_blocks(blocks, budgets, captured=None):
    require(len(blocks) == (2 if budgets else 0), "Missing ordered or reversed blocks")
    out = []
    for block, order in zip(blocks, (ORDER, ORDER[::-1]), strict=False):
        selected = [arm for arm in order if CAP[arm] in budgets]
        require(block["order"] == selected and set(block["arms"]) == set(selected), "Incorrect paired run order")
        entries = block["arms"]
        summaries = {key:arm_summary(key, entries[key]) for key in selected}
        if captured is not None:
            for key in selected:
                require(same_calls(entries[key]["work"], captured[str(CAP[key])]) == 10,
                        f"Controlled work changed in {key}")
        matched = {}
        for on, off in (("cq","full"), ("cap_cq","cap")):
            if on in selected:
                matched[str(CAP[on])] = same_calls(entries[off]["work"], entries[on]["work"])
        deltas = {}
        for treatment, control in PAIRS:
            if treatment not in selected or control not in selected:
                continue
            new, old = summaries[treatment], summaries[control]
            deltas[f"{treatment}_vs_{control}"] = dict(
                saved_us={k:old[k]-new[k] for k in STAGES},
                fewer_prefetch=sum(old["windows"])-sum(new["windows"]), extra_final=new["final"]-old["final"],
                early_retired=sum(new["cq"]["early_cqes_by_window"]))
        out.append(dict(order=selected, arms=summaries, matched_calls=matched, differences=deltas))
    return out


def compare(data):
    require(data["format"] == "large_q4_window_flow_v1" and data["correctness"] == "PASS", "Invalid window study")
    budgets = data["guard_budgets"]
    require(isinstance(budgets, list) and all(type(v) is int for v in budgets)
            and len(set(budgets)) == len(budgets) and set(budgets) <= {1024, 384}, "Invalid guarded budgets")
    images = data["images"]
    require(set(images) == ({"natural","guarded"} if budgets else {"natural"})
            and all(isinstance(image.get(k), str) and SHA.fullmatch(image[k])
                    for image in images.values() for k in ("li", "tail")), "Missing device binary identities")
    if budgets:
        require(images["natural"]["tail"] == images["guarded"]["tail"], "Guard changed the tail binary")
    natural = summarize_blocks(data["natural_blocks"], (1024,384))
    source = data["captured_work"]
    for budget in (1024,384):
        on = "cq" if budget == 1024 else "cap_cq"
        matched = all(b["matched_calls"][str(budget)] == 10 for b in natural)
        retired = any(any(b["arms"][on]["cq"]["early_cqes_by_window"]) for b in natural)
        require(budget in budgets or matched or not retired, "Missing guarded CQ control after natural work drift")
        if budget in budgets:
            ledger = source[str(budget)]
            require(len(ledger) == 10 and all(valid_work(x) for x in ledger), "Incomplete guarded ledger")
    guarded = summarize_blocks(data["flow_blocks"], budgets, source)
    results = {}
    for candidate, control in PAIRS:
        key = f"{candidate}_vs_{control}"
        diffs = [b["differences"][key] for b in natural]
        saved = [d["saved_us"]["graph"] for d in diffs]
        reasons = []
        if CAP[candidate] != CAP[control] and any(d["fewer_prefetch"] <= 0 for d in diffs):
            reasons.append("NO_CAP_DOSE_IN_AT_LEAST_ONE_BLOCK")
        if candidate in CQ_ARM and control not in CQ_ARM and any(d["early_retired"] == 0 for d in diffs):
            reasons.append("NO_CQ_DOSE_IN_AT_LEAST_ONE_BLOCK")
        direction = "MIXED_OR_TIED"
        if all(x > 0 for x in saved): direction = "FASTER_BOTH_BLOCKS"
        if all(x < 0 for x in saved): direction = "SLOWER_BOTH_BLOCKS"
        results[key] = dict(natural_graph_saved_by_block_us=saved, natural_graph_direction=direction, dose_notes=reasons,
                            mean_saved_us={k:mean(d["saved_us"][k] for d in diffs) for k in STAGES},
                            natural_graph_gain_pct=100*mean(saved)/mean(b["arms"][control]["graph"] for b in natural),
                            same_budget_work_matched=[b["matched_calls"][str(CAP[candidate])] for b in natural]
                            if CAP[candidate] == CAP[control] else None)
    return dict(natural_blocks=natural, controlled_blocks=guarded, natural_comparisons=results)


def vector_text(v):
    return "/".join(f"{x:.1f}" for x in v)


def report(out):
    cell = out / "g7/bs32/block1/fused"
    require((cell / "placement_verified").is_file(), f"Missing measured placement: {cell}")
    data = json.loads((cell / "window_flow.json").read_bytes())
    origin = data["identity"]
    site, card = field(out,"site"), int(field(out,"physical_npu"))
    require(site in ("B16","B20","B24") and 0 <= card <= 7 and (origin["group"], origin["batch"], origin["physical_npu"],
            origin["host"],origin["native"]) == (7,32,card,field(out,"host"),field(out,"native")), "Foreign run")
    result = compare(data)
    for label, blocks in (("natural",result["natural_blocks"]),("controlled",result["controlled_blocks"])):
        for n, block in enumerate(blocks, 1):
            for arm in block["order"]:
                a = block["arms"][arm]
                print(f"G7 BS32 {label} block={n} {arm} graph/LI/tail_mean_us={a['graph']:.2f}/{a['LI']:.2f}/{a['tail']:.2f} "
                      f"window_tokens={vector_text(a['windows'])} final_tokens={a['final']:.1f} "
                      f"CQEs_retired_at_W1_to_W4={vector_text(a['cq']['early_cqes_by_window'])} "
                      f"private_Post_to_first_CQ_P50_us={a['private_first']['Q_post_to_first_CQ_p50_us']:.2f}")
                if arm in CQ_ARM:
                    c = a["cq"]
                    print(f"G7 BS32 {label} block={n} {arm} successful_retired_tokens_at_W1_to_W4={vector_text(c['early_tokens_by_window'])} "
                          f"posted_unconfirmed_tokens_before_scan={vector_text(c['pending_tokens_before_window'])} "
                          f"after_scan_before_new_Post={vector_text(c['pending_tokens_after_retire_before_post'])} "
                          f"tail_retired/total_CQEs={a['tail_cqes']:.1f}/{a['total_cqes']:.1f}")
            print(f"G7 BS32 {label} block={n} matched_calls_by_cap={block['matched_calls']} of 10")
            if label == "controlled":
                for k,d in block["differences"].items():
                    print(f"G7 BS32 controlled block={n} {k} graph/LI/tail_saved_us={vector_text([d['saved_us'][s] for s in STAGES])}")
    for key, info in result["natural_comparisons"].items():
        savings = [info["mean_saved_us"][k] for k in STAGES]
        print(f"G7 BS32 natural {key} graph/LI/tail_saved_mean_us={vector_text(savings)} "
              f"graph_saved_by_block={vector_text(info['natural_graph_saved_by_block_us'])} "
              f"graph_gain_pct={info['natural_graph_gain_pct']:+.2f} {info['natural_graph_direction']} "
              f"dose={','.join(info['dose_notes']) or 'ACTIVE'}")
    if not result["controlled_blocks"]:
        print("G7 BS32 guarded replay skipped; natural matches and CQ dose verified per budget")
    target = out.parent.parent / f"{site}-NPU{card}-G7-BS32-window-flow.json.gz"
    bundle = dict(format="large_q4_window_flow_bundle_v1", site=site, physical_npu=card,
                  placement=placement(cell/"thp.json"), assessment=result, experiment=data)
    payload = json.dumps(bundle, separators=(",",":"), allow_nan=False).encode()
    with NamedTemporaryFile(dir=target.parent,delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(gzip.compress(payload, mtime=0))
        require(gzip.decompress(tmp.read_bytes()) == payload, "Invalid compressed report")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    print(f"RETURN_FILE={target} bytes={target.stat().st_size}")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("root", type=Path)
    report(cli.parse_args().root.resolve())
