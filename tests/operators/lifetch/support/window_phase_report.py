# SPDX-License-Identifier: Apache-2.0
"""Compare W3 and W2 row Post staggering on the same ten frozen G7 BS32 invocations."""
import argparse
import gzip
import json
import math
from pathlib import Path
from statistics import mean, median
from tempfile import NamedTemporaryFile

from large_batch_placement import field, placement
from last_window_gate_report import SHA, require, valid_work
from ready_prefix_report import private_first_coverage
from window_flow_report import STAGES, count, vector

ORDER = ("off", "w3", "w2")
WINDOW = {"w2": 1, "w3": 2}
PEAK_US = 4


def window_peak(posts, width):
    """Sliding half-open interval. Enclose the peak even if the store issued between the two reads."""
    if not posts:
        return dict(issue=0, lower=0, upper=0)
    starts = [begin for begin, _, _ in posts]
    ends = [end for _, end, _ in posts]
    issue = max(sum(n for begin, _, n in posts if 0 <= begin - t < width) for t in starts)
    lower = max(sum(n for begin, end, n in posts if begin >= t and end - t < width) for t in starts)
    upper = max(sum(n for begin, end, n in posts if end >= t and begin - t < width) for t in ends)
    return dict(issue=issue, lower=lower, upper=upper)


def phase_sample(sample, traffic, mhz, arm):
    events = [[] for _ in range(4)]
    matrices = [sample[k] for k in ("window_tokens", "ready_ticks", "post_ticks", "after_post_ticks")]
    require(all(len(m) == 32 and all(vector(row) for row in m) for m in matrices), "Invalid per-row Post evidence")
    require(sample["counter_mhz"] == mhz and count(sample["step_ticks"]), "Invalid Post clock calibration")
    if arm in WINDOW:
        require(sample["step_ticks"] > 0, "Missing row phase step")
    for row, (sizes, ready, before, after) in enumerate(zip(*matrices, strict=True)):
        for w, (n, r, p, a) in enumerate(zip(sizes, ready, before, after, strict=True)):
            if n:
                require(0 < r <= p <= a, "Missing or reversed Post stamps")
                if w == WINDOW.get(arm):
                    require(p - r >= (row % 4) * sample["step_ticks"], "Missing requested row phase")
                events[w].append((p, a, n))
            else:
                require(r == p == a == 0, "Recorded a doorbell on an empty row/window")
    require([sum(n for _, _, n in e) for e in events] == traffic["windows"], "Issued tokens disagree with GET journal")
    entry, first, last = (sample[k] for k in ("tail_enter_tick", "first_private_cq_tick", "last_private_cq_tick"))
    require(all(count(n) for n in (entry, first, last)) and 0 < entry <= first <= last, "Invalid observed private CQ interval")
    return dict(peaks=[window_peak(e, PEAK_US * mhz) for e in events],
                all_windows_peak=window_peak([post for e in events for post in e], PEAK_US * mhz),
                first_private_cq_from_tail_entry_us=(first-entry)/mhz,
                last_private_cq_from_tail_entry_us=(last-entry)/mhz)


def arm_summary(arm, record, reference, mhz):
    require(record["correctness"] == "PASS" and (record["rows"], record["queries"]) == (320, 1280),
            "Missing TopK, KV or Index validation")
    require(record["protocol"] == dict(submissions=1, calls=10) and
            all(len(record[k]) == 10 for k in ("samples", "phase_samples", "traffic", "work")),
            "Missing ten invocations in a single measured graph")
    require(record["work"] == reference, "Measured GET, private queue, Index or schedule differs from captured work")
    event = record["graph_event_us"]
    require(math.isfinite(event) and event > 0 and math.isclose(record["graph_mean_us"], event/10, abs_tol=.01),
            "Invalid synchronized graph duration")
    for item in record["samples"]:
        require(all(math.isfinite(item[k]) and item[k] > 0 for k in ("LI1", "LI23", "tail"))
                and math.isclose(item["LI1"] + item["LI23"], item["LI"], abs_tol=.01), "Invalid LI/tail device timing")
    for t in record["traffic"]:
        require(vector(t["windows"]) and count(t["final"]) and count(t["peak_row"]) and t["peak_row"] <= 1024,
                "Invalid four-window counts or row budget")
    calls = [phase_sample(s, t, mhz, arm) for s, t in zip(record["phase_samples"], record["traffic"], strict=True)]
    means = dict(graph=event/10, LI=mean(x["LI"] for x in record["samples"]), tail=mean(x["tail"] for x in record["samples"]))
    return dict(means_us=means, peak_4us_tokens=[{k:mean(x["peaks"][w][k] for x in calls)
                for k in ("issue", "lower", "upper")} for w in range(4)],
                all_windows_peak_4us_tokens={k:mean(x["all_windows_peak"][k] for x in calls)
                                            for k in ("issue", "lower", "upper")},
                first_private_cq_from_tail_entry_p50_us=median(x["first_private_cq_from_tail_entry_us"] for x in calls),
                last_private_cq_from_tail_entry_p50_us=median(x["last_private_cq_from_tail_entry_us"] for x in calls),
                private_first=private_first_coverage(record))


def compare(data):
    require(data["format"] == "large_q4_window_phase_v1" and data["correctness"] == "PASS", "Invalid phase receipt")
    mhz = data["counter_mhz"]
    require(math.isfinite(mhz) and mhz > 0, "Invalid clock calibration")
    source = data["captured_work"]
    require(len(source) == 10 and all(valid_work(s) for s in source) and data["restored_address_checks"] == {"1024":10},
            "Missing restored-address proof for the ten source invocations")
    images = data["images"]
    require(set(images) == {"natural", "guarded"} and all(isinstance(x.get(k), str) and SHA.fullmatch(x[k])
            for x in images.values() for k in ("li", "tail")) and images["natural"]["tail"] == images["guarded"]["tail"],
            "Unidentified device kernels or change of tail binary")
    blocks = []
    traffic_reference = None
    for block, expected in zip(data["phase_blocks"], (ORDER, ORDER[::-1]), strict=True):
        require(block["order"] == list(expected) and set(block["arms"]) == set(ORDER), "Incorrect phase run order")
        arms = {key:arm_summary(key, block["arms"][key], source, mhz) for key in expected}
        for record in block["arms"].values():
            counts = [(s["window_tokens"], t["final"]) for s, t in zip(record["phase_samples"], record["traffic"], strict=True)]
            if traffic_reference is None:
                traffic_reference = counts
            require(counts == traffic_reference, "Measured per-row window or final volumes changed at matching ordinal")
        blocks.append(dict(order=list(expected), arms=arms))
    diffs = {}
    for arm, w in WINDOW.items():
        savings = []
        peak_savings = []
        certain = []
        for b in blocks:
            off, new = b["arms"]["off"], b["arms"][arm]
            savings.append({k:off["means_us"][k]-new["means_us"][k] for k in STAGES})
            old_peak, new_peak = off["peak_4us_tokens"][w], new["peak_4us_tokens"][w]
            peak_savings.append(old_peak["issue"]-new_peak["issue"])
            certain.append(old_peak["lower"] > new_peak["upper"])
        graph = [s["graph"] for s in savings]
        direction = "FASTER_BOTH" if min(graph) > 0 else "SLOWER_BOTH" if max(graph) < 0 else "MIXED_OR_TIED"
        dose = ("LOWER_IN_BOTH_WITHIN_STAMP_BOUNDS" if all(certain) else
                "LOWER_IN_BOTH_AT_ISSUE_STAMP" if min(peak_savings) > 0 else "NO_CONSISTENT_PEAK_REDUCTION")
        diffs[arm] = dict(saved_mean_us={k:mean(x[k] for x in savings) for k in STAGES},
                          graph_saved_by_block_us=graph, target_peak_token_reduction_by_block=peak_savings,
                          graph_direction=direction, target_peak_direction=dose)
    return dict(blocks=blocks, comparisons=diffs)


def report(root):
    cell = root / "g7/bs32/block1/fused"
    require((cell/"placement_verified").is_file(), "Missing verified placement")
    data = json.loads((cell/"window_phase.json").read_bytes())
    site, card = field(root, "site"), int(field(root, "physical_npu"))
    ident = data["identity"]
    require(site in ("B16","B20","B24") and 0 <= card <= 7 and
            (ident["group"], ident["batch"], ident["physical_npu"], ident["host"], ident["native"]) ==
            (7, 32, card, field(root, "host"), field(root, "native")), "Foreign study, host, card or revision")
    assessment = compare(data)
    bundle = dict(format="large_q4_window_phase_bundle_v1", site=site, physical_npu=card,
                  placement=placement(cell/"thp.json"), assessment=assessment, experiment=data)
    target = root.parent.parent / f"{site}-NPU{card}-G7-BS32-window-phase.json.gz"
    payload = json.dumps(bundle, allow_nan=False, separators=(",", ":")).encode()
    with NamedTemporaryFile(dir=target.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        tmp.write_bytes(gzip.compress(payload, mtime=0))
        require(gzip.decompress(tmp.read_bytes()) == payload, "Invalid compressed report")
        tmp.replace(target)
    finally:
        tmp.unlink(missing_ok=True)
    for idx, block in enumerate(assessment["blocks"], 1):
        for name in block["order"]:
            a = block["arms"][name]
            peaks = a["peak_4us_tokens"]
            stages = "/".join(f"{a['means_us'][s]:.2f}" for s in STAGES)
            print(f"G7 BS32 fixed_GET block={idx} {name} matched=10/10 graph/LI/tail_mean_us={stages} "
                  f"W2/W3/all_peak_tokens_per_4us={peaks[1]['issue']:.1f}/{peaks[2]['issue']:.1f}/"
                  f"{a['all_windows_peak_4us_tokens']['issue']:.1f} "
                  f"tail_entry_to_first/last_observed_private_CQ_P50_us={a['first_private_cq_from_tail_entry_p50_us']:.2f}/"
                  f"{a['last_private_cq_from_tail_entry_p50_us']:.2f}")
    for name, d in assessment["comparisons"].items():
        delta = "/".join(f"{d['saved_mean_us'][s]:+.2f}" for s in STAGES)
        by_block = "/".join(f"{v:+.2f}" for v in d["graph_saved_by_block_us"])
        print(f"G7 BS32 {name}_vs_off graph/LI/tail_saved_mean_us={delta} graph_saved_by_block_us={by_block} "
              f"{d['graph_direction']} target_window_peak={d['target_peak_direction']}")
    print(f"RETURN_FILE={target} bytes={target.stat().st_size}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    report(parser.parse_args().root.resolve())
