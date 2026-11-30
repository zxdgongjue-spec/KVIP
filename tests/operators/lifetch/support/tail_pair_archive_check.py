# SPDX-License-Identifier: Apache-2.0
"""Read completed G7 natural tail pairs without importing the device runtime."""
import argparse
from collections import Counter
import gzip
import json
from math import isclose
from pathlib import Path
import re
from statistics import mean, median
from tempfile import TemporaryDirectory


ARMS = ("fine_order", "dynamic")
KEYS = ("windows", "tail", "tail_by_q", "joint")
SHA = re.compile("[0-9a-f]{64}")
MEASURED_REVISION = "c4fa2e094507ae0715bbe7f7cd8ba774c68807d3"


def require(condition, message):
    if not condition:
        raise ValueError(message)


def fmt(values):
    return "/".join(f"{v:.2f}" for v in values)


def matches(left, right):
    """Count resolved matches by ordinal, then with arbitrary one-to-one pairing."""
    require(len(left) == len(right), "Mismatched number of invocations")
    same = sum(a is not None and a == b for a, b in zip(left, right))
    common = Counter(a for a in left if a is not None) & Counter(b for b in right if b is not None)
    return same, sum(common.values())


def compare(label, left, right):
    stats = []
    for k in KEYS:
        same, rematched = matches(left[k], right[k])
        stats.append(f"{k}={same}/{rematched}")
    print(label, "same_index/rematched", *stats)


def read_arm(root, bs, arm, number, official, card, native):
    cell = root / arm / "g7" / f"bs{bs}" / f"block{number}" / "fused"
    require((cell / "placement_verified").is_file(), f"Missing placement receipt at {cell}")
    d = json.loads((cell / "packed_result.json").read_bytes())
    identity, protocol = d["identity"], d["graph_protocol"]
    require((identity["group"], identity["batch"], identity["physical_npu"], identity["native"],
             d["tail_policy"], d["measurement_block"], d["correctness"]) ==
            (7, bs, card, native, arm, number, "PASS"), f"Unexpected input, arm or result at {cell}")
    require(protocol["official_graph_submissions"] == protocol["device_event_pairs"] == 1 and
            protocol["calls_per_graph"] == protocol["independent_states"] == len(d["samples"]) ==
            len(d["schedules"]) == len(d["committed_work"]) == len(d["traffic"]) == 10,
            f"Unexpected graph protocol at {cell}")
    ledgers = {k: [] for k in KEYS}
    routes = []
    team_peaks, after_first, max_rows = [], [], []
    for work, schedule, traffic in zip(d["committed_work"], d["schedules"], d["traffic"]):
        for k in KEYS[:-1]:
            val = work[k]
            if k == "tail_by_q" and work["ambiguous_rows"]:
                require(val is None, "Resolved ambiguous Q ledger")
            else:
                require(isinstance(val, str) and SHA.fullmatch(val), f"Invalid {k} digest at {cell}")
            ledgers[k].append(val)
        ledgers["joint"].append(tuple(work[k] for k in KEYS[:-1]) if work["tail_by_q"] else None)
        teams = schedule.get("team_rows")
        if teams is None:
            teams = [[r] for r in schedule["singles"]] + schedule["pairs"]
        require(len(teams) == 16 and all(teams) and sorted(r for t in teams for r in t) == list(range(bs)),
                f"Invalid team routes at {cell}")
        routes.append(tuple(map(tuple, teams)))
        counts = traffic["row_query_final"]
        require(len(counts) == bs and all(len(row) == 4 and all(isinstance(n, int) and n >= 0 for n in row)
                                          for row in counts), f"Invalid per-Q GET counts at {cell}")
        totals = list(map(sum, counts))
        team_peaks.append(max(sum(totals[r] for r in t) for t in teams))
        after_first.append(sum(totals[r] for t in teams for r in t[1:]))
        max_rows.append(max(map(len, teams)))
    stages = {k: [s[k] for s in d["samples"]] for k in ("LI1", "LI23", "tail")}
    stages["LI"] = [a + b for a, b in zip(stages["LI1"], stages["LI23"])]
    timing = {"graph": d["graph_event_us"] / 10, "LI": mean(stages["LI"]), "tail": mean(stages["tail"])}
    require(all(isclose(v, official[k], abs_tol=0.02) for k, v in timing.items()),
            f"Full samples disagree with paired report at {cell}")
    tag = f"G7 BS{bs} block={number} {arm}"
    print(tag, "distinct_windows/tail/per_Q/joint=" + "/".join(
        str(len(set(ledgers[k]) - {None})) for k in KEYS), f"unresolved_Q={ledgers['joint'].count(None)}",
        f"distinct_routes={len(set(routes))} graph/LI/tail_us={fmt(timing.values())}")
    print(tag, "per_call_max_team_rows=" + "/".join(map(str, max_rows)),
          "per_call_max_team_final_GET=" + "/".join(map(str, team_peaks)),
          "per_call_successor_final_GET=" + "/".join(map(str, after_first)),
          "per_call_tail_us=" + fmt(stages["tail"]))
    if bs == 20:
        for k in ("LI1", "LI23", "LI"):
            print(tag, f"{k}_mean/P50_us={fmt([mean(stages[k]), median(stages[k])])}",
                  f"calls_1_to_10_us={fmt(stages[k])}")
    detail = {k: d[k] for k in ("graph_event_us", "graph_protocol", "samples", "traffic", "committed_work",
                                 "li_binary_sha256", "li_build_fingerprint", "tail_binary_sha256")}
    detail["team_rows_per_call"] = routes
    return ledgers, (identity, d["li_binary_sha256"], d["li_build_fingerprint"]), detail


def report(root, export=False):
    native = (root / "native.txt").read_text().strip()
    card = int((root / "physical_npu.txt").read_text())
    site = (root / "site.txt").read_text().strip()
    evidence = dict(archive=str(root), native=native, site=site, physical_npu=card, cases={})
    print(f"ARCHIVE={root} site={site} physical_NPU={card} unit=us")
    for bs in (20, 32):
        paired = json.loads((root / f"g7-bs{bs}-tail-pair.json").read_bytes())
        require(isinstance(paired.get("blocks"), list) and len(paired["blocks"]) == 2,
                f"Expected two completed blocks in {root}/g7-bs{bs}-tail-pair.json")
        # The summary writer copies physical_npu.txt as text. Per-arm identities store an integer.
        stored_card, stored_site = paired.get("physical_npu"), paired.get("site")
        require(stored_site == site and str(stored_card) == str(card),
                f"G7 BS{bs} summary identifies {stored_site!r} NPU {stored_card!r}, expected {site} NPU {card}")
        data = {arm: [] for arm in ARMS}
        details = []
        expected = None
        for n, block in enumerate(paired["blocks"], 1):
            contents = {}
            for arm in ARMS:
                ledgers, identity, detail = read_arm(root, bs, arm, n, block["arms"][arm], card, native)
                contents[arm] = detail
                require(expected is None or identity == expected, f"Input or LI changed for BS{bs}")
                expected = identity
                data[arm].append(ledgers)
            details.append(contents)
            compare(f"G7 BS{bs} cross_arm_block={n}", data["fine_order"][-1], data["dynamic"][-1])
        for arm in ARMS:
            compare(f"G7 BS{bs} repeat_arm={arm}", *data[arm])
        combined = [{k: halves[0][k] + halves[1][k] for k in KEYS} for halves in data.values()]
        compare(f"G7 BS{bs} cross_arm_all20", *combined)
        for k in ("graph", "LI", "tail"):
            savings = [b["arms"]["fine_order"][k] - b["arms"]["dynamic"][k] for b in paired["blocks"]]
            print(f"G7 BS{bs} dynamic_saved_{k}_block1/block2/mean_us={fmt([*savings, mean(savings)])}")
        evidence["cases"][bs] = dict(identity=expected[0], summary=paired, blocks=details)
    if export:
        dest = root / "G7-tail-pair-evidence.json.gz"
        encoded = gzip.compress(json.dumps(evidence, separators=(",", ":")).encode())
        with TemporaryDirectory(dir=root) as tmp:
            packed = Path(tmp) / dest.name
            packed.write_bytes(encoded)
            packed.replace(dest)
        print(f"RETURN_FILE={dest} bytes={dest.stat().st_size}")
    return evidence


def completed_archives(work, site, card):
    prefix = f"large-q4-tail-pair-{site}-NPU{card}-{MEASURED_REVISION}-"
    base = work / "peer-baseline"
    for root in sorted(base.glob(prefix + "*")):
        if all((root / f"g7-bs{bs}-tail-pair.json").is_file() for bs in (20, 32)):
            require((root / "native.txt").read_text().strip() == MEASURED_REVISION
                    and (root / "site.txt").read_text().strip() == site
                    and int((root / "physical_npu.txt").read_text()) == card,
                    f"Archive does not match the requested measurement: {root}")
            yield root


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("work", type=Path)
    p.add_argument("site", type=str.upper, choices=("B20", "B24"))
    p.add_argument("card", type=int, choices=range(8))
    p.add_argument("--export", action="store_true", help="Save compact evidence beside the completed reports")
    args = p.parse_args()
    roots = list(completed_archives(args.work.resolve(), args.site, args.card))
    if not roots:
        p.exit(1, f"No completed G7 tail pair in {args.work}/peer-baseline for {args.site} NPU{args.card}\n")
    for root in roots:
        report(root, export=args.export)
