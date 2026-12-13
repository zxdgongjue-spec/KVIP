# SPDX-License-Identifier: Apache-2.0
"""Build an offline Post timeline from the measured diagnostic replays."""
import argparse
import json
from pathlib import Path


def post_sample(sample):
    stages = {}
    for event in sample["device_events"]:
        name = event["stage"]
        if name in ("topk", "lidu", "plan_install", "post_descriptor"):
            key = event["row"], event["q"], name
            if key in stages:
                raise ValueError(f"Duplicate Post interval {key}")
            stages[key] = event["start_tick"], event["end_tick"]
    nodes = sample["get_nodes"]
    groups = []
    if len(sample["rounds"]) != 5 or len(nodes) not in (1, 5):
        raise ValueError("Expected five four-row Post groups")
    for i, group in enumerate(sample["rounds"]):
        node = nodes[i] if len(nodes) == 5 else None
        lanes = []
        for index in range(16):
            row, q = 4 * i + index // 4, index % 4
            start, top = stages[row, q, "topk"]
            first, lidu = stages[row, q, "lidu"]
            plan, end = stages[row, q, "plan_install"]
            a, b = stages[row, q, "post_descriptor"] if node else (plan, plan)
            if not start <= top == first <= lidu == plan <= a <= b <= end:
                raise ValueError(f"Invalid Post interval for row {row}, Q{q}")
            vote = packed = None
            if node and "post_commit_q_ticks" in node:
                vote = node["post_commit_q_ticks"][index // 4][q]
                packed = node["post_ub_packed_q"][index // 4][q]
                if not b <= vote <= end or packed not in (0, 1):
                    raise ValueError(f"Invalid Post commit for row {row}, Q{q}")
            lanes.append([start, top, lidu, a, b, end, vote, packed])
        commit = node["get_start_tick"] if node else None
        header = node["resolver_stage1_end_tick"] if node else None
        if node and not max(lane[4] for lane in lanes) <= commit <= header:
            raise ValueError("Header interval precedes descriptor completion")
        if node and "post_commit_q_ticks" in node and max(lane[6] for lane in lanes) != commit:
            raise ValueError("Last Post vote does not match commit entry")
        groups.append(dict(lanes=lanes, start=group["score_start_tick"], ready=group["score_ready_tick"],
                           reads=group["reads"], issued=node["reads"] if node else None,
                           commit=commit, header=header))
    return dict(groups=groups, done=sample["all_get_done_bound_tick"],
                initial=groups[0]["header"] or nodes[0]["get_start_tick"])


def render(files):
    rows = []
    for path in files:
        record = json.loads(path.read_text())
        if record["audit_key"] != path.stem or len(record["diagnostic_samples"]) != 5:
            raise ValueError(f"Incomplete trace for {path.name}")
        rows.append(dict(name=path.stem, repeat=path.parent.name == "confirm",
                         card=record["identity"]["physical_npu"], revision=record["identity"]["harness_revision"][:12],
                         mean=record["timing"]["mean_us"], p50=record["timing"]["p50_us"],
                         samples=[post_sample(s) for s in record["diagnostic_samples"]]))
    data = json.dumps(rows, allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    return Path(__file__).with_suffix(".html").read_text().replace("/*DATA*/", "const data=" + data + ";")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.write_text(render(args.records))
