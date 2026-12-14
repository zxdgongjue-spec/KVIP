# SPDX-License-Identifier: Apache-2.0
"""Compare uninstrumented times first. Use separate, matched profiles to explain overlap."""
import csv
import json
from pathlib import Path
from statistics import median

from b16_ccu_probe import PIPELINE_ORDERS
from b16_pipeline_trace import select_sample, write_trace
from reporting import atomic_json


AIV = "historical-aiv"


def stages(case, key, record):
    """Medians of single-run quantities. Never add durations of overlapping lanes."""
    samples = record["diagnostic_samples"]
    if len(samples) != 3:
        raise ValueError(f"{case}/{key}: three independent profiles required")
    counts = record["evidence"]["counts"]
    measured = []
    for sample in samples:
        rounds = sample["rounds"]
        nodes = sample["get_nodes"]
        ccu = key != AIV
        if (len(rounds) * 2 != len(counts) or len(nodes) != (len(counts) // 4 if ccu else 1)
                or sum(n["reads"] for n in nodes) != sum(counts)
                or any(r["row_begin"] != i or r["row_end"] != i + 2 or r["reads"] != sum(counts[i:i+2])
                       for i, r in zip(range(0, len(counts), 2), rounds))):
            raise ValueError(f"{case}/{key}: wrong round geometry or profile workload")
        last_score = max(r["score_ready_tick"] for r in rounds)
        last_post = sample["last_post_tick"]
        end = sample["all_get_done_bound_tick"]
        durations = {}
        for event in sample["device_events"]:
            name = event["stage"]
            if name in ("topk", "lidu", "plan_install", "post_descriptor"):
                lane = (event["row"], event["q"])
                if lane in durations.setdefault(name, {}):
                    raise ValueError(f"Repeated {name} on {lane}")
                durations[name][lane] = event["end_tick"] - event["start_tick"]
        values = dict(last_score=last_score, last_post=last_post, get_done_bound=end,
                      done_minus_post=end-last_post, post_minus_score=last_post-last_score)
        for name in ("topk", "lidu", "plan_install"):
            if len(durations.get(name, {})) != 4 * len(counts):
                raise ValueError(f"{case}/{key}: missing {name} interval")
            values[name + "_q50"] = median(durations[name].values())
        if ccu:
            if [n["reads"] for n in nodes] != [h["reads"] for h in record["evidence"]["post_headers"]]:
                raise ValueError(f"{case}/{key}: profiled transfer sizes changed")
            first = next(n for n in nodes if n["reads"])
            desc = durations["post_descriptor"]
            if len(desc) != 4 * len(counts):
                raise ValueError(f"{case}/{key}: missing descriptor spans")
            values.update(first_nonempty_header=first["resolver_stage1_end_tick"],
                          final_header=nodes[-1]["resolver_stage1_end_tick"],
                          final_header_to_done_bound=end-nodes[-1]["resolver_stage1_end_tick"],
                          first_half_desc_q50=median(v for (row, q), v in desc.items() if row % 4 < 2),
                          second_half_desc_q50=median(v for (row, q), v in desc.items() if row % 4 >= 2),
                          vote_to_header_q50=median(n["resolver_stage1_end_tick"]-n["get_start_tick"] for n in nodes),
                          worker_finish_spread=max(sample["worker_finish_bound_ticks"])-min(sample["worker_finish_bound_ticks"]))
        else:
            submits = [e["start_tick"] for e in sample["device_events"] if e["stage"] == "submit"]
            values["first_submit"] = min(submits)
        measured.append(values)
    result = dict(case=case, arm=key, profile_replays=len(samples))
    result.update({field + "_ticks": median(row[field] for row in measured) for field in measured[0]})
    if key != AIV:
        result["empty_groups"] = sum(n["reads"] == 0 for n in nodes)
        result["last_group_reads"] = nodes[-1]["reads"]
        result["last_group_carry_in"] = nodes[-1]["reads"] - sum(counts[-4:])
    return result


def save_csv(path, rows):
    columns = list(dict.fromkeys(k for row in rows for k in row))
    temp = path.with_suffix(".tmp")
    with temp.open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)
    temp.replace(path)


def render_html(path, rows, title, records=None):
    """The overview can be built from printed graph times alone, without fake stage positions."""
    profiles = {}
    for case, arms in (records or {}).items():
        profiles[case] = {}
        for key, record in arms.items():
            number, s = select_sample(record)
            events = [[e["stage"], e["start_tick"], e["end_tick"], e.get("row"), e.get("q"),
                       e.get("aiv", e.get("worker"))] for e in s["device_events"]]
            headers = [[n["get_start_tick"], n["resolver_stage1_end_tick"], n["reads"]]
                       for n in s["get_nodes"] if key != AIV]
            profiles[case][key] = dict(number=number, events=events, headers=headers, rounds=s["rounds"],
                                       bound=s["all_get_done_bound_tick"], worker=s.get("worker_finish_bound_ticks", []))
    data = json.dumps(dict(rows=rows, title=title, profiles=profiles), ensure_ascii=False,
                      allow_nan=False, separators=(",", ":")).replace("<", "\\u003c")
    source = Path(__file__).with_name("b16_pipeline.html").read_text()
    path.write_text(source.replace("/*EMBED*/", data))


def compare_pipeline(folder, cases, plan, load, pair):
    if (folder / "pipeline-ccu").read_text() != plan:
        raise ValueError("Unexpected pipeline case order")
    records, rows, spans = {}, [], []
    first = None
    for name in cases:
        arms = records[name] = load(folder / name, True)
        stage = {key: stages(name, key, rec) for key, rec in arms.items()}
        spans.extend(stage.values())
        for key in PIPELINE_ORDERS:
            row, common = pair(folder / name, key, arms)
            if first is not None and first != common:
                raise ValueError(f"{name}: platform, settings or operator changed")
            first = common
            row["ccu_arm"] = key
            for field in ("last_score", "last_post", "get_done_bound", "post_minus_score", "done_minus_post"):
                row["ccu_minus_aiv_" + field + "_ticks"] = stage[key][field + "_ticks"] - stage[AIV][field + "_ticks"]
            rows.append(row)
            print(f"STAGES case={name} arm={key} unit=ticks median_delta_score/post/bound="
                  f"{row['ccu_minus_aiv_last_score_ticks']:+g}/{row['ccu_minus_aiv_last_post_ticks']:+g}/"
                  f"{row['ccu_minus_aiv_get_done_bound_ticks']:+g} "
                  f"first_header={stage[key]['first_nonempty_header_ticks']} "
                  f"last_group_reads={stage[key]['last_group_reads']} carry_in={stage[key]['last_group_carry_in']} "
                  f"first/second_half_desc={stage[key]['first_half_desc_q50_ticks']}/{stage[key]['second_half_desc_q50_ticks']}")
            print(f"CONTROL case={name} arm={key} producer_minus_aiv_us={row['producer_minus_aiv_mean_us']:+.2f} "
                  f"ccu_minus_producer_us={row['ccu_minus_producer_mean_us']:+.2f}")
    summary = dict(cases=len(cases), correctness="PASS", candidates={})
    for key in PIPELINE_ORDERS:
        group = [r for r in rows if r["ccu_arm"] == key]
        wins = dict(mean_wins=sum(r["ccu_minus_aiv_mean_us"] < 0 for r in group),
                    p50_wins=sum(r["ccu_minus_aiv_p50_us"] < 0 for r in group),
                    mean_and_p50_wins=sum(r["mean_and_p50_win"] for r in group))
        summary["candidates"][key] = wins
        print(f"PIPELINE_COMPARE arm={key} cases={len(cases)} ccu_mean_wins={wins['mean_wins']} "
              f"ccu_p50_wins={wins['p50_wins']} ccu_both_wins={wins['mean_and_p50_wins']} correctness=PASS")
    save_csv(folder / "results.csv", rows)
    save_csv(folder / "stages.csv", spans)
    write_trace(folder, records)
    render_html(folder / "pipeline.html", rows, f"NPU {first['platform']['physical_npu']}  ·  {folder.name.split('.')[-1]}",
                records)
    atomic_json(folder / "compare.json", dict(**first, summary=summary, cases=rows, stages=spans))
    print(f"PIPELINE_FILES csv={folder/'results.csv'} stages={folder/'stages.csv'} "
          f"timeline={folder/'pipeline.html'} perfetto={folder/'trace.json'}")
    return summary
