# SPDX-License-Identifier: Apache-2.0
"""Same-card graph targets, pairing like-for-like profiled or event-only graphs."""
from pathlib import Path
from statistics import mean

from dedicated_post_report import BLOCKS, display, events, load
from large_q4_combined_report import compatible_source, local_control


def event_reference(out, serial, group, identity, published):
    if serial is None:
        return None, {}
    preferred = Path(serial["root"])
    suffix = f"g{group}/bs32"
    alternatives = {p.parents[4] for p in out.parent.glob(f"*/{suffix}/block[12]/serial/packed_result.json")}
    other = sorted(alternatives - {preferred}, key=lambda p: (p.stat().st_mtime_ns, p.name), reverse=True)
    best_root, best = None, {}
    for root in (preferred, *other):
        if root != preferred and not compatible_source(out, root):
            continue
        ref = serial if root == preferred else local_control(out, [root.name], published, "serial", identity)
        matched = {}
        for b in (ref or {}).get("blocks", {}):
            row = load(root / suffix / f"block{b}/serial/packed_result.json")
            t = events(row)
            if t is not None:
                matched[b] = t
        if len(matched) > len(best):
            best_root, best = str(root), matched
        if len(best) == len(BLOCKS):
            break
    return best_root, best


def target_rows(serial, candidate):
    if not serial:
        return None

    def metrics(s, c):
        return dict(serial_us=s, candidate_us=c, saved_us=s-c, gain_pct=100*(1-c/s),
                    gap15_us=c-0.85*s, gap20_us=c-0.80*s)

    return dict(by_block={b: metrics(s, candidate[b]) for b, s in serial.items()},
                paired_mean=metrics(mean(serial.values()), mean(candidate[b] for b in serial)),
                two_blocks_verified=set(serial) == set(BLOCKS))


def report_targets(out, group, serial, rows, published):
    identity = rows[1]["identity"]
    event_root, event_serial = event_reference(out, serial, group, identity, published)
    profiled_serial = {b: r["graph"] for b, r in (serial or {}).get("blocks", {}).items()}
    comparisons = (
        ("profiled_graph", (serial or {}).get("root"), profiled_serial, {b:r["times"]["graph"] for b,r in rows.items()}),
        ("unprofiled_graph", event_root, event_serial, {b:r["graph"] for b,r in rows.items()}),
    )
    report = {}
    for method, root, reference, new in comparisons:
        result = target_rows(reference, new)
        report[method] = result
        label = f"G{group} BS32 P8 same_card_serial {method}"
        if result is None:
            print(f"{label}=UNAVAILABLE no_matched_same_card_serial_{method}")
            continue
        result["source"] = root
        for block, values in [*result["by_block"].items(), ("paired_mean", result["paired_mean"])]:
            print(f"{label} block={block} serial/candidate_us="
                  + display(values[k] for k in ("serial_us", "candidate_us"))
                  + f" gain_pct={values['gain_pct']:+.2f} gap_to_15/20_us="
                  + display((values[k] for k in ("gap15_us", "gap20_us")), signed=True)
                  + f" paired_blocks={len(reference)}/2 positive_gap=remaining_us")
    return report
