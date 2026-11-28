# SPDX-License-Identifier: Apache-2.0
"""Compare ordinary four ranks with the BS32 private tile ledger, on one permitted NPU."""
import argparse
import json
import os
from pathlib import Path
from tempfile import mkdtemp

from support.four_rank_launch import DEFAULT_WORK, HERE, run_four_ranks
from support.large_batch_placement import field, placement, same_card
from support.packed_hbm import CARDS, admit, allowed_cards
from support.reporting import atomic_json


GROUPS = (10, 4, 17, 7, 2)


def read(root, group, arm, guarded):
    cell = root/f"g{group}/bs32/block1/fused"
    r = json.loads((cell/"packed_result.json").read_bytes())
    symbol = "v9_li_large_four_ranks" if arm == "fixed" else "v9_li_large_bs32_stream_rank"
    if (field(root, "bs32_stream_arm") != arm or r["bs32_stream_arm"] != arm or r["correctness"] != "PASS"
            or r["selection_oracle"] != "captured_logical_scores" or r["calls"] != 10
            or r["full_KV_Index_checked_calls"] != 10 or r["checked_queries"] != 1280
            or r["identity"]["protocol"] != "ten_independent_states_one_graph_one_event_v1"
            or r["measured_cold_symbol"] != symbol or r["diagnostic_cold_symbol"] != symbol + "_trace"
            or r["cold_build_fingerprint"] == r["diagnostic_cold_build_fingerprint"]
            or r["bs32_guarded"] != guarded or len(r["bs32_controls"]) != (10 if guarded else 0)
            or len(r["traffic"]) != 10 or len(r["bs32_work"]) != 10 or not (cell/"placement_verified").is_file()
            or r["diagnostic_ranks"]["ranks"] != [1024, 1568, 1792, 2048] or r["window_grants_per_row"] != [256]*4):
        raise ValueError(f"Missing ten-call, build, placement or four-rank receipt: {cell}")
    return r, placement(cell/"thp.json")


def compare(a, b):
    if (a["identity"] != b["identity"] or a["bs32_guarded"] != b["bs32_guarded"]
            or a["cold_build_fingerprint"] == b["cold_build_fingerprint"]):
        raise ValueError("Both arms must use the same inputs, graph and device but different cold kernels")
    matches = [
        x["tail_by_q"] is not None and x == y and
        all(tx[k] == ty[k] for k in ("row_window_prefetch", "row_query_final"))
        for x, y, tx, ty in zip(a["bs32_work"], b["bs32_work"], a["traffic"], b["traffic"], strict=True)
    ]
    direct = a["bs32_direct_work"] == b["bs32_direct_work"]
    guarded = a["bs32_guarded"]
    control = {}
    if guarded:
        for r in (a, b):
            proof = r["bs32_controls"]
            if len(proof) != 10:
                raise ValueError("Every guarded call requires a source/order/destination proof")
            control[r["bs32_stream_arm"]] = dict(matched_calls=sum(x["ordered_match"] for x in proof),
                matched_diagnostic=r["bs32_direct_control"]["ordered_match"],
                natural_reordered_windows=sum(x["natural_window_order_mismatches"] for x in proof),
                first_failed_call=next((x for x in proof if not x["ordered_match"]), None))
    control_match = all(c["matched_calls"] == 10 and c["matched_diagnostic"] for c in control.values())
    stages = ("LI", "LI23", "tail", "graph")
    def absolute(r):
        density = r["window_density"]
        return dict(mean_us={k: r["mean_us"][k] for k in stages},
                    first_useful_post_us=[e["first_useful_post_us"] for e in density["epochs"]],
                    useful_tokens=[e["used_by_final_topk"] for e in density["epochs"]],
                    posted_tokens=[e["posted_tokens"] for e in density["epochs"]])
    return dict(fixed=absolute(a), stream=absolute(b), matched_calls=sum(matches), matched_direct_journal=direct,
                ordered_control=control if guarded else None,
                ambiguous_calls={r["bs32_stream_arm"]: sum(bool(w["ambiguous_rows"]) for w in r["bs32_work"])
                                 for r in (a, b)}, diagnostic_pairs_by_cold_window=b["bs32_path_counts"],
                fixed_work_saved_us={k: a["mean_us"][k]-b["mean_us"][k] for k in stages}
                if direct and control_match and len(matches) == 10 and all(matches) else None)


def paired(fixed, stream, card, guarded):
    if (not same_card(fixed, stream) or field(stream, "physical_npu") != card
            or any(not field(fixed, k) or field(fixed, k) != field(stream, k) for k in ("kvaf", "kvaf_tree", "native"))):
        raise ValueError("Cannot compare different machines, cards, SDKs or revisions")
    rows = []
    for group in GROUPS:
        a, pa = read(fixed, group, "fixed", guarded)
        b, pb = read(stream, group, "stream", guarded)
        if pa != pb:
            raise ValueError(f"G{group}: CPU NUMA or UB device changed")
        row = dict(group=group, numa_ub=pa, **compare(a, b))
        rows.append(row)
        delta = row["fixed_work_saved_us"]
        print(f"G{group} guarded={guarded} fixed/stream graph_us={a['graph_mean_us']:.2f}/{b['graph_mean_us']:.2f} "
              f"paired={row['matched_calls']}/10 direct={row['matched_direct_journal']} "
              f"fixed_work_graph_saved_us={delta['graph'] if delta is not None else 'N/A'}", flush=True)
    return rows


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cards", choices=CARDS, nargs="+", help="ordered, permitted physical cards")
    p.add_argument("--wait-seconds", type=int, default=600)
    p.add_argument("--guarded", action="store_true", help="also time two checked fixed-order controls, reported separately")
    p.add_argument("--plan", action="store_true", help="show the run protocol without accessing a device")
    args = p.parse_args()
    print("BS32 fixed/stream; G10/G4/G17/G7/G2; four ranks 1024/1568/1792/2048, "
          "256 GETs/row/window; ten states, same card, separate doorbell diagnostics", flush=True)
    if args.plan:
        return
    if any(os.environ.get(k) for k in ("BS20_ROSTER_ARM", "BS20_ROSTER_FIXED_ROOT", "BS20_ROSTER_PLACEMENT_ROOT",
                                       "BS32_STREAM_ARM", "BS32_STREAM_PLACEMENT_ROOT", "BS32_STREAM_FIXED_ROOT", "PEER_PACKED_RESUME",
                                       "PEER_FOUR_RANK_FOLLOWUP", "PEER_RANK_DIAG_SOURCE", "PEER_FOUR_RANK_AUDIT",
                                       "PEER_BS32_LI")):
        p.error("Unset external experiment, reference and resume overrides")
    card = admit(allowed_cards(args.cards, os.environ), 32, args.wait_seconds)
    print(f"SELECTED_PHYSICAL_NPU={card} (pinned for both arms)", flush=True)
    env = dict(os.environ, PEER_TIMED_SOURCE=str(HERE.parents[2]), PEER_PHYSICAL_NPU=card,
               ASCEND_RT_VISIBLE_DEVICES=card, PEER_PACKED_HBM_WAIT=str(args.wait_seconds),
               FIXED_Q4_BATCHES="32", FIXED_Q4_GROUPS=" ".join(map(str, GROUPS)),
               PEER_FOUR_WINDOW_CARRY="0", PEER_LOCAL_WINDOW_CLOCKS="0")
    area = Path(env.get("PEER_G2_WORK", DEFAULT_WORK)).resolve()/"peer-baseline"
    area.mkdir(parents=True, exist_ok=True)
    out = Path(mkdtemp(prefix="bs32-stream-pair.", dir=area))
    print(f"COMPARISON_ROOT={out}", flush=True)
    fixed = run_four_ranks(dict(env, BS32_STREAM_ARM="fixed"), "BS32/fixed")
    stream = run_four_ranks(dict(env, BS32_STREAM_ARM="stream", BS32_STREAM_PLACEMENT_ROOT=str(fixed)), "BS32/stream")
    report = out/"comparison.json"
    result = dict(native=field(stream, "native"), physical_npu=int(card), fixed_root=str(fixed),
                  stream_root=str(stream), vs_strong_serial=None, cells=paired(fixed, stream, card, False))
    atomic_json(report, result)
    if args.guarded:
        controls = dict(env, BS32_STREAM_PLACEMENT_ROOT=str(fixed), BS32_STREAM_FIXED_ROOT=str(fixed))
        a, b = [run_four_ranks(dict(controls, BS32_STREAM_ARM=arm), f"BS32/guarded/{arm}") for arm in ("fixed", "stream")]
        result.update(guarded_fixed_root=str(a), guarded_stream_root=str(b), guarded_cells=paired(a, b, card, True))
        atomic_json(report, result)
    print(f"COMPARISON={report}")


if __name__ == "__main__":
    main()
