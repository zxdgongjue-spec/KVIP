# SPDX-License-Identifier: Apache-2.0
"""Read the completed B20 paired experiments and compare the recorded feature combinations."""
import hashlib
import json
from functools import lru_cache
from pathlib import Path
import struct
import sys

GROUPS = (4, 7, 10, 17, 2)
SUMMARIES = {
    7: ("db13b33ab494fb57c5f6d63c645b9a6fcb3b0c70", "47f93d6d268c9b53ed1c50bf3190f9ee5a04e0889375a85be2a63dbc789f5bb9"),
    0: ("41d8af3ab1137ba0cfec121ea2ce1934f914cacc", "f0ecf400e255cf0a2d4df6ce96fffe1b61a132fb66e28af787665f98a8d5c55a"),
}
STAGES = ("graph", "LI", "tail")


@lru_cache(maxsize=24)
def device_image(path):
    data = path.read_bytes()
    if data[:6] != b'\x7fELF\x02\x01':
        return None
    offset, = struct.unpack_from('<Q', data, 40)
    size, count, names_idx = struct.unpack_from('<3H', data, 58)
    sections = [struct.unpack_from('<II4QII2Q', data, offset + i * size) for i in range(count)]
    names = sections[names_idx]
    table = data[names[4]:names[4] + names[5]]
    images = {}
    for section in sections:
        name = table[section[0]:].split(b'\0', 1)[0]
        if name.startswith(b'.ascend.kernel.'):
            body = data[section[4]:section[4] + section[5]]
            images[name] = hashlib.sha256(body).hexdigest()
    return tuple(sorted(images.items())) if images else None


def binary_ids(work, root, natural):
    native, cold = natural["li_build_fingerprint"].split('/')
    tail = natural["tail_build_fingerprint"]
    sdk_name = "unified-sdk-813f1750-d6cfd392"
    sources = work / "fused-scan-sources"
    card = natural["identity"]["physical_npu"]
    # Paths from the two completed runs. An absent cache must stay unverified.
    bases = [root / "kvaf-runtime-ncj2jyfy"] if card == 0 else [sources / sdk_name]
    result = []
    for relative in (f"four-ranks-{cold[:16]}/libtwo_cold_bridge.so", f"bs20-stage-{tail[:20]}/libbs20_stages.so"):
        images = set()
        for base in bases:
            path = base / "build-npu/lifetch" / native / relative
            if path.is_file():
                images.add(device_image(path))
        result.append(images.pop() if len(images) == 1 else None)
    return result


def load(work, card):
    commit, checksum = SUMMARIES[card]
    path = work/f"B20-NPU{card}-BS20-tail-combined-{commit[:8]}.json"
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != checksum:
        raise ValueError(f"Different summary from the returned run: {path}")
    summary = json.loads(data)
    root = Path(summary["result_root"]).resolve()
    if (summary["site"] != "B20" or summary["controller"] != commit or root.parent != work/"peer-baseline"
            or int((root/"physical_npu.txt").read_text()) != card):
        raise ValueError(f"Host/card/controller mismatch: {root}")
    cells = {}
    for case in summary["cases"]:
        group = case["group"]
        rec = json.loads((root/f"g{group}/natural/rolling/candidate.json").read_bytes())
        guard = rec.get("live_guarded") if card == 0 else json.loads((root/f"g{group}/rolling/candidate.json").read_bytes())
        if (group in cells or not guard or guard.get("correctness") != "PASS" or guard["flow_same_work_calls"] != 10
                or rec["controller"] != commit or rec["correctness"] != "PASS" or rec["identity"] != case["identity"]
                or rec["identity"]["physical_npu"] != card or rec["identity"]["group"] != group or rec["stage_arm"] != "fine_order"
                or any(rec[k] != case[k] for k in ("flow_off", "flow_on", "flow_diagnostics", "graph_protocol"))
                or rec["flow_same_work_calls"] != case["natural_same_work_calls"]
                or guard["flow_same_work_calls"] != case["guarded_same_work_calls"]
                or not rec["combined_pair"] or rec["scope"] != "natural" or rec["graph_protocol"] != guard["graph_protocol"]
                or rec["graph_protocol"]["calls_per_graph"] != 10 or rec["graph_protocol"]["official_graph_submissions"] != 1):
            raise ValueError(f"Unverified pair: NPU{card} G{group}")
        cells[group] = rec, guard, binary_ids(work, root, rec)
    if set(cells) != set(GROUPS):
        raise ValueError(f"Incomplete five-trace result: {root}")
    return cells


def main(work):
    cards = {card:load(work, card) for card in SUMMARIES}
    for group in GROUPS:
        a, b = (cards[card][group] for card in (7, 0))
        keys = ("native", "donor_rows", "sequence_sha256", "batch", "physical_history", "query_end_minmax")
        equal_inputs = all(a[0]["identity"][k] == b[0]["identity"][k] for k in keys)
        images = [('UNKNOWN' if None in (x,y) else 'MATCH' if x == y else 'DIFFER') for x,y in zip(a[2], b[2])]
        print(f"G{group} input_and_native={'MATCH' if equal_inputs else 'DIFFER'} "
              f"natural_LI_device_payload={images[0]} natural_tail_device_payload={images[1]} "
              f"flow_order_matches={a[0]['flow_order'] == b[0]['flow_order']}")
        for card in SUMMARIES:
            natural, guard, _ = cards[card][group]
            gate = guard["flow_on"]["gate_receipt"] if card == 0 else guard["flow_diagnostics"]["on"]
            for scope, rec, counts in (("natural", natural, natural["flow_diagnostics"]["on"]), ("fixed_GET", guard, gate)):
                saved = [rec["flow_off"]["mean_us"][k] - rec["flow_on"]["mean_us"][k] for k in STAGES]
                print(f"  NPU{card} {scope} same_work={rec['flow_same_work_calls']}/10 graph/LI/tail_saved_us=" +
                      "/".join(f"{x:+.2f}" for x in saved) + f" gate={counts['totals']}")


if __name__ == "__main__":
    main(Path(sys.argv[1]).resolve())
