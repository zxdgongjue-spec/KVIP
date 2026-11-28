# SPDX-License-Identifier: Apache-2.0
"""BS20 cold-window duties; rows own the queues, groups own only a duty."""
import argparse
import hashlib
import json
import tarfile
from pathlib import Path
from statistics import mean


TRAIN = (4, 10, 17)
FOCUS = (2, 7)
SCORE_GROUPS = (10, 4, 17, 7, 2)
SCORE_ARMS = ("fixed", "rolling")
ROLLING_SYMBOL = "v9_li_large_rolling20"
IDLE = 20
RING = tuple(g for i in range(4) for g in
             (5*i, 20+3*i, 5*i+1, 5*i+2, 21+3*i, 5*i+3, 22+3*i, 5*i+4))
SLOTS = [[(20*w+r) % 32 for r in range(20)] for w in range(3)]
TABLE = Path(__file__).with_name("bs20_window_slots.json")


def fit(archive):
    weights = {}
    with tarfile.open(archive, "r|gz") as src:
        for member in src:
            if not member.isfile() or not member.name.endswith("/packed_result.json"):
                continue
            data = json.load(src.extractfile(member))
            ident = data["identity"]
            g = ident["group"]
            if ident["batch"] != 20 or g not in TRAIN:
                continue
            if data["correctness"] != "PASS" or g in weights:
                raise ValueError(f"Failed or duplicate training cell G{g}")
            events = data["separate_window_event_u64"]
            if len(events) != 4 or any(len(win) != 20 for win in events):
                raise ValueError("Expected BS20 and four windows")
            spans = [[rec[1] - rec[13] for rec in win] for win in events[1:]]
            if any(t <= 0 for win in spans for t in win):
                raise ValueError("Incomplete training window clocks")
            avg = mean(t for win in spans for t in win)
            weights[g] = [[t / avg for t in win] for win in spans]
    if set(weights) != set(TRAIN):
        raise ValueError(f"Expected training traces {TRAIN}, found {sorted(weights)}")
    costs = [[mean(weights[g][w][r] for g in TRAIN) for r in range(20)] for w in range(3)]
    masks = [tuple(w for w in range(3) if p in SLOTS[w]) for p in range(32)]
    loads = [0.] * 32
    expected = [mean(win) for win in costs]
    plan = []
    for w in range(3):
        slots = sorted(SLOTS[w], key=lambda p: loads[p] + sum(expected[k] for k in masks[p] if k > w))
        rows = [None] * 20
        for r, p in zip(sorted(range(20), key=lambda r: -costs[w][r]), slots):
            rows[r] = p
            loads[p] += costs[w][r]
        plan.append(rows)
    # Swapping entire assignments with the same duty mask cannot raise the peak.
    helper = [[int(RING[(p+k) % 32] >= 20) for p in range(32)] for k in range(8)]
    target = sum(loads) * 12 / 32
    while True:
        bias = [sum(t*h for t, h in zip(loads, bits)) - target for bits in helper]
        gain, pair = 0., None
        for p in range(32):
            for q in range(p+1, 32):
                if masks[p] != masks[q]:
                    continue
                delta = [(h[p]-h[q]) * (loads[q]-loads[p]) for h in helper]
                change = -sum(2*t*u + u*u for t, u in zip(bias, delta))
                if change > gain + 1e-10:
                    gain, pair = change, (p, q)
        if pair is None:
            break
        p, q = pair
        loads[p], loads[q] = loads[q], loads[p]
        for w in masks[p]:
            i, j = plan[w].index(p), plan[w].index(q)
            plan[w][i], plan[w][j] = q, p
    with archive.open("rb") as src:
        digest = hashlib.file_digest(src, "sha256").hexdigest()
    return {"train": list(TRAIN), "holdout": list(FOCUS), "archive_sha256": digest, "row_slots": plan}


def duties(mode, phase, table=None):
    if mode not in ("fixed", "team", "global", "rolling") or not 0 <= phase < 32:
        raise ValueError(f"Invalid duty mode or phase: {mode}, {phase}")
    if mode == "global":
        table = json.loads(TABLE.read_text()) if table is None else table
        slots = table["row_slots"]
        if (table["train"] != list(TRAIN) or table["holdout"] != list(FOCUS) or len(slots) != 3
                or any(sorted(a) != sorted(b) for a, b in zip(slots, SLOTS))):
            raise ValueError("Invalid held-out BS20 slot permutation")
    windows = []
    for w in range(3):
        win = [IDLE]*32
        for r in range(20):
            j = r % 12
            if mode == "global":
                g = RING[(slots[w][r] + 60*phase + phase//8) % 32]
            elif mode == "team":
                team = [20+j, *range(j, 20, 12)]
                g = 20+j if team[(j+phase+w) % len(team)] == r else r
            else:
                g = r
            if win[g] != IDLE:
                raise ValueError(f"Group {g} assigned twice in cold window {w}")
            win[g] = r
        windows.append(win)
    return windows


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("archive", type=Path)
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    args.output.write_text(json.dumps(fit(args.archive), separators=(",", ":")) + "\n")
