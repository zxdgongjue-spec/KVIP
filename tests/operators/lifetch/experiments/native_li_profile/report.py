import csv
import os
import sys
from collections import defaultdict
from statistics import mean, median

if sys.argv[2:] == ["--score-sweep"]:
    batches = defaultdict(list)
    with open(sys.argv[1], newline="") as source:
        for row in csv.DictReader(source):
            batches[int(row["bs"])].append((float(row["score_us"]), float(row["full_li_us"])))
    print("BS | Score avg (us) | Score p50 (us) | Full LI p50 (us) | Paired delta p50 (us) | N")
    for batch, rows in sorted(batches.items()):
        score, full = zip(*rows)
        delta = median(full_us - score_us for score_us, full_us in rows)
        print(f"{batch:2} | {mean(score):14.2f} | {median(score):14.2f} | "
              f"{median(full):16.2f} | {delta:21.2f} | {len(rows)}")
    sys.exit(0)

events = defaultdict(list)
samples = defaultdict(list)
with open(sys.argv[1]) as source:
    for row in csv.reader(source):
        if row and row[0] == "event":
            events[int(row[2])].append(float(row[3]))
        elif row and row[0] == "aiv":
            samples[int(row[1])].append(tuple(map(int, row[2:])))
if not events[0] or len(events[0]) != len(events[1]) or len(samples) != len(events[0]):
    raise SystemExit("Incomplete control/profile samples")
print(f"Event median us  control={median(events[0]):.2f}  instrumented={median(events[1]):.2f}")
mhz = float(os.getenv("LIFETCH_AIV_CLOCK_MHZ", "0"))
unit = "us" if mhz > 0 else "ticks"
scale = mhz if mhz > 0 else 1
print(f"call,AIV,score_until_ready_{unit},score_write_wait_{unit},topk_until_output_{unit},topk_output_drain_{unit}")
for call, rows in sorted(samples.items()):
    if len(rows) != 64:
        raise SystemExit(f"call {call}: expected 64 AIV records")
    core, begin, enter, ready, issued, done = max(rows, key=lambda row: row[-1])
    stages = (ready-begin, ready-enter, done-ready, done-issued)
    print(f"{call},{core}," + ",".join(f"{value/scale:.2f}" for value in stages))
