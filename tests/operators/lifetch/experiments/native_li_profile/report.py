import csv
import os
import sys
from collections import defaultdict
from statistics import median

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
