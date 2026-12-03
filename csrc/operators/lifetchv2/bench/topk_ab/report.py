"""Report median per-call maximum over AIVs, with the same metric for both arms."""
from collections import defaultdict
from pathlib import Path
from statistics import median
import sys

root = Path(sys.argv[1])
mhz = float(sys.argv[2]) if sys.argv[2] else None
if mhz is not None and mhz <= 0:
    raise ValueError("Clock frequency must be positive")
phases = ("load_and_prefix", "select", "merge", "write", "total")
print(f"Time unit: {'us' if mhz else 'device ticks'} (p50 of per-call max across AIVs)")
print("AIV | Variant   | Load + prefix/compact | Block TopK | Merge + IDs | Write | Full Q4")
for width in (1, 8):
    for variant in ("baseline", "threshold"):
        samples = defaultdict(list)
        for line in (root / variant / f"width-{width}.log").read_text().splitlines():
            if line.startswith("sample="):
                row = dict(field.split("=") for field in line.split())
                samples[int(row["sample"])].append(row)
        if len(samples) != 20 or any(len(rows) != width for rows in samples.values()):
            raise RuntimeError(f"{variant} width={width}: incomplete device samples")
        values = [median(max(int(row[p]) for row in rows) for rows in samples.values()) for p in phases]
        print(f"{width:3} | {variant:9} | " + " | ".join(f"{v / (mhz or 1):.2f}" for v in values))
print(f"Logs: {root}")
