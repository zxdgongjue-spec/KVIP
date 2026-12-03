"""Compare steady Q4 MMAD intervals from two CANN simulator traces."""

import argparse
import re
from pathlib import Path
from statistics import mean, median


MMAD = re.compile(r"^\[info\] \[(\d+)\].*\bMMAD\s+.*XT:(0x[0-9a-f]+)", re.IGNORECASE)


def sample(path, tiles, warmup, tail):
    ticks, shapes = [], set()
    with path.open() as instructions:
        for line in instructions:
            match = MMAD.search(line)
            if match:
                ticks.append(int(match[1]))
                shapes.add(int(match[2], 16))
    if len(ticks) != tiles or len(shapes) != 1:
        raise ValueError(f"{path}: expected {tiles} identical MMAD shapes, got {len(ticks)} and {shapes}")
    ticks = ticks[warmup:tiles - tail]
    return shapes.pop(), [b - a for a, b in zip(ticks, ticks[1:])]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--tiles", type=int, default=32)
    parser.add_argument("--warmup-tiles", type=int, default=4)
    parser.add_argument("--tail-tiles", type=int, default=4)
    args = parser.parse_args()
    if min(args.warmup_tiles, args.tail_tiles) < 0 or args.tiles - args.warmup_tiles - args.tail_tiles < 3:
        parser.error("invalid steady-state sampling range")
    shape, baseline = sample(args.baseline, args.tiles, args.warmup_tiles, args.tail_tiles)
    candidate_shape, candidate = sample(args.candidate, args.tiles, args.warmup_tiles, args.tail_tiles)
    if shape != candidate_shape:
        parser.error(f"MMAD shapes differ ({shape:#x} vs {candidate_shape:#x})")
    print(f"MMAD shape={shape:#x} N={len(baseline)} (ticks)")
    for name, gaps in (("native", baseline), ("LIFetchV2", candidate)):
        paired = [(a + b) / 2 for a, b in zip(gaps[::2], gaps[1::2])]
        print(f"{name:10s} mean={mean(gaps):.2f} p50={median(gaps):.2f} max={max(gaps)} "
              f"paired_mean={mean(paired):.2f} paired_p50={median(paired):.2f}")
    print(f"delta mean={mean(candidate) - mean(baseline):+.2f} p50={median(candidate) - median(baseline):+.2f}")


if __name__ == "__main__":
    main()
