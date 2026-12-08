#!/usr/bin/env python3
from collections import Counter
import csv
from pathlib import Path

MANIFEST = Path(__file__).with_name("dataset.csv")
EXPECTED_BUCKETS = {
    "1K-4K": 5,
    "4K-16K": 7,
    "16K-32K": 5,
    "32K-64K": 5,
    "64K-128K": 20,
    "128K-256K": 5,
    "256K-512K": 2,
}
RANGES = {
    "1K-4K": (1024, 4096),
    "4K-16K": (4096, 16384),
    "16K-32K": (16384, 32768),
    "32K-64K": (32768, 65536),
    "64K-128K": (65536, 131072),
    "128K-256K": (131072, 262144),
    "256K-512K": (262144, 524288),
}
EXPECTED_GROUPS = {1: 9, 2: 9, 3: 9, 4: 9, 5: 9, 6: 4}

with MANIFEST.open(newline="") as stream:
    rows = list(csv.DictReader(stream))

assert len(rows) == 49, f"expected 49 requests, got {len(rows)}"
assert len({row["request_id"] for row in rows}) == 49, "duplicate request_id"

bucket_counts = Counter(row["bucket"] for row in rows)
assert dict(bucket_counts) == EXPECTED_BUCKETS, bucket_counts

group_counts = Counter(int(row["group_id"]) for row in rows)
assert dict(group_counts) == EXPECTED_GROUPS, group_counts

for row in rows:
    length = int(row["length_tokens"])
    lo, hi = RANGES[row["bucket"]]
    assert lo <= length < hi, (row, lo, hi)
    assert length >= 2048, row
    assert length % 128 == 0, row

print("VARIABLE_LENGTH_49_MANIFEST_PASS")
print("requests=49 groups=9,9,9,9,9,4")
print("bucket_counts=" + repr(dict(bucket_counts)))
print("all_lengths_topk_2048_compatible_and_128_aligned")
