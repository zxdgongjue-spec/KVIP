import csv
import sys
from pathlib import Path

SUPPORT = Path(__file__).resolve().parents[2] / "support"
sys.path.insert(0, str(SUPPORT))
from workloads import configuration  # noqa: E402

HERE = Path(__file__).resolve().parent
MANIFEST = HERE / "dataset.csv"


def read_rows():
    with MANIFEST.open(newline="") as stream:
        return list(csv.DictReader(stream))


def test_manifest_has_exact_49_request_distribution():
    rows = read_rows()
    assert len(rows) == 49
    expected = {
        "1K-4K": 5,
        "4K-16K": 7,
        "16K-32K": 5,
        "32K-64K": 5,
        "64K-128K": 20,
        "128K-256K": 5,
        "256K-512K": 2,
    }
    counts = {}
    for row in rows:
        counts[row["bucket"]] = counts.get(row["bucket"], 0) + 1
        length = int(row["length_tokens"])
        assert length >= 2048
        assert length % 128 == 0
    assert counts == expected


def test_manifest_group_sizes_are_safe_nine_request_cases():
    rows = read_rows()
    groups = {}
    for row in rows:
        groups.setdefault(int(row["group_id"]), []).append(row)
    assert {group: len(items) for group, items in groups.items()} == {
        1: 9, 2: 9, 3: 9, 4: 9, 5: 9, 6: 4
    }


def test_cli_accepts_per_request_key_lengths():
    rows = [row for row in read_rows() if int(row["group_id"]) == 1]
    lengths = [int(row["length_tokens"]) for row in rows]
    config = configuration([
        "bench",
        "--operator", "lifetchv2",
        "--transport", "urma",
        "--device", "4",
        "--batch-per-round", "9",
        "--post-aiv-count", "16",
        "--batches", str(len(lengths)),
        "--key-lengths", ",".join(map(str, lengths)),
        "--queries", "4",
        "--history", str(max(lengths)),
        "--resident", "16384",
        "--index-heads", "32",
        "--miss-percent", "5,10,20",
        "--warmup", "0",
        "--iterations", "1",
        "--output", "/tmp/lifetchv2-49var-parser-only",
    ])
    assert tuple(config.key_lengths) == tuple(lengths)
    assert config.batches == (9,)
    assert tuple(config.miss_percent) == (5.0, 10.0, 20.0)
