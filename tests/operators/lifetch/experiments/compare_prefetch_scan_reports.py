# SPDX-License-Identifier: Apache-2.0
"""Compare device Candidate Build and admission evidence from Serial/Q-parallel runs."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


METADATA_FIELDS = (
    "batch", "miss_percent", "device", "seed", "index_heads",
    "history", "resident", "post_aiv_count", "effective_post_aiv_count",
    "batch_per_round", "key_lengths", "active_q_per_row",
)
REQUEST_FIELDS = (
    "candidates", "candidate_tokens", "admitted", "admitted_tokens",
    "admitted_slots", "completed", "duplicates", "truncated", "scan_limited",
)


def load_report(path: Path, expected_mode: str) -> dict:
    report = json.loads(path.read_text())
    if report.get("execution") != "COMPLETED" or report.get("correctness") != "PASS":
        raise ValueError(f"{path}: run is not COMPLETED/PASS")
    prefetch = report.get("prefetch") or {}
    if not prefetch.get("enabled") or prefetch.get("scan_mode") != expected_mode:
        raise ValueError(
            f"{path}: expected Prefetch scan_mode={expected_mode!r}, "
            f"got {prefetch.get('scan_mode')!r}"
        )
    if not isinstance(prefetch.get("requests"), list):
        raise ValueError(f"{path}: missing prefetch.requests")
    return report


def compare(serial_path: Path, parallel_path: Path) -> int:
    serial = load_report(serial_path, "serial")
    parallel = load_report(parallel_path, "qparallel")

    mismatches = []
    for field in METADATA_FIELDS:
        if serial.get(field) != parallel.get(field):
            mismatches.append(
                f"metadata.{field}: serial={serial.get(field)!r} "
                f"qparallel={parallel.get(field)!r}"
            )

    for field in ("rank_start", "token_limit"):
        if serial["prefetch"].get(field) != parallel["prefetch"].get(field):
            mismatches.append(
                f"prefetch.{field}: serial={serial['prefetch'].get(field)!r} "
                f"qparallel={parallel['prefetch'].get(field)!r}"
            )

    if serial.get("v2_misses") != parallel.get("v2_misses"):
        mismatches.append(
            f"v2_misses: serial={serial.get('v2_misses')!r} "
            f"qparallel={parallel.get('v2_misses')!r}"
        )

    left = serial["prefetch"]["requests"]
    right = parallel["prefetch"]["requests"]
    if len(left) != len(right):
        mismatches.append(f"request rows differ: serial={len(left)} qparallel={len(right)}")
    if len(left) != serial["batch"] or len(right) != parallel["batch"]:
        mismatches.append(
            f"request count must equal batch: serial={len(left)}/{serial['batch']} "
            f"qparallel={len(right)}/{parallel['batch']}"
        )

    for row, (serial_row, parallel_row) in enumerate(zip(left, right)):
        for field in REQUEST_FIELDS:
            if field not in serial_row or field not in parallel_row:
                mismatches.append(f"row {row}: missing {field!r} evidence")
            elif serial_row[field] != parallel_row[field]:
                mismatches.append(
                    f"row {row}.{field}: serial={serial_row[field]!r} "
                    f"qparallel={parallel_row[field]!r}"
                )

    if mismatches:
        print("PREFETCH_SCAN_AB_COMPARE=FAIL")
        for item in mismatches:
            print(f"DIFF {item}")
        return 1

    print("PREFETCH_SCAN_AB_COMPARE=PASS")
    print(f"batch={serial['batch']} miss_percent={serial['miss_percent']}")
    print(f"history={serial['history']} resident={serial['resident']}")
    print(f"requests={len(left)}")
    for row, result in enumerate(left):
        print(
            f"row={row} candidates={result['candidates']} "
            f"admitted={result['admitted']} completed={result['completed']} "
            f"scan_limited={result['scan_limited']} "
            f"candidate_sequence=IDENTICAL slot_sequence=IDENTICAL"
        )
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("serial_report", type=Path)
    parser.add_argument("qparallel_report", type=Path)
    args = parser.parse_args(argv)
    try:
        return compare(args.serial_report, args.qparallel_report)
    except (OSError, ValueError, json.JSONDecodeError) as error:
        print(f"PREFETCH_SCAN_AB_COMPARE=ERROR: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
