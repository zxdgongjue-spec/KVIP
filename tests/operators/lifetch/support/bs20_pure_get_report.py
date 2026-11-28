# SPDX-License-Identifier: Apache-2.0
"""Summarize the private GETs from the same ten live states used for the clocks."""
import argparse
import json
from math import isfinite
from pathlib import Path
from statistics import median

from reporting import atomic_json


def summarize(probe):
    identity = probe["identity"]
    clocks = probe["calls"]
    pure = probe["pure_get"]["calls"]
    if (probe["correctness"] != "PASS" or len(clocks) != 10 or len(pure) != 10
            or identity["token_bytes"] != 656 or identity["batch"] != 20):
        raise ValueError("Expected ten verified BS20 clock and private GET receipts")
    rows = []
    for i, (call, sample) in enumerate(zip(clocks, pure, strict=True)):
        byte_count = sum(sum(row) for row in call["traffic"]["row_query_final"]) * identity["token_bytes"]
        span = float(sample["first_post_to_last_cq_us"])
        if (sample["ordinal"] != i or call["ordinal"] != i or sample["bytes"] != byte_count
                or byte_count <= 0 or not isfinite(span) or span <= 0):
            raise ValueError(f"Ordinal {i}: unmatched private GET work or invalid device interval")
        rows.append(dict(ordinal=i, bytes=byte_count, us=span, GB_s=byte_count/(1000*span)))
    return dict(calls=rows,
                payload_GB_s=sum(r["bytes"] for r in rows)/(1000*sum(r["us"] for r in rows)),
                call_P50_GB_s=median(r["GB_s"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("inputs", type=Path, nargs=2, metavar="ARM_JSON")
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    summary = {}
    for path, arm in zip(args.inputs, ("fixed", "rolling"), strict=True):
        probe = json.loads(path.read_bytes())
        if probe["bs20_arm"] != arm:
            raise ValueError("Wrong archived arm order")
        data = summarize(probe)
        summary[arm] = data
        print(f"G{probe['identity']['group']} BS20 {arm} PURE_GET calls={len(data['calls'])} "
              f"payload_GB_s={data['payload_GB_s']:.2f} call_P50_GB_s={data['call_P50_GB_s']:.2f}")
    atomic_json(args.output, summary)
