# SPDX-License-Identifier: Apache-2.0
"""Read actual strong-serial payload and device stage times from an archived packed run."""
import argparse
import json
import math
from pathlib import Path


def serial_cell(root, group, batch):
    if batch < 16:
        raise ValueError("This reader expects single-cohort batches of at least 16")
    card = int((root / "physical_npu.txt").read_text())
    host = (root / "host.txt").read_text().strip()
    native = (root / "native.txt").read_text().strip()
    counts, fetch_us, tail_us = [], [], []
    first_identity = None
    for block in (1, 2):
        folder = root / f"g{group}/bs{batch}/block{block}/serial"
        if not (folder / "placement_verified").is_file():
            raise ValueError(f"Missing verified placement at {folder}")
        row = json.loads((folder / "packed_result.json").read_bytes())
        ident = row["identity"]
        if (row["arm"] != "serial" or row["correctness"] != "PASS" or row["get_workers"] != 2
                or (ident["group"], ident["batch"], ident["physical_npu"], ident["host"], ident["native"])
                != (group, batch, card, host, native)
                or ident["protocol"] != "ten_independent_states_one_graph_one_event_v1"
                or row["checked_queries"] != batch * 40 or row["checked_rows"] != batch * 10
                or row["full_KV_Index_checked_calls"] != 10 or row["calls"] != 10
                or len(row["samples"]) != 10 or len(row["traffic"]) != 10
                or not math.isclose(row["graph_event_us"] / 10, row["mean_us"]["graph"])
                or not ident["sequence_sha256"] or ident["token_bytes"] <= 0
                or (first_identity is not None and first_identity != ident)):
            raise ValueError(f"Invalid strong-serial identity, graph protocol or verification at {folder}")
        first_identity = ident
        for sample, traffic in zip(row["samples"], row["traffic"]):
            n = traffic["fetch"]
            f, t, prepare = sample["fetch"], sample["tail"], sample["lidu_prepare"]
            if (type(n) is not int or not 0 <= n <= batch * 8192 or not 0 < f <= t
                    or not all(math.isfinite(v) for v in (f, t, prepare))
                    or prepare <= 0 or not math.isclose(prepare + f, t, abs_tol=.001)):
                raise ValueError(f"Invalid fetch counter or device time at {folder}")
            counts.append(n)
            fetch_us.append(f)
            tail_us.append(t)
        for key in ("fetch", "tail", "lidu_prepare"):
            observed = sum(s[key] for s in row["samples"]) / 10
            if not math.isclose(observed, row["mean_us"][key], abs_tol=.001):
                raise ValueError(f"Mismatch between per-call {key} and archived mean at {folder}")
    token_bytes = first_identity["token_bytes"]
    byte_count = sum(counts) * token_bytes
    return dict(calls=len(counts), tokens=sum(counts) / len(counts), payload=byte_count / len(counts),
                fetch_us=sum(fetch_us) / len(counts), tail_us=sum(tail_us) / len(counts),
                fetch_rate=byte_count / (1000 * sum(fetch_us)), tail_rate=byte_count / (1000 * sum(tail_us)),
                input_sha=first_identity["sequence_sha256"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("--batches", nargs="+", type=int, default=[32])
    parser.add_argument("--groups", nargs="+", type=int, default=[7, 2, 10, 4, 17])
    args = parser.parse_args()
    root = args.root.resolve()
    card = (root / "physical_npu.txt").read_text().strip()
    print(f"READ_ONLY_ARCHIVE={root} physical_NPU={card} protocol=two_ten_call_graphs unit=decimal_GB/s")
    for batch in args.batches:
        for group in args.groups:
            x = serial_cell(root, group, batch)
            print(f"G{group} BS{batch} serial calls={x['calls']} tokens_per_call={x['tokens']:.2f} "
                  f"payload_bytes_per_call={x['payload']:.2f} fetch_kernel_us={x['fetch_us']:.3f} "
                  f"prepare_plus_fetch_us={x['tail_us']:.3f} fetch_GBps={x['fetch_rate']:.3f} "
                  f"prepare_plus_fetch_GBps={x['tail_rate']:.3f} input={x['input_sha']}")


if __name__ == "__main__":
    main()
