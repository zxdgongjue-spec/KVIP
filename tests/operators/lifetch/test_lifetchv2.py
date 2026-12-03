#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Compare graph-mode LIFetchV2 with native LI + LIDU + KVAF BatchGet."""

import sys
from functools import partial
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(Path(__file__).resolve().parent / "support"),
    str(ROOT / "python"),
    str(ROOT / "csrc/operators/lifetchv2/bench"),
]

from reporting import timing_summary  # noqa: E402
from smoke import PAGE, QUERIES, TOKEN_BYTES, main as smoke_main  # noqa: E402


def serial_benchmark(config, torch, torch_npu, runtime, view, device, payload,
                     inputs, initial_map, initial_inverse, seeded, resident):
    from execution import (
        NativeMtp, Registration, capture_native_get, native_li, prepare_native_bitmap, seed_native_bitmap,
    )
    from kvip.cache.lru import SlotLRU
    from performance import measure_graph

    Registration.require_a5_dsa_registration(("lidu_fused_batch_get_prepare_mtp_out",))
    query, key, weights, qscale, kscale, qlength, klength, page_table = inputs
    fixture = dict(
        query=query, key=key, block_table=page_table, actual_key=klength, li_query_lengths=qlength,
        actual_query=torch.arange(1, config.batch + 1, dtype=torch.int32, device=device) * QUERIES,
        native_inputs=dict(weights=weights, query_scale=qscale, key_scale=kscale),
    )
    # Native LIDU indexes request-major logical pages. Every request in this
    # fixture references the same registered physical pages as V2.
    pages = config.history // PAGE
    table = SimpleNamespace(addresses=view.addresses[:pages].repeat(config.batch),
                            valid=view.valid[:pages].repeat(config.batch))
    session = SimpleNamespace(runtime=runtime, device_table=table, batch_get_attempted=False,
                              cpu_payload=payload.unsqueeze(0).expand(config.batch, -1, -1))
    owner = SimpleNamespace(batch=config.batch, resident_budget=resident,
                            cache_map=initial_map, lease=None, session=session)
    native = NativeMtp(torch, device, owner, fixture, source_tokens=config.history,
                       padded_tokens=config.history)
    native.reverse_initial.copy_(initial_inverse)
    prepare_native_bitmap(torch, native)
    policy = SlotLRU()
    policy.resize(resident, resident)
    policy.commit(torch.arange(seeded, dtype=torch.int32).numpy())
    preferred = torch.as_tensor(policy.slots[0], device=device)
    for row in range(config.batch):
        native.preferred[row].copy_(preferred)
        seed_native_bitmap(torch, native, row, policy.bitmap[0])

    selected = None
    counts = None
    initial_cpu = initial_map.cpu()

    def call():
        nonlocal selected
        selected = native_li(torch_npu, fixture)
        native.launch(selected)

    def validate():
        nonlocal counts
        try:
            counts = native.verify(selected)[:-1]
        except ValueError as error:
            if not str(error).startswith("native_mtp_payload_mismatch:"):
                raise
            total = int(native.total.cpu().item())
            row = int(str(error).rsplit("=", 1)[1])
            forward = native.forward[row].cpu().long()
            ids = selected.reshape(config.batch, -1)[row].cpu().long().unique()
            output = native.output.reshape(config.batch, resident, TOKEN_BYTES)[row].cpu()
            mismatched = ids[(output[forward[ids]] != payload[ids]).any(dim=1)][:4]
            destinations = native.outputs[:total].cpu()
            indices = native.indices[:total].cpu()
            offsets = native.offsets[:total].cpu()
            details = []
            for token in mismatched.tolist():
                slot = int(forward[token])
                matches = (destinations == row * resident + slot).nonzero().flatten()
                descriptors = [(int(indices[i]), int(offsets[i])) for i in matches[:4]]
                details.append(dict(token=token, slot=slot, initial_slot=int(initial_cpu[row, token]),
                                    expected_source=(row * pages + token // PAGE, token % PAGE * TOKEN_BYTES),
                                    descriptors=descriptors, actual_first_bytes=output[slot, :8].tolist(),
                                    expected_first_bytes=payload[token, :8].tolist()))
            raise ValueError(f"{error}; total={total}; first mismatches={details}") from error
        rows = selected.cpu().reshape(config.batch, -1).long()
        demand = [ids[initial_cpu[row, ids] < 0].unique().numel() for row, ids in enumerate(rows)]
        if counts != demand:
            raise AssertionError(f"serial miss counts {counts} != unique demand {demand}")

    result = measure_graph(torch, call, native.reset, validate, warmup=config.warmup,
                           iterations=config.iterations, validate_each=False,
                           capture_scope=partial(capture_native_get, runtime))
    if result["correctness"] != "PASS":
        raise AssertionError(f"serial correctness failed: {result['failures']}")
    return SerialResult(result["timing"], counts)


class SerialResult:
    def __init__(self, timing, counts):
        self.timing = timing
        self.counts = counts

    def report(self, report, times, v2_counts):
        serial, v2 = self.timing, timing_summary(times)
        report("Same-input graph comparison (µs, resets outside events)")
        report("Path             avg       p50       p90       p99      N  Unique misses")
        for path, timing, counts in (("Serial", serial, self.counts), ("LIFetchV2", v2, v2_counts)):
            report(f"{path:<12}{timing['mean_us']:9.2f}{timing['p50_us']:10.2f}"
                   f"{timing['p90_us']:10.2f}{timing['p99_us']:10.2f}{timing['samples']:7d}{sum(counts):15d}")
        gain = 100 * (1 - v2["mean_us"] / serial["mean_us"])
        report(f"V2 mean reduction: {gain:+.2f}%  Serial correctness: PASS")


def main(argv=None):
    smoke_main(argv, serial_benchmark=serial_benchmark)


if __name__ == "__main__":
    main()
