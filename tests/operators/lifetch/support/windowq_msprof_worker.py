#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Run one checked, MSTX-marked Window Q graph under external msprof."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

KVAF_REVISION = "813f1750a50b7e6c92d5f5397f2fbc05befef6da"
SMALL_BATCHES = (1, 2, 4, 8, 16)
WIDE_BATCHES = (20, 24, 28, 32)
WIDTHS = {"native": None, "q1": None, "reassign": None, "early_q1": None, "q2": 3, "q4": 4}
COLD_GROUPS = {1: [16], 2: [32, 32, 32], 4: [32, 30, 30], 8: [32, 28, 28]}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "fixture", "oracle", "kvaf-root", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    for name in ("device", "physical-npu", "batch"):
        parser.add_argument(f"--{name}", type=int, required=True)
    parser.add_argument("--kvaf-server", required=True)
    parser.add_argument("--revision", required=True, help="Revision shared with the performance oracles")
    parser.add_argument("--route", choices=WIDTHS, required=True)
    parser.add_argument("--target-epoch", type=int, help="Profile this early window and its successor")
    args = parser.parse_args()
    sizes = SMALL_BATCHES + WIDE_BATCHES
    if args.route in ("q1", "early_q1"):
        sizes = SMALL_BATCHES
    elif args.route == "reassign":
        sizes = tuple(COLD_GROUPS)
    elif args.route == "q2":
        sizes = (16, *WIDE_BATCHES)
    elif args.route == "q4":
        sizes = WIDE_BATCHES
    if args.batch not in sizes:
        parser.error(f"{args.route} supports batch sizes {sizes}")
    if args.target_epoch is not None:
        if args.route not in ("q1", "early_q1") or args.target_epoch not in {1: (0,), 2: (1, 2)}.get(args.batch, ()):
            parser.error("--target-epoch requires BS1 W0 or BS2 W1/W2 and a Q1 route")
    elif args.route == "early_q1":
        parser.error("early_q1 requires --target-epoch")
    if min(args.device, args.physical_npu) < 0:
        parser.error("Device numbers must be nonnegative.")
    return args


def check_revision(path, expected, *, require_clean=False):
    command = ["git", "-C", str(path)]
    actual = subprocess.check_output([*command, "rev-parse", "HEAD"], text=True).strip()
    if actual != expected:
        raise ValueError(f"Expected {expected} at {path}, found {actual}")
    if require_clean and subprocess.check_output([*command, "status", "--porcelain", "-uno"], text=True).strip():
        raise ValueError(f"Expected clean tracked sources at {path}")


def main():
    args = parse_args()
    repo = args.repo.resolve(strict=True)
    kvaf_root = args.kvaf_root.resolve(strict=True)
    check_revision(repo, args.revision, require_clean=True)
    check_revision(kvaf_root, KVAF_REVISION)

    manifest = json.loads((args.fixture / "fixture.json").read_text())["full_chain_fixture"]
    if manifest["requested_miss_percent"] != 10 or manifest["seed"] != 43:
        raise ValueError("The fixture must match the performance run's miss 10%, seed 43 case")

    small_q2 = args.route == "q2" and args.batch == 16
    mode = None if small_q2 else WIDTHS[args.route]
    reassign = args.route == "reassign"
    early_epoch = args.target_epoch if args.route == "early_q1" else None
    small_width = 2 if small_q2 else 1 if args.route in ("q1", "reassign", "early_q1") else None
    os.environ["KVIP_LIFETCH_WINDOW_Q"] = "0" if args.route == "native" else "1"
    os.environ.pop("KVIP_LARGE_WINDOW_QUERIES_PER_WORKER", None)
    os.environ.pop("KVIP_SMALL_WINDOW_QUERIES_PER_WORKER", None)
    os.environ.pop("KVIP_SMALL_WINDOW_SCORE_REASSIGN", None)
    os.environ.pop("KVIP_EARLY_WINDOW_Q1_EPOCH", None)
    if early_epoch is not None:
        os.environ["KVIP_EARLY_WINDOW_Q1_EPOCH"] = str(early_epoch)
    if reassign:
        os.environ["KVIP_SMALL_WINDOW_SCORE_REASSIGN"] = "1"
    if small_q2:
        os.environ["KVIP_SMALL_WINDOW_QUERIES_PER_WORKER"] = "2"
    if mode is not None:
        os.environ["KVIP_LARGE_WINDOW_QUERIES_PER_WORKER"] = str(mode)
    sys.path[:0] = [str(repo / "tests/operators/lifetch/support"), str(repo / "python"),
                    str(kvaf_root / "build-npu/python")]

    import execution
    from fixed_q4_packed_archive import PACKED, load_archived_oracle
    from fixed_q4_packed_worker import verify_early_window_q1, window_q_rows_by_width
    from large_batch_pair import CALLS, WARMUP, check_scores, read_selected, selected_device
    from large_batch_input import SYNTHETIC_GROUP, input_digest, load_synthetic
    import numpy as np
    import torch
    import torch_npu
    from workloads import ReplayPagePlan, configuration

    device, physical_npu = selected_device(args.device, args.physical_npu)
    torch.npu.set_device(device)
    sequence, donors = load_synthetic(args.fixture.resolve(), args.batch)
    inputs = sequence.inputs
    pages = ReplayPagePlan(sequence)
    with (kvaf_root / "build-npu/bin/kvaf_execute_batch_get_kernels.o").open("rb") as stream:
        sdk_sha = hashlib.file_digest(stream, "sha256").hexdigest()
    identity = dict(
        group=SYNTHETIC_GROUP, batch=args.batch, native=args.revision, protocol=PACKED,
        sequence_sha256=input_digest(inputs, pages, donors), physical_npu=physical_npu,
        host=os.uname().nodename, calls=CALLS, warmup=WARMUP,
        hardware=torch.npu.get_device_name(torch.device(f"npu:{device}")),
        torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
        cann=str(getattr(torch.version, "cann", "")), kvaf_get_kernel_sha256=sdk_sha,
        physical_history=inputs.geometry["history"], token_bytes=inputs.geometry["token_bytes"],
        registered_pages=pages.page_count, query_end_minmax=[int(inputs.query_ends.min()), int(inputs.query_ends.max())],
        donor_rows=donors,
    )
    oracle = load_archived_oracle(args.oracle.resolve(strict=True), identity, repo, q1_study=True)
    output = args.output.resolve()
    config = configuration([
        "bench", "--transport", "urma", "--input", "synthetic", "--device", str(device),
        "--kvaf-root", str(kvaf_root), "--kvaf-server", args.kvaf_server, "--output", str(output),
        "--prefetch-rank-start", "1024", "--prefetch-tokens", "1024", "--intermediate-fetches", "4",
        "--warmup", "0", "--iterations", "1",
    ])

    def measure(torch, states, sequence, config, directory, *, fused):
        (state,) = states
        terminal = state.forward.terminal
        if not fused or terminal is None:
            raise ValueError("Expected one fused state with parallel Terminal")
        scratch = getattr(terminal, "window_q1_scratch", None)
        actual_mode = getattr(terminal, "large_window_queries_per_worker", None)
        actual_width = getattr(terminal, "small_window_queries_per_worker", None)
        if (actual_mode != mode or actual_width != small_width
                or bool(getattr(terminal, "score_reassign", False)) != reassign
                or getattr(terminal, "early_window_q1_epoch", None) != early_epoch
                or (scratch is not None) != (args.route != "native")):
            raise ValueError(f"Device bound the wrong Window Q route for {args.route}")

        if reassign:
            terminal.attach_score_group_receipts()
        if args.target_epoch is not None:
            terminal.attach_early_q1_score_trace()

        # run_path has already run and synchronized an eager check. Restore
        # that same cache state for the one graph call under the marker.
        state.forward.set_diagnostics(args.target_epoch is not None)
        state.reset()
        stream = torch.npu.current_stream(state.device)
        capture = torch.npu.Stream()
        graph = torch.npu.NPUGraph()
        stream.synchronize()
        label = f"WINDOWQ_BS{args.batch}_{args.route}_REPLAY"
        mstx = getattr(torch_npu.npu, "mstx", None)

        try:
            with state.lease.capture_scope(), torch.npu.stream(capture), torch.npu.graph(graph, stream=capture):
                state.forward()
            capture.synchronize()
        except BaseException as error:
            execution.NativeFetchSession.quarantine("windowq_trace_capture_completion_uncertain", error)
        try:
            print(f"{label} BEGIN", flush=True)
            marker = mstx.range_start(label, stream) if mstx is not None else 0
            try:
                graph.replay()
                if marker:
                    mstx.range_end(marker)
                stream.synchronize()
            except BaseException as error:
                execution.NativeFetchSession.quarantine("windowq_trace_replay_completion_uncertain", error)
            print(f"{label} END mstx={int(bool(marker))}", flush=True)
            selected, traffic = read_selected(state, inputs, True)
            exact = check_scores(inputs, selected, oracle[0])
            state.validate(inputs)
            if scratch is not None:
                receipts = scratch[:state.batch, 1:, :5].cpu().numpy()
                if not np.all(receipts[:, :, 0] == 1):
                    raise ValueError("Missing Window Q device completion receipts")
                if small_q2:
                    if not np.all(receipts[:, :, 4] == 2):
                        raise ValueError("Missing BS16 Q2 width receipts")
                    traffic["small_window_queries_per_worker"] = 2
                if mode is not None:
                    traffic["window_q_rows_by_width"] = window_q_rows_by_width(receipts[:, :, 4], mode)
            if reassign:
                rounds = terminal.rotating.runtime_shape.rounds
                marks = terminal.score_group_receipts[:, 1:rounds].cpu().numpy()
                groups = marks.sum(axis=0).tolist()
                if np.any((marks != 0) & (marks != 1)) or groups != COLD_GROUPS[args.batch]:
                    raise ValueError(f"Unexpected Cold Score group receipts: {groups}")
                traffic["cold_score_groups_by_window"] = groups
                print(f"COLD_SCORE_GROUPS BS{args.batch} {groups}", flush=True)
            if args.target_epoch is not None:
                if early_epoch is not None:
                    verify_early_window_q1(terminal.early_window_q1_scratch.cpu().numpy(), state.batch)
                from early_q1_trace_report import trace_metrics
                metrics = trace_metrics(
                    state.batch, args.target_epoch, state.rotating.service_lanes,
                    state.rotating.events.cpu().numpy().reshape(-1, 128).copy().view("<u8").tolist(),
                    terminal.early_q1_score_trace.cpu().tolist(),
                )
                if early_epoch is not None:
                    owners = [row["service_core"] for row in metrics["service"] if row["epoch"] == early_epoch]
                    if owners != [8 * state.batch + 2 * lane for lane in range(state.batch)]:
                        raise ValueError(f"Unexpected dedicated WQE owner groups: {owners}")
                output.mkdir(parents=True, exist_ok=True)
                (output / "early_q1_trace.json").write_text(json.dumps(metrics, indent=2) + "\n")
                print(f"EARLY_Q1_TRACE target=W{args.target_epoch} {output / 'early_q1_trace.json'}", flush=True)
            return dict(correctness="PASS", failures=[], route=args.route, window_mode=mode,
                        replay_marker=label, mstx_marker_present=bool(marker), checked_calls=1,
                        exact_topk_queries=exact, traffic=traffic)
        finally:
            graph.reset()

    result = execution.run_path(config, output / "path", sequence, pages, fused=True,
                                measure=measure, preserve_initial_lru=True)
    if result["correctness"] != "PASS" or result["failures"]:
        raise ValueError(f"Unchecked trace: {output / 'path/path_result.json'}")
    print(f"WINDOWQ_TRACE_PASS route={args.route} batch={args.batch}", flush=True)


if __name__ == "__main__":
    main()
