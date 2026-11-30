# SPDX-License-Identifier: Apache-2.0
"""Time both combined BS20 natural arms on B20 NPU0 with a local captured-score oracle."""
import argparse
import os
from pathlib import Path
import subprocess
import sys

# Import the controller's extended profiler and terminal implementation before
# selecting the pinned timed tree for execution, KVIP, and the LI device image.
from bs20_combined_pair import measure as measure_pair
from bs20_tail_graph import CALLS, WARMUPS, check_state_order
from bs20_tail_recovery import measure_candidate


B20_NATIVE = "ecf059b92220ef7d8282bda6c749f6cefdcc4276"


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args], text=True).strip()


def check_target(args, env):
    expected = dict(BS20_TAIL_SITE="B20", PEER_PHYSICAL_NPU="0", ASCEND_RT_VISIBLE_DEVICES="0",
                    BS20_SCORE_HELPERS="1", BS20_ROSTER_ARM="rolling", BS20_SCORE_DONOR_PHASE="2",
                    BS20_ROSTER_PHASE="0", BS20_ROSTER_GROUP=str(args.group), BS20_TAIL_COMBINED="1")
    if any(env.get(k) != v for k, v in expected.items()) or env.get("BS20_ROSTER_FIXED_ROOT"):
        raise ValueError("Expected B20 NPU0, the donor-2 rolling LI and natural four-window GETs")
    if git(args.timed, "rev-parse", "HEAD") != B20_NATIVE or git(args.timed, "status", "--porcelain", "-uno"):
        raise ValueError("Expected the pinned, clean B20 donor-2 LI checkout")
    controller = Path(__file__).resolve().parents[4]
    if git(controller, "rev-parse", "HEAD") != env["BS20_TAIL_CONTROLLER_REV"]:
        raise ValueError("Requested controller revision differs from the live worker")
    receipts = (args.output / "hbm.txt").read_text().splitlines()
    if not any(line.startswith("HBM_CHECK physical_NPU=0 ") and line.endswith(" batch=20") for line in receipts):
        raise ValueError("Missing current B20 NPU0 BS20 device admission receipt")


def run(args):
    check_target(args, os.environ)
    sys.path.insert(0, str(args.timed / "tests/operators/lifetch/support"))
    import execution as ex
    import kvaf
    import kvip
    import torch
    import torch_npu
    from bs20_roster_replay import preflight, sha
    from large_batch_input import donor_rows, input_digest, load
    from large_batch_pair import captured_score_oracle, replay_configuration
    from reporting import atomic_json
    from workloads import ReplayPagePlan

    if (not Path(ex.__file__).resolve().is_relative_to(args.timed)
            or not Path(kvaf.__file__).resolve().is_relative_to(args.kvaf_root / "build-npu/python")
            or not Path(kvip.__file__).resolve().is_relative_to(args.timed / "python")):
        raise ValueError("LI execution or KVAF runtime loaded from the wrong checkout")
    args.batch, args.packed_ten, args.window_density, args.captured_score_oracle = 20, True, True, True
    args.large_window_policy = "four-ranks"
    sequence, donors = load(args.trace, args.group, 1, 20, 0, args.prepared, donor_phase=2)
    if donors != donor_rows(20, donor_phase=2):
        raise ValueError("The appended BS20 rows differ from donor phase 2")
    inputs, pages = sequence.inputs, ReplayPagePlan(sequence)
    identity = dict(group=args.group, batch=20, native=B20_NATIVE, physical_npu=0, host=os.uname().nodename,
                    hardware=torch.npu.get_device_name(torch.device("npu:0")), torch=str(torch.__version__),
                    torch_npu=str(torch_npu.__version__), cann=str(getattr(torch.version, "cann", "")),
                    kvaf_get_kernel_sha256=sha(args.kvaf_root / "build-npu/bin/kvaf_execute_batch_get_kernels.o"),
                    donor_rows=donors, sequence_sha256=input_digest(inputs, pages, donors),
                    token_bytes=inputs.geometry["token_bytes"], physical_history=inputs.geometry["history"],
                    registered_pages=pages.page_count,
                    query_end_minmax=[int(inputs.query_ends.min()), int(inputs.query_ends.max())],
                    calls=CALLS, warmup=WARMUPS, protocol="ten_independent_states_one_graph_one_event_v1")
    preflight(args, identity, inputs, pages)
    oracle = captured_score_oracle(inputs)
    config = replay_configuration(args, args.large_window_policy)
    candidate = {}

    def benchmark(torch_mod, states, seq, cfg, directory, *, fused):
        if not fused or len(states) != CALLS:
            raise ValueError("Expected the fused ten-state graph")
        check_state_order(states, range(CALLS), states[0].large_window_launch.source_fingerprint, "rolling", guarded=False)
        result = measure_pair(measure_candidate, ex, torch_mod, states, seq, cfg, directory, args, oracle,
                              None, "natural", candidate, os.environ["BS20_TAIL_SITE"])
        if os.environ.get("BS20_LIVE_GUARD") == "1":
            from bs20_live_guard import measure_guarded
            candidate["live_guarded"] = measure_guarded(
                ex, torch_mod, states, seq, cfg, Path(directory) / "guarded", args, oracle, identity)
        return result

    measured = ex.run_path(config, args.output / "path", sequence, pages, fused=True,
                           measure=benchmark, large_window_policy=args.large_window_policy)
    work = candidate["natural_work_by_arm"]
    if (measured["correctness"] != "PASS" or measured["failures"] or measured["runtime_workers"] != 32
            or set(work) != {"off", "on"} or not all(len(receipts) == CALLS for receipts in work.values())):
        raise ValueError("Missing natural measurements, private queues or work receipts")
    atomic_json(args.output / "candidate.json", dict(**candidate,
                identity=identity, controller=os.environ["BS20_TAIL_CONTROLLER_REV"], correctness="PASS",
                control_root=None, oracle="captured_logical_scores",
                host_boot_id=Path("/proc/sys/kernel/random/boot_id").read_text().strip()))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    path = lambda value: Path(value).resolve()
    cli.add_argument("timed", type=path)
    cli.add_argument("group", type=int, choices=(4, 7, 10, 17, 2))
    cli.add_argument("trace", type=path)
    cli.add_argument("kvaf_root", type=path)
    cli.add_argument("kvaf_server")
    cli.add_argument("prepared", type=path)
    cli.add_argument("output", type=path)
    run(cli.parse_args())
