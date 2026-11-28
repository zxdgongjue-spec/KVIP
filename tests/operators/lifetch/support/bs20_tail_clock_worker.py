# SPDX-License-Identifier: Apache-2.0
"""One instrumented BS20 G4/G7 donor-phase-2 call with the archived four-window GET journal."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


def cell_path(root, group):
    return root / f"g{group}/bs20/block1/fused/packed_result.json"


def fingerprints(records):
    """Hash each Q separately so clock comparisons can exclude a changed source order or slot."""
    result = []
    for r in range(20):
        row = []
        for q in range(4):
            data = np.asarray(records[f"r{r}_q{q}"])
            if data.ndim != 2 or data.shape[1] != 5 or data.dtype != np.dtype("<i4"):
                raise ValueError(f"Unexpected GET tuples at R{r}/Q{q+1}")
            row.append(dict(count=len(data),
                            ordered_source_sha256=hashlib.sha256(data[:, :4].tobytes()).hexdigest(),
                            ordered_source_slot_sha256=hashlib.sha256(data.tobytes()).hexdigest()))
        result.append(row)
    return result


def archive_check(guarded, fixed, arm, window_hash):
    direct = guarded.get("bs20_direct_control", {})
    if (guarded.get("bs20_arm") != arm or guarded.get("bs20_guarded") is not True
            or guarded.get("correctness") != "PASS" or guarded.get("calls") != 10
            or not direct.get("ordered_prefetch_match")
            or fixed.get("bs20_arm") != "fixed" or fixed.get("bs20_guarded") is not False
            or fixed.get("correctness") != "PASS" or fixed.get("calls") != 10
            or any(x.get("bs20_window_sha256") != window_hash for x in (guarded, fixed))):
        raise ValueError("Expected the verified guarded arm and its natural fixed-owner four-window journal")
    if fixed["identity"] != guarded["identity"]:
        raise ValueError("Guarded arm and frozen journal differ in host, device, native, input or protocol")


def read_probe():
    # Only the new diagnostic kernel and its parser come from the controller.
    # Everything else, including execution.py and the LI binary builder, belongs to the timed checkout.
    path = Path(__file__).resolve().with_name("four_rank_tail_clocks.py")
    spec = importlib.util.spec_from_file_location("bs20_private_terminal_clock", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def run(a):
    probe = read_probe()
    sys.path.insert(0, str(a.timed / "tests/operators/lifetch/support"))
    import kvaf
    import kvip
    import torch
    import torch_npu
    import execution as ex
    from bs20_roster_replay import DUTY_WORDS, check_owners, committed, preflight, reference, sha
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import clear_evidence, evidence, list_digest
    from large_batch_input import donor_rows, input_digest, load
    from large_batch_pair import (captured_score_oracle, check_scores, read_selected, replay_configuration)
    from large_batch_placement import field, same_card
    from reporting import atomic_json
    from workloads import ReplayPagePlan

    arm = os.environ["BS20_ROSTER_ARM"]
    card = os.environ["PEER_PHYSICAL_NPU"]
    if (arm not in ("fixed", "rolling") or a.group not in (4, 7) or card != os.environ["ASCEND_RT_VISIBLE_DEVICES"]
            or os.environ["BS20_SCORE_HELPERS"] != "1" or os.environ["BS20_SCORE_DONOR_PHASE"] != "2"
            or os.environ["BS20_ROSTER_GROUP"] != str(a.group)
            or Path(os.environ["BS20_ROSTER_FIXED_ROOT"]).resolve() != a.fixed or a.fixed == a.guarded):
        raise ValueError("Expected G4/G7 BS20 donor phase 2, one guarded arm and its natural fixed root")
    source = cell_path(a.guarded, a.group)
    guarded = json.loads(source.read_bytes())
    fixed, original = reference(str(a.fixed), a.group)
    window_hash = list_digest(original, "w")
    archive_check(guarded, fixed, arm, window_hash)
    if (not same_card(a.fixed, a.guarded) or not all(
            field(root, "bs20_score_donor_phase") == "2" and field(root, "physical_npu") == card
            for root in (a.guarded, a.fixed))):
        raise ValueError("Guarded and natural roots must both use donor phase 2 on the selected host and card")
    hostname = os.uname().nodename
    machine_id = Path("/etc/machine-id")
    if field(a.guarded, "machine_id") and machine_id.is_file():
        machine_ok = field(a.guarded, "machine_id") == machine_id.read_text().strip()
    else:
        machine_ok = field(a.guarded, "boot_id") == Path("/proc/sys/kernel/random/boot_id").read_text().strip()
    if not machine_ok or field(a.guarded, "host") != hostname:
        raise ValueError("This diagnostic belongs to another host or boot")
    rev = subprocess.check_output(["git", "-C", a.timed, "rev-parse", "HEAD"], text=True).strip()
    if (subprocess.check_output(["git", "-C", a.timed, "status", "--porcelain", "-uno"], text=True).strip()
            or not Path(ex.__file__).resolve().is_relative_to(a.timed)
            or not Path(kvaf.__file__).resolve().is_relative_to(a.kvaf_root / "build-npu/python")
            or not Path(kvip.__file__).resolve().is_relative_to(a.timed / "python")):
        raise ValueError("Timed device sources or runtime origins differ from archive")
    seq, donors = load(a.trace, a.group, 1, 20, 0, a.prepared, donor_phase=2)
    inputs, pages = seq.inputs, ReplayPagePlan(seq)
    if donors != donor_rows(20, donor_phase=2):
        raise ValueError("Appended requests differ from donor phase 2")
    a.batch, a.window_density, a.captured_score_oracle, a.packed_ten = 20, True, True, True
    a.large_window_policy = "four-ranks"
    identity = guarded["identity"]
    wanted = dict(group=a.group, batch=20, native=rev, physical_npu=int(card), host=hostname,
                  torch=str(torch.__version__), torch_npu=str(torch_npu.__version__),
                  hardware=torch.npu.get_device_name(torch.device("npu:0")), cann=str(getattr(torch.version, "cann", "")),
                  kvaf_get_kernel_sha256=sha(a.kvaf_root / "build-npu/bin/kvaf_execute_batch_get_kernels.o"),
                  donor_rows=donors, sequence_sha256=input_digest(inputs, pages, donors),
                  token_bytes=inputs.geometry["token_bytes"], physical_history=inputs.geometry["history"],
                  registered_pages=pages.page_count, query_end_minmax=[int(inputs.query_ends.min()), int(inputs.query_ends.max())],
                  calls=10, warmup=4, protocol="ten_independent_states_one_graph_one_event_v1")
    if any(identity.get(k) != v for k, v in wanted.items()):
        raise ValueError("Archive identity mismatch: " + ", ".join(k for k,v in wanted.items() if identity.get(k) != v))
    preflight(a, identity, inputs, pages)
    oracle = captured_score_oracle(inputs)[0]
    cfg = replay_configuration(a, "four-ranks")
    cfg.warmup, cfg.iterations = 0, 1
    proof = {}

    def benchmark(torch_mod, states, sequence, config, directory, *, fused):
        if not fused or len(states) != 1:
            raise ValueError("Expected exactly one diagnostic state")
        state = states[0]
        phase = guarded["bs20_measured"][0]["phase"]
        if (state.large_window_launch.source_fingerprint != guarded["cold_build_fingerprint"]
                or state.large_window_launch.bs20_arm != arm or state.bs20_phase != phase
                or not hasattr(state, "bs20_reference")):
            raise ValueError("Real compiled LI arm, duty phase or ordered control differs from archive")
        state.reset()
        state.bs20_buffer[DUTY_WORDS:].zero_()
        clear_evidence(state)
        torch_mod.npu.current_stream(state.device).synchronize()
        try:
            tail = probe.collect(state, a.output, a.timed, group=a.group)
        except BaseException as error:
            ex.NativeFetchSession.quarantine("terminal_clock_completion_uncertain", error)
            raise
        stamp = np.asarray(tail["separate_terminal_query_stamps"], dtype=np.int64)
        if stamp.shape != (20,4,32):
            raise ValueError("Incomplete diagnostic query stamps")
        # The probe uses a wider mailbox than the timed kernel. Journal offsets are
        # read from terminal.times by the archived canonical GET verifier.
        state.forward.terminal.times.copy_(torch_mod.from_numpy(stamp).to(state.device))
        selected, traffic = read_selected(state, inputs, True)
        check_scores(inputs, selected, oracle)
        state.validate(inputs)
        journal = device_journal(state, inputs, pages, traffic)
        committed(state, inputs, traffic, trace=(journal, stamp[:, :, 22]))
        observed, status = state.frozen_binding[2], state.frozen_binding[4]
        direct = evidence(original, journal, np.asarray(traffic["row_window_prefetch"]),
                          observed.cpu().numpy(), status[:, :, 0].cpu().numpy())
        actual_hash = list_digest(journal, "w")
        if not direct["ordered_prefetch_match"] or actual_hash != window_hash:
            atomic_json(a.output/"failed-four-window-guard.json", direct)
            raise ValueError("Actual pre-control membership, emitted GET source/order or destination differs")
        events = np.asarray(tail["separate_window_event_u64"], dtype="<u8")
        check_owners(events, state.bs20_duties)
        proof.update(tail=tail, traffic=traffic, direct_guard=direct,
                     final_q_fingerprints=fingerprints(journal),
                     window_journal_sha256=dict(actual=actual_hash, archived=window_hash))
        return dict(correctness="PASS", failures=[])

    result = ex.run_path(cfg, a.output/"path", seq, pages, fused=True, measure=benchmark, large_window_policy="four-ranks")
    if result["correctness"] != "PASS" or result["failures"] or result["runtime_workers"] != 32 or not proof:
        raise ValueError("Original eager validation or private diagnostic failed")
    controller = Path(__file__).resolve().parents[4]
    controller_commit = subprocess.check_output(["git", "-C", controller, "rev-parse", "HEAD"], text=True).strip()
    atomic_json(a.output/"tail-diagnostic.json", dict(input_archive=str(source), identity=identity, bs20_arm=arm,
                controller_commit=controller_commit,
                cold_build_fingerprint=guarded["cold_build_fingerprint"], diagnostics_origin="one_independent_eager_call",
                preparatory_eager_calls=1, measured_calls=0, diagnostic_calls=1, correctness="PASS", **proof))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("timed","guarded","fixed"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    parser.add_argument("group", type=int, choices=(4,7))
    for key in ("trace","kvaf_root"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    parser.add_argument("kvaf_server")
    for key in ("prepared","output"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    run(parser.parse_args())
