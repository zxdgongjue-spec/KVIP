# SPDX-License-Identifier: Apache-2.0
"""Capture ten guarded BS20 G4 or G7 calls inside one diagnostic graph."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np

import bs20_pure_get
from bs20_tail_recovery import measure_candidate
from bs20_tail_graph import CALLS, ORIGIN, WARMUPS, check_state_order, replay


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
            or guarded.get("correctness") != "PASS" or guarded.get("calls") != CALLS
            or guarded.get("full_KV_Index_checked_calls") != CALLS
            or len(guarded.get("bs20_measured", [])) != CALLS
            or guarded.get("graph_protocol", {}).get("calls_per_graph") != CALLS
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
    window_probe = os.environ.get("BS20_WINDOW_CQ_PROBE") == "1"
    sys.path.insert(0, str(a.timed / "tests/operators/lifetch/support"))
    import kvaf
    import kvip
    import torch
    import torch_npu
    import execution as ex
    from bs20_roster_replay import DUTY_WORDS, check_owners, preflight, reference, sha
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import evidence, list_digest
    from fixed_q4_packed_worker import FrozenPackedRound
    from large_batch_input import donor_rows, input_digest, load
    from large_batch_pair import (captured_score_oracle, check_scores, read_selected, replay_configuration)
    from large_batch_placement import field, same_card
    from reporting import atomic_json
    from workloads import ReplayPagePlan

    arm = os.environ["BS20_ROSTER_ARM"]
    card = os.environ["PEER_PHYSICAL_NPU"]
    scope = os.environ.get("BS20_TAIL_RECOVERY_SCOPE")
    frozen_get = scope != "natural"
    guard_root = os.environ.get("BS20_ROSTER_FIXED_ROOT")
    if (scope not in (None, "guarded", "natural") or (scope and arm != "rolling")
            or (bool(guard_root) != frozen_get) or (guard_root and Path(guard_root).resolve() != a.fixed)
            or arm not in ("fixed", "rolling") or a.group not in (4, 7) or card != os.environ["ASCEND_RT_VISIBLE_DEVICES"]
            or os.environ["BS20_SCORE_HELPERS"] != "1" or os.environ["BS20_SCORE_DONOR_PHASE"] != "2"
            or os.environ["BS20_ROSTER_GROUP"] != str(a.group)
            or a.fixed == a.guarded):
        raise ValueError("Expected G4/G7 BS20 donor phase 2, one guarded arm and its natural fixed root")
    source = cell_path(a.guarded, a.group)
    guarded = json.loads(source.read_bytes())
    fixed, original = reference(str(a.fixed), a.group)
    window_hash = list_digest(original, "w")
    if frozen_get:
        archive_check(guarded, fixed, arm, window_hash)
    elif (guarded.get("bs20_guarded") is not False or guarded.get("bs20_arm") != arm
          or guarded["identity"] != fixed["identity"]):
        raise ValueError("Expected matched natural rolling archive")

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
    oracle = captured_score_oracle(inputs)
    cfg = replay_configuration(a, "four-ranks")
    cfg.warmup, cfg.iterations = WARMUPS, CALLS
    proof = []
    pure_get = None
    candidate = {}

    def benchmark(torch_mod, states, sequence, config, directory, *, fused):
        nonlocal pure_get
        if not fused:
            raise ValueError("Expected one fused workload graph")
        receipts = guarded["bs20_measured"]
        check_state_order(states, [r["phase"] for r in receipts], guarded["cold_build_fingerprint"],
                          arm, guarded=frozen_get)
        if scope and os.environ.get("BS20_TAIL_STAGES") == "1":
            from bs20_stage_compare import measure
            return measure(measure_candidate, ex, torch_mod, states, sequence, config, directory,
                           a, oracle, guarded, scope, candidate)
        if scope:
            return measure_candidate(ex, torch_mod, states, sequence, config, directory,
                                     a, oracle, guarded, scope, candidate)
        frozen = FrozenPackedRound(states, inputs, oracle, True)

        def reset(state):
            frozen.reset(state)
            state.bs20_buffer[DUTY_WORDS:].zero_()
            state.rotating.rank_progress.zero_()

        mhz = replay(torch_mod, states, reset, probe, a.timed, ex.NativeFetchSession.quarantine)
        journals = []
        for ordinal, (state, archived) in enumerate(zip(states, receipts, strict=True)):
            # device_journal below checks the complete ordered Index for this same call.
            tail = probe.read_bound_probe(state, mhz, group=a.group, verbose=False, verify_index=False)
            stamp = np.asarray(tail["separate_terminal_query_stamps"], dtype=np.int64)
            if stamp.shape != (20, 4, 32):
                raise ValueError(f"State {ordinal}: incomplete diagnostic stamps")
            # The probe uses a second array after the timed terminal ABI. Restore
            # diagnostic offsets to the archived reader's normal timing tensor.
            state.forward.terminal.times.copy_(torch_mod.from_numpy(stamp).to(state.device))
            selected, traffic = read_selected(state, inputs, True)
            check_scores(inputs, selected, oracle[ordinal])
            state.validate(inputs)
            journal = device_journal(state, inputs, pages, traffic)
            observed, status = state.frozen_binding[2], state.frozen_binding[4]
            direct = evidence(original, journal, np.asarray(traffic["row_window_prefetch"]),
                              observed.cpu().numpy(), status[:, :, 0].cpu().numpy())
            wanted = archived["ordered"]
            if (not wanted["ordered_prefetch_match"] or not direct["ordered_prefetch_match"]
                    or direct["actual_window_sha256"] != wanted["actual_window_sha256"]
                    or direct["actual_window_sha256"] != window_hash
                    or direct["actual_final_sources_sha256"] != wanted["actual_final_sources_sha256"]):
                atomic_json(a.output / f"failed-guard-{ordinal}.json", direct)
                raise ValueError(f"State {ordinal}: four-window journal or ordered final sources changed")
            events = np.asarray(tail["separate_window_event_u64"], dtype="<u8")
            check_owners(events, state.bs20_duties)
            journals.append(journal)
            proof.append(dict(ordinal=ordinal, phase=state.bs20_phase, tail=tail, traffic=traffic,
                              direct_guard=direct, final_q_fingerprints=fingerprints(journal),
                              archived_final_destination_match=direct["actual_final_destinations_sha256"]
                              == wanted["actual_final_destinations_sha256"]))
        # Keep each state's registered output, remote table and private SQ/CQ
        # alive until the transport-only control finishes on these exact buffers.
        if window_probe:
            return dict(correctness="PASS", failures=[])
        pure_get = bs20_pure_get.measure(torch_mod, states, journals, [call["tail"] for call in proof],
                                        mhz, a.timed, ex.NativeFetchSession.quarantine)
        return dict(correctness="PASS", failures=[])

    result = ex.run_path(cfg, a.output/"path", seq, pages, fused=True, measure=benchmark, large_window_policy="four-ranks")
    if scope:
        if result["correctness"] != "PASS" or result["failures"] or result["runtime_workers"] != 32 or not candidate:
            raise ValueError("Candidate graph or transport validation failed")
        atomic_json(a.output/"candidate.json", dict(**candidate, control_root=str(a.guarded), identity=identity,
                    controller=os.environ["BS20_TAIL_CONTROLLER_REV"], correctness="PASS"))
        return
    if (result["correctness"] != "PASS" or result["failures"] or result["runtime_workers"] != 32
            or len(proof) != CALLS or (not window_probe and pure_get is None)):
        raise ValueError("Original eager validation or private diagnostic failed")
    controller = Path(__file__).resolve().parents[4]
    controller_commit = subprocess.check_output(["git", "-C", controller, "rev-parse", "HEAD"], text=True).strip()
    if window_probe:
        if arm != "rolling" or a.group != 7:
            raise ValueError("Window first-CQ probe requires rolling G7")
        calls = []
        for entry in proof:
            timing = entry["tail"]["decoded"]
            observation = timing["window_cq_at_first_final"]
            mhz = entry["tail"]["clock_mhz"]
            late_doorbell = max(w["last_post"] for row in timing["prefetch_by_row"]
                                for w in row["windows"] if w["window"] == 3)
            probes = [s for row in observation["rows"] for s in row["snapshots"]]
            longest_observation = max(s["cycles"][1]-s["cycles"][0] for s in probes)/mhz
            cut = observation["first_final_cycle_bounds"]
            calls.append(dict(ordinal=entry["ordinal"], clock_mhz=mhz,
                              last_w3_to_first_final_us=[(tick-late_doorbell)/mhz for tick in cut],
                              longest_snapshot_us=longest_observation,
                              window_hash=entry["direct_guard"]["actual_window_sha256"],
                              final_source_hash=entry["direct_guard"]["actual_final_sources_sha256"],
                              final_destination_hash=entry["direct_guard"]["actual_final_destinations_sha256"],
                              archived_final_destination_match=entry["archived_final_destination_match"],
                              traffic=entry["traffic"]["posted_per_window"], final_tokens=entry["traffic"]["final"],
                              **observation))
        atomic_json(a.output/"window-cq.json", dict(correctness="PASS", identity=identity, controller=controller_commit,
                    archived_four_window_source=str(source), arm=arm, pure_get_submissions=0, calls=calls,
                    captured_workload_graphs=1, diagnostic_graph_submissions=1,
                    clock_definition="unmodified private doorbell bounded by pre/post AIV cycle readings"))
        return
    atomic_json(a.output/"tail-diagnostic.json", dict(input_archive=str(source), identity=identity, bs20_arm=arm,
                controller_commit=controller_commit,
                cold_build_fingerprint=guarded["cold_build_fingerprint"], diagnostics_origin=ORIGIN,
                pre_capture_eager_calls=CALLS, warmup_graph_submissions=WARMUPS, captured_workload_graphs=1,
                diagnostic_graph_submissions=1, measured_calls=0, diagnostic_calls=CALLS,
                correctness="PASS", calls=proof, pure_get=pure_get))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("timed","guarded","fixed"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    parser.add_argument("group", type=int, choices=(4, 7))
    for key in ("trace","kvaf_root"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    parser.add_argument("kvaf_server")
    for key in ("prepared","output"):
        parser.add_argument(key, type=lambda s: Path(s).resolve())
    run(parser.parse_args())
