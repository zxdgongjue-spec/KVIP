# SPDX-License-Identifier: Apache-2.0
"""One restored fixed-Q4 batch per state, ten independent states per measured graph."""

from pathlib import Path
import shutil

import numpy as np

from large_batch_pair import CALLS, WARMUP, check_scores, mutable_buffers, read_selected
from reporting import atomic_json


class FrozenPackedRound:
    """All invocations start with identical contents at distinct writable addresses."""

    def __init__(self, states, inputs, serial, fused, carry_credit=False, roster_dir=None):
        self.carry_credit = carry_credit
        self.inputs = inputs
        self.serial = serial
        self.fused = fused
        self.exact = 0
        self.traffic = []
        self.roster_checks = []
        self.roster_dir = roster_dir
        self.stream_work = []
        self.stream_controls = []
        self.destinations = {}
        seen = set()
        first = states[0]
        # The run_path eager sanity check advanced the first state's map and LRU.
        first.reset()
        for state in states:
            if state.initial is not inputs:
                raise ValueError("Packed states were built from different input captures")
            targets = mutable_buffers(state, fused)
            self.destinations[state] = targets
            persistent = [*targets]
            if fused:
                terminal = state.forward.terminal
                if terminal is None or len(terminal.queue_views) != 4 * state.batch or (
                    np.unique(terminal.queue_views).size != 4 * state.batch
                ):
                    raise ValueError("Missing private per-Q terminal queues")
                workers, jettys = (32, (5 * state.batch + 31) // 32) if state.batch > 16 else (40, 2)
                context = terminal.owner.context
                if (context["worker_count"], context["jettys_per_core"]) != (workers, jettys):
                    raise ValueError("Unexpected packed fused transport geometry")
                if state.lease is not first.lease:
                    raise ValueError("Expected one shared stream-ordered KVAF lease")
                persistent += [state.workspace.topk, state.update.logical_output, terminal.owner.core_status]
                if hasattr(state, "bs20_buffer"):
                    persistent.append(state.bs20_buffer)
                if hasattr(state, "bs20_reference") or hasattr(state, "bs32_reference"):
                    persistent.extend(state.frozen_binding[1:])
            else:
                if state.native.owner.session.runtime is not first.native.owner.session.runtime:
                    raise ValueError("Expected one shared strong-serial GET runtime")
                persistent += [state.native.destinations, state.native.counts]
            pointers = {tensor.data_ptr() for tensor in persistent}
            if seen & pointers:
                raise ValueError("Two packed invocations share mutable device state")
            seen.update(pointers)
        # Save only one copy for all ten destinations. The live queue pointers
        # and registered outputs remain bound; queue cursors must never rewind.
        if hasattr(first, "bs20_buffer") or hasattr(getattr(first, "large_window_launch", None), "stream_rank_arm"):
            # Reset runs outside capture and the timer; no kernel reads this backup.
            self.template = [tensor.to("cpu", copy=True) for tensor in self.destinations[first]]
        else:
            self.template = [tensor.clone() for tensor in self.destinations[first]]
        first.torch.npu.current_stream(first.device).synchronize()

    def reset(self, state):
        for target, initial in zip(self.destinations[state], self.template, strict=True):
            target.copy_(initial)
        if hasattr(state, "bs20_reference") or hasattr(state, "bs32_reference"):
            from four_rank_controlled import clear_evidence
            clear_evidence(state)

    def validate(self, state, inputs, index):
        if inputs is not self.inputs or index != len(self.traffic):
            raise ValueError("Unexpected measured packed invocation")
        selected, counts = read_selected(state, inputs, self.fused, carry_credit=self.carry_credit)
        self.exact += check_scores(inputs, selected, self.serial[index])
        state.validate(inputs)
        self.traffic.append(counts)
        if hasattr(state, "bs20_buffer"):
            from bs20_roster_replay import receipt
            failure_path = self.roster_dir / f"bs20-guard-state-{index}-failed.json" if self.roster_dir else None
            self.roster_checks.append(receipt(state, inputs, counts, failure_path=failure_path))
        if hasattr(getattr(state, "large_window_launch", None), "stream_rank_arm"):
            from bs20_roster_replay import committed
            if hasattr(state, "bs32_reference"):
                work, guard = checked_stream_work(state, inputs, counts)
                self.stream_controls.append(guard)
            else:
                work = committed(state, inputs, counts, resolve_queries=True)
            self.stream_work.append(work)


def checked_stream_work(state, inputs, counts):
    from bs20_roster_replay import committed
    from four_rank_accept_worker import device_journal
    from four_rank_controlled import list_digest
    journal = device_journal(state, inputs, state.pages, counts)
    starts = state.forward.terminal.times.cpu().numpy()[:, :, 22]
    work = committed(state, inputs, counts, trace=(journal, starts))
    work.update(tail_by_q=list_digest(journal, "q"), ambiguous_rows=[])
    return work, stream_guard_receipt(state, journal, counts)


def stream_guard_receipt(state, journal, counts):
    from four_rank_controlled import evidence
    seen, status = state.frozen_binding[2], state.frozen_binding[4]
    return evidence(state.bs32_reference, journal, np.asarray(counts["row_window_prefetch"]),
                    seen.cpu().numpy(), status[:, :, 0].cpu().numpy())


def measure_packed(ex, proofs, serial, torch, states, sequence, config, directory, *, fused, window_density=False,
                   carry_credit=False, roster_dir=None, stream_reference_dir=None):
    from fixed_q4_packed_timing import profile_fixed_graph_batch

    if len(states) != CALLS or len(sequence.rounds) != 1 or config.warmup != WARMUP or config.mode != "bench":
        raise ValueError("Expected a single frozen round, four graph warmups and ten independent measured states")
    frozen = FrozenPackedRound(states, sequence.inputs, serial, fused, carry_credit, roster_dir)

    launch = getattr(states[0], "large_window_launch", None)
    expected_li23 = "v9_li_large_four_window_credit" if carry_credit else None
    if carry_credit:
        proofs.update(large_window_policy="four-window-carry", measured_cold_symbol=expected_li23)
    if launch:
        from large_two_cold import COLD_SYMBOL
        if any(getattr(state, "large_window_launch", None) is not launch for state in states):
            raise ValueError("The packed graph contains different experimental kernels")
        expected_li23 = COLD_SYMBOL[launch.window_policy]
        if getattr(launch, "stream_rank_arm", None) == "stream":
            expected_li23 = "v9_li_large_bs32_stream_rank"
        if getattr(launch, "bs20_arm", None) == "rolling":
            from bs20_roster import ROLLING_SYMBOL
            expected_li23 = ROLLING_SYMBOL
        proofs.update(large_window_policy=launch.window_policy, measured_cold_symbol=expected_li23,
                      cold_build_fingerprint=launch.source_fingerprint)

    def profile(*args, **kwargs):
        result = profile_fixed_graph_batch(*args, batch=states[0].batch, expected_li23=expected_li23, **kwargs)
        proofs.update(result["packed"])
        return result

    result = ex.measure_replay_batch(torch, states, sequence, config, directory,
                                     fused=fused, profile=profile, frozen=frozen)
    if result["correctness"] == "PASS" and len(frozen.traffic) != CALLS:
        raise ValueError("Missing packed-state verification or transport counts")
    proofs.update(exact_ID_sets=frozen.exact, traffic=frozen.traffic)
    stream_arm = getattr(launch, "stream_rank_arm", None)
    if stream_arm:
        if len(frozen.stream_work) != CALLS:
            raise ValueError("Missing measured BS32 ordered-work ledger")
        guarded = hasattr(states[0], "bs32_reference")
        if guarded and len(frozen.stream_controls) != CALLS:
            raise ValueError("Missing BS32 guarded measured journals")
        proofs.update(bs32_stream_arm=stream_arm, bs32_work=frozen.stream_work, bs32_guarded=guarded,
                      bs32_controls=frozen.stream_controls)
    if roster_dir is not None:
        if len(frozen.roster_checks) != CALLS:
            raise ValueError("Missing measured BS20 owner receipts")
        proofs["bs20_measured"] = frozen.roster_checks
    if window_density and result["correctness"] == "PASS":
        from large_batch_pair import check_ordered_index, li_intervals
        from window_density import summarize

        # A single extra invocation runs after both events and the measured-state checks.
        # Rebuild the frozen map, but preserve the live SQ/CQ cursors.
        state = states[0]
        inputs = sequence.inputs
        state.reset()
        if roster_dir is not None:
            from bs20_roster_replay import DUTY_WORDS
            state.bs20_buffer[DUTY_WORDS:].zero_()
        mhz = state.forward.calibrate_counter_mhz()
        four_ranks = launch is not None and launch.window_policy == "four-ranks"
        if four_ranks:
            state.rotating.rank_progress.zero_()
        if stream_arm == "stream":
            state.rotating.incremental[:, :, 8:11].zero_()
        if hasattr(state, "bs20_reference") or hasattr(state, "bs32_reference"):
            from four_rank_controlled import clear_evidence
            clear_evidence(state)
        else:
            state.forward.events_src.fill_(-1)
            state.forward.events_dst.fill_(-1)
            state.forward.terminal.times.zero_()
        state.forward.times.zero_()
        stream = torch.npu.current_stream(state.device)
        stream.synchronize()
        sibling_checks = score_spans = None
        trace_args = getattr(state, "large_window_build_args", None)
        split_trace = launch is not None and launch.window_policy in ("split-role", "shared-final")
        if split_trace and not trace_args:
            raise ValueError("Split-role diagnostics require their dedicated trace kernel")
        original_launch = state.forward.terminal_function
        if trace_args:
            from large_two_cold import build, attach
            trace_launch = build(*trace_args, trace_sibling=True)
            if trace_launch.source_fingerprint == launch.source_fingerprint:
                raise ValueError("The timing and diagnostic cold builds must be separate")
            if getattr(launch, "hot_function", None) is not None:
                trace_launch.hot_function = launch.hot_function
            attach(state, trace_launch)
            proofs.update(diagnostic_cold_symbol=expected_li23 + "_trace",
                          diagnostic_cold_build_fingerprint=trace_launch.source_fingerprint)
        try:
            state.forward.set_diagnostics(True)
            state.forward()
            stream.synchronize()
            state.forward.set_diagnostics(False)
        except BaseException as error:
            ex.NativeFetchSession.quarantine("window_density_completion_uncertain", error)
            raise
        finally:
            state.forward.terminal_function = original_launch
            if trace_args:
                state.large_window_launch = launch
        state.check_completion()
        ids, traffic = read_selected(state, inputs, True, carry_credit=carry_credit)
        check_scores(inputs, ids, serial[0])
        state.validate(inputs)
        check_ordered_index(state, inputs.captured_layout, inputs.captured_hot_valid)
        events = state.rotating.events.cpu().numpy().view("<u8").tolist()
        clocks = state.forward.times.cpu().numpy()
        if roster_dir is not None:
            from bs20_roster_replay import clock_inputs
            clocks, producer, sibling_checks, score_spans = clock_inputs(state.bs20_buffer.cpu().numpy(), clocks, events)
        li = li_intervals(clocks, state.batch, mhz)
        if roster_dir is not None:
            from bs20_roster_replay import diagnostic
            proofs.update(diagnostic(state, inputs, traffic, li, events, roster_dir, producer))
        if four_ranks:
            proofs["separate_LI_diagnostic"] = li
            proofs["separate_window_event_u64"] = events
            from fixed_q4_window_ranks import decode_ranks
            from large_two_cold import FOUR_WINDOW_RANKS
            proofs["diagnostic_ranks"] = decode_ranks(state.rotating.rank_progress.cpu().numpy(),
                                                       state.rotating.query_ends.cpu().numpy(), FOUR_WINDOW_RANKS)
        if stream_arm:
            from bs20_roster_replay import committed
            from four_rank_accept_worker import device_journal
            from four_rank_controlled import list_digest
            journal = device_journal(state, inputs, state.pages, traffic)
            starts = state.forward.terminal.times.cpu().numpy()[:, :, 22]
            committed(state, inputs, traffic, trace=(journal, starts))
            proofs["bs32_direct_work"] = {part: list_digest(journal, part) for part in ("w", "q")}
            if stream_reference_dir is not None:
                from bs20_roster_replay import sha
                path = stream_reference_dir/"bs32-journal.npz"
                np.savez_compressed(path, **journal)
                proofs["bs32_journal_sha256"] = sha(path)
            if hasattr(state, "bs32_reference"):
                proofs["bs32_direct_control"] = stream_guard_receipt(state, journal, traffic)
            if stream_arm == "stream":
                from bs32_stream_work import paths_by_window
                proofs["bs32_path_counts"] = paths_by_window(state.rotating.incremental.cpu().numpy()[:, :, 8:11])
        if trace_args and not split_trace:
            count = len(events) - 1
            if not 1 <= count <= 3:
                raise ValueError("16 timestamp words per query support at most three instrumented cold windows")
            if roster_dir is None:
                words = clocks[state.batch * 64:state.batch * 128].reshape(state.batch, 4, 16)
                lane_times = words[:, :, 4:4 + 4 * count].reshape(state.batch, 4, count, 4)
                sibling_checks = lane_times[:, 3, :, 2:].tolist()
                score_spans = {name: lane_times[:, q, :, :2].tolist() for name, q in (("post_owner", 0), ("sibling", 3))}
            if four_ranks:
                if roster_dir is None:
                    proofs["separate_score_span_cycles"] = score_spans
                else:
                    proofs["bs20_producer_score_span_cycles"] = score_spans
                    if launch.bs20_arm in ("fixed", "rolling"):
                        proofs["separate_score_span_cycles"] = dict(post_owner=score_spans["producer_even"],
                                                                   sibling=score_spans["producer_odd"])
                proofs["separate_sibling_predecessor_cycles"] = sibling_checks
        winners = state.workspace.topk.cpu().numpy().reshape(state.batch, -1)
        sources = state.forward.events_src.cpu().numpy()
        density = summarize(events, li, state.token_bytes, winners=winners, sources=sources,
                            sibling_checks=sibling_checks, score_spans=score_spans)
        if split_trace:
            from window_density import split_role_intervals
            density["split_role"] = split_role_intervals(clocks, events, li, shared_final=launch.window_policy == "shared-final")
        if sum(e["posted_tokens"] for e in density["epochs"]) != traffic["prefetch"]:
            raise ValueError("Doorbells disagree with the independent row GET counters")
        proofs["window_density"] = density
    return result


def save_packed(args, identity, inputs, proofs, workers, scratch_existed):
    checked = CALLS * args.batch * 4
    if proofs["calls"] != CALLS or len(proofs["samples"]) != CALLS:
        raise ValueError("Packed profile did not contain ten complete invocations")
    summary = dict(identity=identity, arm=args.arm, correctness="PASS", get_workers=workers,
                   checked_queries=checked, checked_rows=CALLS * args.batch, full_KV_Index_checked_calls=CALLS,
                   serial_oracle=str(args.serial_result.resolve()) if args.serial_result else None,
                   selection_oracle="captured_logical_scores" if args.captured_score_oracle else "archived_strong_serial",
                   **proofs)
    if not args.keep_trace:
        trace = args.output / "path/diagnose" / f"round-{inputs.source_round}/trace.json"
        trace.unlink(missing_ok=True)
        scratch = args.output / "export_only_prof_dir"
        if args.output.resolve() == Path.cwd() and not scratch_existed and scratch.is_dir() and not scratch.is_symlink():
            shutil.rmtree(scratch)
    atomic_json(args.output / "packed_result.json", summary)
    if "window_density" in proofs:
        density = proofs["window_density"]
        windows = density["epochs"]
        tokens = "/".join(str(v["posted_tokens"]) for v in windows)
        blocked = "/".join(str(v["rows_arrived_before_previous_end"]) for v in windows[1:])
        longest = density["longest_inter_post_us"]
        gap = "NA" if longest is None else f"{longest:.2f}"
        first_useful = density["first_useful_post_us"]
        first_text = "NA" if first_useful is None else f"{first_useful:.2f}"
        useful = "/".join(str(w["used_by_final_topk"]) for w in windows)
        concurrent = "/".join(f"{v:.2f}" for v in density["adjacent_epochs_distinct_row_service_overlap_us"])
        sibling = "/".join(str(w.get("sibling_rows_arrived_before_previous_end", "NA")) for w in windows[1:])
        lane = "producer_odd" if "bs20_measured" in proofs else "sibling"
        scored = "/".join(str(w.get(f"{lane}_score_overlaps_previous_service_rows", "NA")) for w in windows[1:])
        detailed = ""
        if all("mean_sibling_exposed_previous_us" in w for w in windows[1:]):
            waits = "/".join(f"{w['mean_sibling_exposed_previous_us']:.2f}" for w in windows[1:])
            key = f"{lane}_mean_score_overlap_previous_service_us"
            scored_time = "/".join(f"{w[key]:.2f}" for w in windows[1:])
            detailed = f" sibling_mean_exposed_wait_us={waits} {lane}_mean_score_span_overlap_us={scored_time}"
        if "split_role" in density:
            roles = density["split_role"]
            row = roles["rows"][roles["last_li3_row"]]
            fmt = lambda values: "/".join(f"{v:.2f}" for v in values)
            if "shared_final" in row:
                final = row["shared_final"]
                print(f"G{args.group} BS{args.batch} FINAL_PAIR_DIAG last_LI3_row={row['row']} "
                      f"V0_V1_final_rank_us={final['v0_rank_us']:.2f}/{final['v1_rank_us']:.2f} "
                      f"rank_overlap_us={final['rank_overlap_us']:.2f} "
                      f"V1_wait_after_own_rank_us={final['v1_join_us']:.2f}")
            print(f"G{args.group} BS{args.batch} SPLIT_ROLE_DIAG last_LI3_row={roles['last_li3_row']} "
                  f"last_window_row={roles['last_window_row']} score3_us={fmt(row['score_us'])} "
                  f"wait_ready3_us={fmt(row['wait_ready_us'])} "
                  f"wait_for_unfinished_score3_us={fmt(row['wait_for_unfinished_score_us'])} "
                  f"service4_us={fmt(row['service_us'])} "
                  f"score3_overlap_service_us={fmt(row['score_overlapped_by_service_us'])} "
                  f"post_window_to_LI3_end_us={row['post_window_to_li3_end_us']:.2f}")
        print(f"G{args.group} BS{args.batch} WINDOW_DIAG posted_tokens={tokens} "
              f"useful_tokens={useful} first_useful_post_us={first_text} "
              f"post_owner_rows_arrived_before_previous_end={blocked} "
              f"sibling_rows_arrived_before_previous_end={sibling} {lane}_score_span_overlaps_previous_service_rows={scored} "
              f"distinct_row_service_overlap_us={concurrent} "
              f"longest_gap_between_posts_us={gap}{detailed}")
    if proofs.get("large_window_policy") == "four-window-carry":
        calls = proofs["traffic"]
        posted = np.mean([s["posted_per_window"] for s in calls], axis=0)
        print(f"CREDIT G{args.group} BS{args.batch} posted_per_window=" + "/".join(f"{n:.1f}" for n in posted)
              + f" final_tokens={np.mean([s['final'] for s in calls]):.1f}"
              + f" max_final_per_q={max(s['max_final_per_q'] for s in calls)}"
              + f" private_final_CQEs={np.mean([s['final_cqes'] for s in calls]):.1f}"
              + f" split_rows={np.mean([s['multiphase_rows'] for s in calls]):.1f}")
    oracle_label = "captured_scores" if args.captured_score_oracle else "strong_serial"
    print(f"CHECK G{args.group} BS{args.batch} {args.arm} TopK_score_vs_{oracle_label}=PASS "
          f"queries={checked}/{checked} exact_ID_sets={proofs['exact_ID_sets']}/{checked} "
          f"KV_and_Index_rows={CALLS * args.batch}/{CALLS * args.batch} get_workers={workers}")
    print(f"TIMING G{args.group} BS{args.batch} {args.arm} graph_calls={CALLS} "
          f"event_total_us={proofs['graph_event_us']:.2f} graph_mean_us={proofs['graph_mean_us']:.2f} "
          f"LI_mean_us={proofs['mean_us']['LI']:.2f} tail_mean_us={proofs['mean_us']['tail']:.2f}")
