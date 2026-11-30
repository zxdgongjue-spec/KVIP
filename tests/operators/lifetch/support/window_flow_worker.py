# SPDX-License-Identifier: Apache-2.0
"""One ten-call G7 BS32 graph per image, with runtime-selectable quota and per-window CQ policy."""
from contextlib import ExitStack
from pathlib import Path
import numpy as np

from bs20_stage_candidate import attach, expected_table, read_schedule
from fixed_q4_packed_timing import _profile_result
from fixed_q4_packed_worker import FrozenPackedRound
from four_rank_accept_worker import device_journal
from four_rank_controlled import clear_evidence, controlled_build, extend_state, validate_bound_addresses, window_inputs
from last_window_gate_worker import OfficialGraph, descriptor, first_private_sample, relative_offsets
from performance import profile_graph_batch
from window_flow_budget import ROW_BUDGETS, budget_evidence, set_row_budget
from window_flow_cq import receipts, set_mode
from window_flow_report import CAP, CQ_ARM, ORDER


def required_controls(blocks):
    budgets = []
    for budget in ROW_BUDGETS:
        off, on = ("full", "cq") if budget == 1024 else ("cap", "cap_cq")
        changed = any(b["arms"][off]["work"] != b["arms"][on]["work"] for b in blocks)
        treated = any(any(c["early_cqes_by_window"]) for b in blocks for c in b["arms"][on]["cq"])
        if changed and treated:
            budgets.append(budget)
    return budgets


def activate_reference(state, ref):
    ids, counts, private, offsets = ref
    _, fixed, _, sizes, _, _ = state.frozen_binding
    fixed.copy_(state.torch.from_numpy(ids))
    sizes.copy_(state.torch.from_numpy(counts))
    table = expected_table(private, batch=state.batch)
    table[:, :, 1] = offsets
    state._bs20_stage_guard.copy_(state.torch.from_numpy(table))


class FlowReplay:
    build_options = {"window_flow": True}
    budget_by_arm = CAP
    records_key = "cq"

    def __init__(self, ex, torch, states, sequence, config, directory, oracle, timed):
        from large_two_cold import MATRIX_SYMBOL, build

        self.ex, self.torch, self.states = ex, torch, states
        self.inputs, self.config, self.directory = sequence.inputs, config, Path(directory)
        self.timed, self.build, self.li_symbol = timed, build, MATRIX_SYMBOL
        self.stream = torch.npu.current_stream(states[0].device)
        self.frozen = FrozenPackedRound(states, self.inputs, oracle, True)
        self.mhz = states[0].forward.calibrate_counter_mhz()
        self.tables, self.journals, self.captured = {}, {}, {}
        self.reference_address_checks = {}
        self.images = {}
        self.pending = False

    def setup(self, guarded):
        from large_matrix_worker import sha256

        args = self.states[0].large_window_build_args
        launch = controlled_build(self.build, ordered=guarded, **self.build_options)(*args)
        if not launch.matrix_li or not launch.window_flow:
            raise ValueError("Missing actual four-window LI")
        for state in self.states:
            state.large_window_launch = launch
            if not guarded:
                extend_state(state, np.full((32,4,256), -1, dtype=np.int32), np.zeros((32,4), dtype=np.int32))
        # Same tail binary; natural reservation uses the unmodified real allocator.
        zeros = [np.zeros((32,4), dtype=np.int32) for _ in self.states] if guarded else None
        self.tail_symbol, _ = attach(self.states, self.timed, "fine_order", final_counts=zeros, ready_prefix=True)
        tail = sha256(self.states[0]._bs20_stage_libraries[-1]._name)
        if self.images and tail != self.images["natural"]["tail"]:
            raise ValueError("The tail binary changed between the natural and controlled experiments")
        self.images["guarded" if guarded else "natural"] = dict(li=sha256(launch.matrix_library), tail=tail)

    def configure(self, label, guarded):
        budget = self.budget_by_arm[label]
        set_row_budget(self.states, budget)
        if guarded:
            for state, ref in zip(self.states, self.tables[budget], strict=True):
                activate_reference(state, ref)

    def set_control(self, state, label):
        set_mode(state, label in CQ_ARM)

    def window_record(self, state, windows, label, per_q, stamps, first):
        record = receipts(state, windows)
        if record["enabled"] != (label in CQ_ARM):
            raise ValueError("Device window retirement mode mismatch")
        return record

    def restore(self, label, guarded):
        for state in self.states:
            self.frozen.reset(state)
            clear_evidence(state)
            if guarded:
                state._bs20_stage_guard[:, :, 2:].zero_()
            state._bs32_first_private_tick.zero_()
            # clear_evidence also zeroed the device control word.
            self.set_control(state, label)
        self.stream.synchronize()
        # Journal positions refer to the input layout. Index update swaps their
        # addresses during the graph. Check the bound table on its next normal
        # restore, after collecting all post-call evidence and before replay.
        for budget, journals in self.journals.items():
            if budget in self.reference_address_checks:
                continue
            for ordinal, (state, journal) in enumerate(zip(self.states, journals, strict=True)):
                try:
                    validate_bound_addresses(state, journal)
                except ValueError as error:
                    raise ValueError(f"Restored source check failed for budget {budget}, "
                                     f"call {ordinal + 1}: {error}") from error
            self.reference_address_checks[budget] = len(journals)

    def finish(self):
        self.stream.synchronize()
        for state in self.states:
            state.check_completion()
        self.pending = False

    def read_arm(self, label, guarded, remember):
        budget = self.budget_by_arm[label]
        self.frozen.traffic.clear()
        records, traffic, work, private = [], [], [], []
        clipped = changed = 0
        if remember:
            self.tables[budget], self.journals[budget] = [], []
        for n, state in enumerate(self.states):
            self.frozen.validate(state, self.inputs, n)
            t = self.frozen.traffic[-1]
            windows = np.asarray(t["row_window_prefetch"])
            per_q = np.asarray(t["row_query_final"])
            rows = windows.sum(axis=1)
            if windows.shape != (32,4) or per_q.shape != (32,4) or (rows > budget).any():
                raise ValueError(f"Invalid windows/queue counts or budget in {label} call {n}")
            journal = device_journal(state, self.inputs, state.pages, t)
            stamps = state.forward.terminal.times.cpu().numpy()
            current = descriptor(state, t, journal)
            if remember:
                ids, counts = window_inputs(journal, state.batch, state.history)
                self.tables[budget].append((ids, counts, per_q, relative_offsets(t, stamps[:, :, 22])))
                self.journals[budget].append(journal)
            if guarded:
                proof = budget_evidence(self.journals[budget][n], journal, windows,
                    state.frozen_binding[2].cpu().numpy(), state.frozen_binding[4][:, :, 0].cpu().numpy(), budget)
                if (not proof["ordered_match"] or state._bs20_stage_guard[:, :, 2].any().item()
                        or current != self.captured[str(budget)][n]):
                    raise ValueError(f"Changed guarded GET/Index/queue/schedule, {label}, ordinal {n}: {proof}")
                clipped += proof["clipped_windows"]
                changed += proof["clipped_natural_subset_changes"]
            work.append(current)
            traffic.append(dict(windows=windows.sum(axis=0).tolist(), final=int(per_q.sum()),
                                peak_row=int(rows.max()), saturated_rows=int((rows == budget).sum())))
            first = state._bs32_first_private_tick[:, :, 0].cpu().numpy()
            private.append(first_private_sample(stamps, first, per_q, read_schedule(state, "fine_order"), self.mhz))
            records.append(self.window_record(state, windows, label, per_q, stamps, first))
        if remember:
            self.captured[str(budget)] = work
        return {self.records_key: records, "work": work, "traffic": traffic, "private_first": private,
                "queries": 1280, "rows": 320, "correctness": "PASS", "clipped_windows": clipped,
                "clipped_natural_subset_changes": changed}

    def blocks(self, budgets, guarded):
        if not budgets:
            return []
        order = [label for label in ORDER if CAP[label] in budgets]
        return self.run_orders([order, order[::-1]], guarded, reference_arms=set(order) - CQ_ARM,
                               warmup=self.config.warmup)

    def run_orders(self, orders, guarded, *, reference_arms, warmup, reference_only=False):
        image = "controlled" if guarded else "natural"
        self.setup(guarded)
        order = orders[0]
        self.configure(order[0], guarded)
        self.restore(order[0], guarded)
        graph = self.torch.npu.NPUGraph()
        capture = self.torch.npu.Stream()
        results = []
        try:
            self.pending = True
            with ExitStack() as scope:
                scope.enter_context(self.states[0].lease.capture_scope())
                scope.enter_context(self.torch.npu.stream(capture))
                with self.torch.npu.graph(graph, stream=capture):
                    for state in self.states:
                        state.forward()
            capture.synchronize()
            self.pending = False
            if hasattr(self.states[0].lease, "retain_graph"):
                self.states[0].lease.retain_graph(graph)
            for idx, labels in enumerate(orders, 1):
                block = dict(order=labels, arms={})
                for label in labels:
                    self.configure(label, guarded)
                    for _ in range(warmup):
                        self.restore(label, guarded)
                        self.pending = True
                        graph.replay()
                        self.finish()
                    self.restore(label, guarded)
                    if reference_only:
                        self.pending = True
                        graph.replay()
                        self.finish()
                        self.read_arm(label, guarded, remember=True)
                        print(f"G7 BS32 original {label} registered ten-call work lists", flush=True)
                        continue
                    official = OfficialGraph(graph)
                    self.pending = True
                    try:
                        m = profile_graph_batch(self.torch, official, calls=10, stream=self.stream,
                            transport="urma", folder=self.directory / image / f"block{idx}" / label,
                            result_parser=lambda events, scope, elapsed: _profile_result(events, scope, elapsed,
                                fused=True, batch=32, calls=10, expected_li23=self.li_symbol, expected_tail=self.tail_symbol))
                    except BaseException:
                        if official.retired:
                            self.finish()
                        elif not official.submitted:
                            self.pending = False
                        raise
                    self.finish()
                    if (official.submitted, official.retired) != (1, 1):
                        raise ValueError("Expected one retired graph with ten invocations")
                    values = self.read_arm(label, guarded, not guarded and idx == 1 and label in reference_arms)
                    metrics = dict(**m["packed"], **values, protocol=dict(submissions=1, calls=10))
                    block["arms"][label] = metrics
                    print(f"G7 BS32 {image} block={idx} {label} complete graph_mean_us={metrics['graph_mean_us']:.2f}", flush=True)
                results.append(block)
            if not guarded and self.journals.keys() != self.reference_address_checks.keys():
                self.restore(order[0], guarded)
            return results
        except BaseException as error:
            if self.pending:
                self.ex.NativeFetchSession.quarantine("window_flow_completion_uncertain", error)
            raise
        finally:
            if not self.pending:
                graph.reset()


def measure(ex, proofs, oracle, torch, states, sequence, config, directory, *, timed):
    if (len(states) != 10 or len(set(map(id, states))) != 10 or config.warmup != 4
            or any(s.batch != 32 or s.lease is not states[0].lease for s in states)):
        raise ValueError("Expected ten independent BS32 graph states on one lease")
    replay = FlowReplay(ex, torch, states, sequence, config, directory, oracle, timed)
    natural = replay.blocks(ROW_BUDGETS, False)
    budgets = required_controls(natural)
    if replay.reference_address_checks != {budget: len(states) for budget in ROW_BUDGETS}:
        raise ValueError("Missing restored input-address checks for a four-window budget")
    guarded = replay.blocks(budgets, True)
    proofs.update(natural_blocks=natural, flow_blocks=guarded, guard_budgets=budgets,
                  captured_work=replay.captured, images=replay.images,
                  restored_address_checks=replay.reference_address_checks)
    return dict(correctness="PASS", failures=[])
