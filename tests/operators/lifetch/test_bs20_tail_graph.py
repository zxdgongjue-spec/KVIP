# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_tail_graph import CALLS, WARMUPS, check_state_order, replay
from bs20_tail_graph_report import matched_first


def states_for_test():
    lease = Mock()
    lease.capture_scope.return_value = nullcontext()
    launch = SimpleNamespace(source_fingerprint="normal-li", bs20_arm="fixed")
    return [
        SimpleNamespace(
            roster_index=k, bs20_phase=k, lease=lease, device="fake",
            large_window_launch=launch, bs20_reference={}, forward=Mock(set_diagnostics=Mock()),
            check_completion=Mock(),
        )
        for k in range(CALLS)
    ]


class PackedClockTest(unittest.TestCase):
    def test_independent_bindings_and_one_capture(self):
        states = states_for_test()
        check_state_order(states, list(range(CALLS)), "normal-li", "fixed")
        npu = Mock()
        npu.graph.return_value = nullcontext()
        npu.stream.return_value = nullcontext()
        graph = npu.NPUGraph.return_value
        library = object()
        bound = []

        def attach(state, repo, previous):
            self.assertIs(previous, library if bound else None)
            state._terminal_probe = (Mock(data_ptr=Mock(return_value=1000 + state.roster_index)),)
            bound.append(state.roster_index)
            return library

        probe = Mock(attach_probe=Mock(side_effect=attach))
        counters = Counter()
        reset = lambda state: counters.update([state.roster_index])
        states[0].forward.calibrate_counter_mhz.return_value = 1000.0
        self.assertEqual(replay(SimpleNamespace(npu=npu), states, reset, probe, Path("."), Mock()), 1000.0)
        self.assertEqual(bound, list(range(CALLS)))
        npu.NPUGraph.assert_called_once()
        npu.graph.assert_called_once()
        self.assertEqual(graph.replay.call_count, WARMUPS + 1)
        self.assertEqual(list(counters.values()), [WARMUPS + 3] * CALLS)
        self.assertEqual(probe.restore_probe.call_count, CALLS)
        for state in states:
            self.assertEqual(state.forward.call_count, 2)
            self.assertEqual(state.check_completion.call_count, WARMUPS + 2)
            self.assertEqual(state._terminal_probe[0].zero_.call_count, WARMUPS + 1)

    def test_rejects_changed_state_order_and_duplicate(self):
        states = states_for_test()
        phases = list(range(CALLS))
        with self.assertRaisesRegex(ValueError, "State 0"):
            check_state_order(states[::-1], phases, "normal-li", "fixed")
        states[-1] = states[0]
        with self.assertRaisesRegex(ValueError, "distinct"):
            check_state_order(states, phases, "normal-li", "fixed")

    def test_first_batch_rejects_changed_slot_and_successor(self):
        def call(delta, slot, predecessor):
            batch = dict(post_begin=12, post_end=14, drain_begin=16, drain_end=21+delta, prefix_end=4)
            return dict(
                tail=dict(clock_mhz=1, decoded=dict(
                    origin=10, qs=[dict(row=0, query=1, own=4, batches=[batch])],
                    team_assignments=[dict(row=0, predecessor=predecessor)])),
                final_q_fingerprints=[[dict(count=4, ordered_source_slot_sha256=slot)]],
            )
        first = call(0, "same", None)
        self.assertEqual(matched_first(first, call(2, "same", None))["1"]["metrics"]["poll_to_CQ_us"][
            "rolling_minus_fixed_paired_P50"], 2)
        self.assertEqual(matched_first(first, call(2, "different", None)), {})
        self.assertEqual(matched_first(first, call(2, "same", 1)), {})


if __name__ == "__main__":
    unittest.main()
