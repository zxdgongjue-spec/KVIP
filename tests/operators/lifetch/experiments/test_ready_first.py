# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for scheduling trace contracts and CLI."""
import contextlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "support")]
from convert_lifetchv2_post_group_trace import load_trace
from v2_bench import v2_timeline
from workloads import configuration


def make_trace(orders):
    trace = [None] * sum(map(len, orders))
    for ids in orders:
        for i, row in enumerate(ids):
            t = 100 + 50 * i
            trace[row] = [
                [50, t, t + 5, t + 10, t + 20, 2000, 2010 + i * 5,
                 20, 50, 0, 0, 0, 0, t + 15, i + 1, 0]
                for _ in range(4)]
    return trace


def timeline(trace, bpr=6, groups=2, policy="ready-first"):
    return v2_timeline(trace, [[16384] * 4] * len(trace), [5] * len(trace),
                       bpr, groups, policy)


class TestReadyFirst(unittest.TestCase):
    def test_promoted_and_partial_round(self):
        order = [[4, 0, 2, 8, 6], [1, 3, 5, 7]]
        result = timeline(make_trace(order))
        self.assertEqual(len(result["ready_first_promotions"]), 2)
        self.assertEqual(result["rows"][0]["previous_request"], 5)
        self.assertEqual(result["rows"][0]["queue_by_q"], [70] * 4)
        self.assertEqual(result["rows"][4]["previous_request"], None)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.json"
            path.write_text(json.dumps(result))
            rows, actual, _ = load_trace(path, 2, 6)
            self.assertEqual(actual, order)
            self.assertEqual(rows[0][2:6], [30] * 4)

    def test_corrupt_or_unexpected_order(self):
        for order in [[0, 4, 2, 6, 8], [6, 0, 2, 4, 8], [8, 0, 2, 4, 6]]:
            with self.assertRaises(ValueError):
                timeline(make_trace([order, [1, 3, 5, 7, 9]]),
                         bpr=10 if order[0] == 8 else 6)
        for tag in [0, 1, 99]:
            raw = make_trace([[0, 2], [1, 3]])
            for lane in raw[2]:
                lane[14] = tag
            with self.assertRaises(ValueError):
                timeline(raw)
        raw = make_trace([[0, 2], [1, 3]])
        raw[0][1][14] = 2
        with self.assertRaises(ValueError):
            timeline(raw)

    def test_legal_lane_overlap(self):
        raw = make_trace([[0, 2], [1, 3]])
        raw[0][3][4] = 152
        raw[2][3][1] = 153
        for policy in ("rr", "ready-first"):
            row = timeline(raw, policy=policy)["rows"][2]
            self.assertEqual(row["prior_post_overlap"], 2)
            self.assertEqual(row["dispatch_by_q"], [30, 30, 30, 1])
        raw[2][3][1] = 151
        with self.assertRaises(ValueError):
            timeline(raw)

    def test_cli(self):
        for mode in ("bench", "diagnose"):
            base = [mode, "--operator", "lifetchv2", "--batches", "32", "--batch-per-round", "32"]
            self.assertEqual(configuration(base).post_group_policy, "rr")
            flag = ["--post-group-policy", "ready-first"]
            self.assertEqual(configuration(base + flag).post_group_policy, "ready-first")
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                configuration(base + flag + ["--prefetch-tokens", "512"])


if __name__ == "__main__":
    unittest.main()
