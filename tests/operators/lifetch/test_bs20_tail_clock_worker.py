# SPDX-License-Identifier: Apache-2.0
"""A conflicting hot slot excludes one Q even when its four windows remain unchanged."""
import unittest
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
import bs20_tail_clock_worker as worker


class WorkerChecks(unittest.TestCase):
    def test_query_digests_track_order_and_destination(self):
        jobs = {f"r{r}_q{q}": np.empty((0, 5), dtype="<i4") for r in range(20) for q in range(4)}
        jobs["r11_q2"] = np.asarray([[33, 4, 7, 26, 11], [34, 6, 8, 27, 12]], dtype="<i4")
        original = worker.fingerprints(jobs)
        self.assertEqual(len(original), 20)
        self.assertEqual(sum(len(r) for r in original), 80)
        jobs["r11_q2"][:,4] += 1
        changed = worker.fingerprints(jobs)
        self.assertEqual(original[11][2]["ordered_source_sha256"], changed[11][2]["ordered_source_sha256"])
        self.assertNotEqual(original[11][2]["ordered_source_slot_sha256"], changed[11][2]["ordered_source_slot_sha256"])
        jobs["r11_q2"] = jobs["r11_q2"][::-1]
        self.assertNotEqual(original[11][2]["ordered_source_sha256"], worker.fingerprints(jobs)[11][2]["ordered_source_sha256"])

    def test_source_and_window_scope_must_match(self):
        identity = dict(host="host", physical_npu=0, native="same", donor_rows=[2,6,10,14])
        fixed = dict(identity=identity, correctness="PASS", calls=10, bs20_guarded=False,
                     bs20_arm="fixed", bs20_window_sha256="W")
        data = dict(fixed, bs20_guarded=True, bs20_arm="rolling",
                    full_KV_Index_checked_calls=10, bs20_measured=[{} for _ in range(10)],
                    graph_protocol={"calls_per_graph": 10},
                    bs20_direct_control={"ordered_prefetch_match":True, "ordered_match":False})
        worker.archive_check(data, fixed, "rolling", "W")
        with self.assertRaises(ValueError):
            worker.archive_check(dict(data, identity=dict(identity, physical_npu=3)), fixed, "rolling", "W")
        with self.assertRaises(ValueError):
            worker.archive_check(dict(data, bs20_window_sha256="X"), fixed, "rolling", "W")
        with self.assertRaises(ValueError):
            worker.archive_check(dict(data, bs20_direct_control={"ordered_prefetch_match":False}), fixed, "rolling", "W")


if __name__ == "__main__":
    unittest.main()
