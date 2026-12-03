# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
import pr55_matrix as matrix
from workloads import ReplayPagePlan, ReplayRound


class MatrixTest(unittest.TestCase):
    def test_small_cohorts_cover_entire_capture_once(self):
        for batch in matrix.BATCHES[:5]:
            cohorts = [matrix.donor_rows(batch, c) for c in range(matrix.cohort_count(batch))]
            self.assertEqual(sorted(x for rows in cohorts for x in rows), list(range(16)))
            self.assertTrue(all(len(rows) == batch for rows in cohorts))
        self.assertEqual(matrix.donor_rows(4, 2), [2, 6, 10, 14])

    def test_large_donors_match_published_phase_zero(self):
        for batch, extra in ((20,[0,4,8,12]), (24,list(range(0,16,2))),
                             (28,[0,1,2,4,5,6,8,9,10,12,13,14]), (32,list(range(16)))):
            self.assertEqual(matrix.donor_rows(batch, 0), list(range(16)) + extra)
            with self.assertRaises(ValueError):
                matrix.donor_rows(batch, 1)

    def test_expansion_private_banks_shared_aliases_and_digest(self):
        donor_array = np.arange(16, dtype=np.int32).reshape(16, 1)
        values = {name: donor_array for name in ReplayRound.__dataclass_fields__}
        values.update(source_round=1, scheduler_round=812, identities=tuple((0,i) for i in range(16)),
                      geometry={"batch": 16, "history": 128}, page_keys=(((0, 0),),) * 16,
                      source_paths=("capture",))
        original = ReplayRound(**values)
        donors = matrix.donor_rows(20, 0)
        result = matrix.expand(original, donors)
        self.assertEqual(result.query[:,0].tolist(), donors)
        self.assertEqual(len(set(result.identities)), 20)
        pages = ReplayPagePlan((result,))
        self.assertEqual(pages.page_count, 2)
        self.assertEqual(pages.page_indices[:,0].tolist(), [0]*16 + [1]*4)
        first = matrix.fingerprint(result, pages, donors)
        result.query[1] = 9
        self.assertNotEqual(first, matrix.fingerprint(result, pages, donors))

    def test_read_reindexed_or_original_source_ignores_scheduler_number(self):
        for group, size, expected in ((10,1,1), (10,51,51), (2,2,2)):
            with self.subTest(group=group, size=size), tempfile.TemporaryDirectory() as directory:
                trace = Path(directory)
                (trace / "dp0").mkdir()
                (trace / "dp0/series.json").write_text(json.dumps({"rounds": [{}] * size}))
                with patch.object(matrix, "ReplaySequence", side_effect=RuntimeError("selected")) as sequence:
                    with self.assertRaisesRegex(RuntimeError, "selected"):
                        matrix.read_trace(trace, group)
                    sequence.assert_called_once_with(trace, group, (expected, expected))

    def test_selected_cold_counts_shared_q_and_hot_and_abc(self):
        from types import SimpleNamespace
        raw = SimpleNamespace(manifest={"geometry": {"resident": 2}}, arrays={
            "post.topk": np.array([[[0,1],[1,2],[2,3],[3,4]]]),
            "pre.logical_ids": np.array([[4,3,2,1,0]]),
            "pre.hot_valid": np.array([[1,0]]),
            "pre.tail_bounds": np.array([[1,3]])})
        self.assertEqual(matrix.selected_cold_count(raw), (5,2))

    def test_report_preserves_missing_cells_and_real_percent(self):
        def arm(value, is_serial=False):
            return dict(correctness="PASS", graph_calls=10, checked_calls=10, measured_replays=1,
                        checked_rows=320, serial_get_workers=2 if is_serial else None, graph_mean_us=value,
                        graph_samples_us=[value], LI_samples_us=[value/2]*10, tail_samples_us=[value/3]*10,
                        LI_mean_us=value/2, tail_mean_us=value/3)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(matrix.report(root), 0)
            records = [{"arms": {"serial": arm(120, True), "fused": arm(80)}},
                       {"arms": {"serial": arm(80, True), "fused": arm(70)}}]
            for r in records:
                for a, result in r["arms"].items():
                    matrix.check_arm(a, result, 32)
            item = dict(merge=matrix.MERGE, protocol=matrix.PROTOCOL, group=7, batch=32,
                        host="b24", card=4, boot_id="a", library_sha256="x", correctness="PASS",
                        execution="COMPLETED", measured_calls_per_arm=20, **matrix.summarize(records))
            matrix.atomic_json(root/"g7/bs32/case.json", item)
            self.assertEqual(matrix.report(root), 1)
            doc = (root/"summary.md").read_text()
            self.assertEqual(doc.count("待完成"), 44)
            self.assertIn("100.00 / 100.00 | 75.00 / 75.00", doc)
            self.assertIn("+25.00%", doc)
            self.assertEqual(doc.count("| G"), 45)
            with self.assertRaises(ValueError):
                matrix.check_arm("fused", dict(records[0]["arms"]["fused"], checked_calls=1), 32)


if __name__ == "__main__":
    unittest.main()
