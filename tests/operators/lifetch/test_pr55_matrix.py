# SPDX-License-Identifier: Apache-2.0
import hashlib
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

    @staticmethod
    def arm(value, provider=None):
        result = dict(correctness="PASS", graph_calls=10, checked_calls=10, measured_replays=1,
                      checked_rows=320, graph_mean_us=value, graph_event_us=[10 * value],
                      graph_samples_us=[value], LI_samples_us=[value/2]*10, tail_samples_us=[value/3]*10,
                      LI_mean_us=value/2, tail_mean_us=value/3)
        if provider is None:
            return dict(result, phase_diagnostic_calls=10)
        return dict(result, serial_get_workers=2, serial_li_version="QuantLightningIndexerV2",
                    metadata_policy="fixed_cohort", li_v2_launches=10, li_v2_provider=str(provider),
                    li_v2_mask=3, actual_key=[130288]*32,
                    li_v2_provider_sha256=hashlib.sha256(provider.read_bytes()).hexdigest())

    def test_rejects_v1_metadata_fallback_bad_graph_or_swapped_library(self):
        with tempfile.TemporaryDirectory() as directory:
            provider = Path(directory) / "libopapi.so"
            provider.write_bytes(b"native-v2")
            serial = self.arm(120, provider)
            matrix.check_arm("serial", serial, 32)
            for field, bad_value in (
                    ("serial_li_version", "QuantLightningIndexer"), ("metadata_policy", "per_call"),
                    ("li_v2_mask", 0), ("actual_key", [130288]),
                    ("li_v2_launches", 1), ("serial_get_workers", 1), ("graph_event_us", [120] * 10),
                    ("graph_event_us", [120]), ("li_v2_provider", "libopapi.so"),
                    ("li_v2_provider_sha256", "a" * 64), ("li_v2_provider_sha256", "xyz")):
                with self.subTest(field=field, bad_value=bad_value), self.assertRaises(ValueError):
                    matrix.check_arm("serial", dict(serial, **{field: bad_value}), 32)
            provider.write_bytes(b"replaced")
            with self.assertRaisesRegex(ValueError, "provider changed"):
                matrix.check_arm("serial", serial, 32)

    def test_checkpoint_requires_correct_order_protocol_and_v2_provider(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "libopapi.so"
            provider.write_bytes(b"native-v2")
            pair = root / "pair.json"
            identity = dict(batch=32, block=2, merge=matrix.MERGE, actual_key=[130288]*32)
            record = dict(protocol=matrix.PROTOCOL, identity=identity, order=["fused", "serial"],
                          arms={"serial": self.arm(120, provider), "fused": self.arm(80)})
            matrix.atomic_json(pair, record)
            self.assertEqual(matrix.checked_block(pair, identity), record)
            for change in (dict(order=["serial", "fused"]), dict(protocol="pr55-v2-real-q4-paired-ten-v1")):
                matrix.atomic_json(pair, dict(record, **change))
                with self.assertRaises(ValueError):
                    matrix.checked_block(pair, identity)
            record["arms"]["serial"]["actual_key"][0] -= 1
            matrix.atomic_json(pair, record)
            with self.assertRaisesRegex(ValueError, "key lengths"):
                matrix.checked_block(pair, identity)
            record["arms"]["serial"].pop("serial_li_version")
            matrix.atomic_json(pair, record)
            with self.assertRaises(ValueError):
                matrix.checked_block(pair, identity)

    def test_complete_matrix_uses_cohort_counts_and_single_placement(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            provider = root / "libopapi.so"
            provider.write_bytes(b"native-v2")
            for group in matrix.GROUPS:
                for batch in matrix.BATCHES:
                    cohorts = matrix.cohort_count(batch)
                    records = [{"arms": {"serial": self.arm(100, provider), "fused": self.arm(80)}}] * (2 * cohorts)
                    item = dict(merge=matrix.MERGE, protocol=matrix.PROTOCOL, group=group, batch=batch,
                                host="b20", card=0, boot_id="a", library_sha256="x", correctness="PASS",
                                cohorts=cohorts, paired_blocks=2*cohorts, execution="COMPLETED",
                                measured_calls_per_arm=20*cohorts, **matrix.summarize(records))
                    path = root / f"g{group}/bs{batch}/case.json"
                    matrix.atomic_json(path, item)
            self.assertEqual(matrix.report(root), 45)
            doc = (root/"summary.md").read_text()
            self.assertIn("45/45", doc)
            self.assertEqual(doc.count("+20.00%"), 45)
            self.assertNotIn("待完成", doc)
            matrix.atomic_json(path, dict(item, card=7))
            with self.assertRaisesRegex(ValueError, "Mixed"):
                matrix.report(root)

    def test_report_preserves_missing_cells_and_real_percent(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.assertEqual(matrix.report(root), 0)
            provider = root / "libopapi.so"
            provider.write_bytes(b"native-v2")
            records = [{"arms": {"serial": self.arm(120, provider), "fused": self.arm(80)}},
                       {"arms": {"serial": self.arm(80, provider), "fused": self.arm(70)}}]
            for r in records:
                for a, result in r["arms"].items():
                    matrix.check_arm(a, result, 32)
            item = dict(merge=matrix.MERGE, protocol=matrix.PROTOCOL, group=7, batch=32,
                        host="b24", card=4, boot_id="a", library_sha256="x", correctness="PASS",
                        cohorts=1, paired_blocks=2, execution="COMPLETED", measured_calls_per_arm=20,
                        **matrix.summarize(records))
            matrix.atomic_json(root/"g7/bs32/case.json", item)
            self.assertEqual(matrix.report(root), 1)
            doc = (root/"summary.md").read_text()
            self.assertEqual(doc.count("待完成"), 44)
            self.assertIn("100.00 / 100.00 | 75.00 / 75.00", doc)
            self.assertIn("+25.00%", doc)
            self.assertEqual(doc.count("| G"), 45)
            self.assertIn("QuantLightningIndexerV2", doc)
            self.assertIn("整图不含 Metadata 生成时间", doc)
            self.assertEqual(item["li_v2_launches"], 20)
            self.assertEqual(item["saved_us"]["LI_mean_us"], 12.5)
            matrix.atomic_json(root/"g2/bs32/case.json", dict(item, group=2, li_v2_provider_sha256="a"*64))
            with self.assertRaisesRegex(ValueError, "Mixed"):
                matrix.report(root)
            matrix.atomic_json(root/"g2/bs32/case.json", dict(item, group=2, li_v2_launches=10))
            with self.assertRaisesRegex(ValueError, "incomplete"):
                matrix.report(root)
            records[1]["arms"]["serial"]["li_v2_provider_sha256"] = "b" * 64
            with self.assertRaisesRegex(ValueError, "Mixed LI-v2"):
                matrix.summarize(records)
            with self.assertRaises(ValueError):
                matrix.check_arm("fused", dict(records[0]["arms"]["fused"], checked_calls=1), 32)


if __name__ == "__main__":
    unittest.main()
