# SPDX-License-Identifier: Apache-2.0
"""Checks for Post tail A/B controls and phase stamps."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "bs32_wave_plan"))
from report import load_terminal_manifest, post_phases, post_phase_summary


class PostTailTest(unittest.TestCase):
    def test_ab_manifest_isolates_each_change(self):
        baseline = dict(terminal_mode=1, post_owners=[0] * 32, row_order=list(range(32)))
        balanced = {**baseline, "post_owners": [1] * 32}
        combined = {**balanced, "terminal_mode": 3}
        arms = dict(heavy_first=baseline, heavy_balanced=balanced, heavy_combined=combined)
        comparisons = [["heavy_first", "heavy_balanced"], ["heavy_balanced", "heavy_combined"]]
        with TemporaryDirectory() as root:
            path = Path(root) / "manifest.json"
            path.write_text(json.dumps(dict(arms=arms, comparisons=comparisons)))
            self.assertEqual(load_terminal_manifest(path)[0], arms)
            combined["post_owners"] = baseline["post_owners"]
            path.write_text(json.dumps(dict(arms=arms, comparisons=comparisons)))
            with self.assertRaisesRegex(ValueError, "isolate owner mapping"):
                load_terminal_manifest(path)

    def test_separate_preparation_and_credit_wait(self):
        sender = [100, 110, 120, 130, 200, 240, 250, 0, 0, 135, 145, 150, 185, 189, 0, 0]
        follower = [100, 110, 120, 130, 210, 240, 250, 0, 0, 0, 0, 0, 0, 0, 0, 0]
        stamps = dict(rows=[dict(request=29, round=8, service=3)], raw=[[sender, follower]])
        result = post_phase_summary(stamps, 1)
        self.assertEqual(result["last_post_lane"]["query"], 1)
        self.assertEqual(result["last_sender_post"]["query"], 0)
        self.assertEqual(result["phases"]["Wait in-flight CQ credit"]["p50_us"], 35)
        self.assertEqual(result["phases"]["WQE preparation envelope"]["p50_us"], 10)
        self.assertEqual(result["phases"]["Wait in-flight CQ credit"]["count"], 1)
        sender[12] = 204
        with self.assertRaisesRegex(ValueError, "Invalid Wait in-flight CQ credit stamps"):
            list(post_phases(sender))
        sender[11:13] = [140, 185]
        with self.assertRaisesRegex(ValueError, "Credit wait must follow WQE preparation"):
            list(post_phases(sender))


if __name__ == "__main__":
    unittest.main()
