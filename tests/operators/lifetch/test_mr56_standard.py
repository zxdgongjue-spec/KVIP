# SPDX-License-Identifier: Apache-2.0
"""Check the documented standard BS32 comparison and incremental trace export."""

from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "bs32_wave_plan"))
from report import export_msprof_arm, load_terminal_manifest, main
from standard_trial_plan import manifest


def write_report(root, arm, plan):
    miss = plan["fixture_miss_percent"]
    case = root / arm / f"run/cases/diagnose/miss{miss:g}/case-b32"
    case.mkdir(parents=True)
    owners = plan["post_owners"]
    report = dict(execution="COMPLETED", correctness="PASS", v2_output_reference="PASS",
                  wave_plan_enabled=owners is not None, wave_score_aics=plan["score_aics"],
                  post_aiv_count=plan["post_aivs"], post_owners=owners,
                  row_order=plan["row_order"], terminal_mode=0,
                  batch=32, history=131072, resident=16384, miss_percent=miss,
                  batch_per_round=plan["batch_per_round"], row_miss_percent=[miss] * 32,
                  fixture_sha256="fixture", v2_score_keys_sha256="score", topk_set_sha256="topk",
                  v2_get_token_sha256="get", v2_misses=[0] * 32,
                  timing=dict(prototype_with_update=dict(samples_us=[640., 642.], p50_us=641.)))
    (case / "report.json").write_text(json.dumps(report))
    rows, raw = [], []
    for i in range(32):
        start = 100 * i
        group = owners[i] if owners else i % 4
        rows.append(dict(request=i + 1, round=i // plan["batch_per_round"] + 1, service=group + 1,
                         misses=0, ready_at=start + 5, start_at=start + 10, queue=0, dispatch=5,
                         published_at=start + 20))
        raw.append([[start + stamp for stamp in (6, 11, 14, 16, 21, 24, 26, 1)] +
                    [start + 6, 0, 0, 0, 0, 0, 0, 0]] * 4)
    trace = dict(rows=rows, raw=raw, last_post=3120, cq_tail=3, commit_tail=2, last_commit=3125,
                 score_producers=[dict(request=1, aiv=0, start_at=0, published_at=5)])
    (case / "v2_timeline.json").write_text(json.dumps(trace))
    (case / "v2_core_timeline.html").write_text("<html></html>")
    return case / "report.json"


class StandardTrialTest(unittest.TestCase):
    def test_standard_fixture_is_immutable(self):
        plan = manifest()
        self.assertEqual([p["batch_per_round"] for p in plan["arms"].values()], [8, 4, 4])
        self.assertEqual([p["post_aivs"] for p in plan["arms"].values()], [16, 16, 28])
        for arm in plan["arms"].values():
            self.assertIsNone(arm["row_misses"])
            self.assertEqual(arm["fixture_miss_percent"], 5)
            self.assertEqual(arm["row_order"], list(range(32)))
        with TemporaryDirectory() as directory:
            path = Path(directory) / "terminal_ab_plans.json"
            plan["arms"]["main"]["batch_per_round"] = 4
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "Expected documented P8/16"):
                load_terminal_manifest(path)

    def test_uniform_override_is_shared_across_arms(self):
        plan = manifest(10)
        with TemporaryDirectory() as directory:
            path = Path(directory) / "terminal_ab_plans.json"
            path.write_text(json.dumps(plan))
            arms, _ = load_terminal_manifest(path)
            self.assertEqual({arm["fixture_miss_percent"] for arm in arms.values()}, {10})
            plan["arms"]["standard_w8"]["fixture_miss_percent"] = 5
            path.write_text(json.dumps(plan))
            with self.assertRaisesRegex(ValueError, "same uniform miss rate"):
                load_terminal_manifest(path)
        for invalid in (float("nan"), -1, 101):
            with self.assertRaisesRegex(ValueError, "uniform miss percentage"):
                manifest(invalid)

    def test_business_report_checks_workload_across_tilings_before_msprof(self):
        with TemporaryDirectory() as directory, redirect_stdout(StringIO()):
            root = Path(directory)
            plan = manifest(10)
            (root / "terminal_ab_plans.json").write_text(json.dumps(plan))
            (root / "msprof_arms.txt").write_text("main\nstandard_p4\nstandard_w8\n")
            paths = {arm: write_report(root, arm, decision) for arm, decision in plan["arms"].items()}
            self.assertEqual(main(root, require_trace=True, business_only=True), 0)
            output = json.loads((root / "summary.json").read_text())
            self.assertEqual(output["arms"]["main"]["batch_per_round"], 8)
            self.assertEqual(output["arms"]["standard_w8"]["miss_percent"], 10)
            self.assertTrue(output["comparisons"]["main_vs_standard_p4"]["workload_match"])
            self.assertTrue(output["comparisons"]["main_vs_standard_w8"]["workload_match"])
            self.assertNotIn("hardware_profiles", output)

            path = paths["standard_w8"]
            data = json.loads(path.read_text())
            data["v2_get_token_sha256"] = "different request tokens"
            path.write_text(json.dumps(data))
            self.assertEqual(main(root, require_trace=True, business_only=True), 1)
            output = json.loads((root / "summary.json").read_text())
            self.assertEqual(output["comparisons"]["main_vs_standard_w8"]["mismatches"],
                             ["v2_get_token_sha256"])

    def test_incremental_capture_error_is_preserved_per_arm(self):
        with TemporaryDirectory() as directory, redirect_stderr(StringIO()):
            root = Path(directory)
            plan = manifest()
            (root / "terminal_ab_plans.json").write_text(json.dumps(plan))
            (root / "msprof_arms.txt").write_text("main\nstandard_w8\n")
            write_report(root, "main", plan["arms"]["main"])
            (root / "main/msprof_capture_error.txt").write_text("Mock capture failed")
            self.assertEqual(export_msprof_arm(root, root, "main"), 1)
            status = json.loads((root / "main/msprof_export.json").read_text())
            self.assertEqual(status["error"], "Mock capture failed")
            self.assertFalse((root / "standard_w8/msprof_export.json").exists())


if __name__ == "__main__":
    unittest.main()
