# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_stage_intervals import STAGES, inspect_pair, phase_report, union_ticks


def example():
    stamps = np.zeros((20,4,32), dtype=np.int64)
    counts = np.ones((20,4), dtype=np.int32)
    # Within each stage two distinct Q cores start A early, the other two start B early.
    for phase_i, (start,end) in enumerate(STAGES.values()):
        for role, row in enumerate((12,19)):
            for q in range(4):
                tick = 100 + 100*phase_i + 20*((q//2) ^ role)
                stamps[row,q,start], stamps[row,q,end] = tick, tick+15
    stamps[[12,19],:,10] = 500
    # The shared SIMD calls run on both rows, then each row prepares its WQEs.
    stamps[[12,19],:,3] = 200
    stamps[[12,19],:,14] = 235
    for row in (12,19):
        stamps[row,:,18] = 5 if row == 12 else 1
        stamps[row,:,25] = 102
        for k,tick in ((27,205),(28,210),(29,215),(31,223)):
            stamps[row,:,k] = tick
    return stamps, counts


class TestStageIntervals(unittest.TestCase):
    def test_stage_overlap_is_union_across_different_qs(self):
        ts, ns = example()
        f = inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)
        self.assertEqual(union_ticks([(10,20),(10,20),(15,18),(19,22),(30,34)]),16)
        for k in STAGES:
            p = f["phase_summary"][k]
            self.assertEqual(p["cross_q_overlap_us"],17.5 if k=="dedup_wqe" else 15.)
            self.assertEqual(p["same_q_envelope_overlap_us"],17.5 if k=="dedup_wqe" else 0.)
            self.assertEqual(p["team_stage_span_us"],17.5)
        calls = [dict(pair_clocks=[{"phase_order":f}]*4) for _ in range(10)]
        self.assertEqual(phase_report(calls)["topk"]["observed_cross_q_overlap_pairs"],40)
        self.assertEqual(f["dedup_execution"]["shared_VF_union_us"],{"claims":2.5,"compact":4.})
        for row in (12,19):
            ts[row,:,18] = 2
            ts[row,:,25] = 2049
            for k in (27,28,29,31):
                ts[row,:,k] = 0
        self.assertFalse(inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)["dedup_execution"]["paired_vector"])
        ts[12,1,28] = 111
        with self.assertRaisesRegex(ValueError,"different clocks"):
            inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)

    def test_two_index_workers_per_row_and_fallback_own_all_segments(self):
        ts, ns = example()
        ts[12,2:4,8] = ts[12,2:4,16] = 0
        ts[19,0:2,8] = ts[19,0:2,16] = 0
        f = inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True,row_totals=[2048,100])
        self.assertEqual(f["phase_summary"]["index"]["work_qs"],[[0,1],[2,3]])
        with self.assertRaisesRegex(ValueError,"Index worker"):
            inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True,row_totals=[2049,100])
        ts,_ = example()
        inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True,row_totals=[0,2049])

    def test_close_post_times_do_not_count_as_overlapping_topk(self):
        ts,ns = example()
        for q in range(4):
            ts[12,q,0], ts[12,q,2] = 100, 110
            ts[19,q,0], ts[19,q,2] = 112, 120
        p = inspect_pair(ts,ns,(12,19),100,2.,require_team_order=False)["phase_summary"]
        self.assertEqual(p["topk"]["cross_q_overlap_us"],0)
        self.assertGreater(p["first_post"]["cross_q_overlap_us"],0)
        with self.assertRaisesRegex(ValueError,"assigned order"):
            inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)

    def test_completed_row_cannot_start_post_before_sibling_finishes_pack_on_that_lane(self):
        ts,ns = example()
        ts[12,2,15] = 205
        with self.assertRaisesRegex(ValueError, "entered first_post"):
            inspect_pair(ts,ns,(12,19),100,2.,require_team_order=False)

    def test_per_lane_vs_whole_team_and_empty_gets(self):
        ts,ns = example()
        for row in (12,19):
            ts[row,3,0] += 120
            ts[row,3,2] += 120
            ts[row,3,3] += 106
            ts[row,3,14] += 106
            ts[row,3,15] += 120
            ts[row,3,4] += 120
            ts[row,3,8] += 140
            ts[row,3,16] += 140
            ts[row,3,10] = 700
        ns[19] = 0
        f = inspect_pair(ts,ns,(12,19),100,2.,require_team_order=False)
        self.assertIsNotNone(f["phase_summary"]["first_post"]["team_stage_span_us"])
        self.assertFalse(f["phase_summary"]["first_post"]["both_rows_active"])
        self.assertLess(f["phase_summary"]["dedup_wqe"]["team_transition_gap_us"],0)
        with self.assertRaisesRegex(ValueError,"Team entered dedup_wqe"):
            inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)


if __name__ == "__main__":
    unittest.main()
