# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_tail_recovery import compare_gets, promotion, scheduling_receipt
from fixed_q4_packed_timing import packed_account
from test_fixed_q4_packed_timing import fixture


class TailRecovery(unittest.TestCase):
    def test_one_graph_profiles_only_the_candidate_symbol(self):
        li = "v9_li_large_bs20_rolling"
        tail = "v9_parallel_terminal_large_bs20_overlap"
        events = fixture(["v9_li_large_hot", li, tail])
        opts = dict(fused=True, batch=20, expected_li23=li, expected_tail=tail)
        result = packed_account(events, "scope", 1000, **opts)
        self.assertEqual((result["calls"], result["mean_us"]["graph"]), (10, 100))
        with self.assertRaises(ValueError):
            packed_account(fixture(["v9_li_large_hot", li, "v9_parallel_terminal_large"]), "scope", 1000, **opts)

    def test_ordered_control_matches_each_graph_call(self):
        ordered = dict(ordered_prefetch_match=True, actual_window_sha256="window",
                       actual_final_sources_sha256="source", actual_final_destinations_sha256="slot")
        left = [dict(phase=i, owners=[[0,1]], ordered=ordered.copy()) for i in range(10)]
        right = copy.deepcopy(left)
        right[2]["ordered"]["actual_final_destinations_sha256"] = "other valid slot"
        self.assertEqual(compare_gets(left,right)["exact_final_destination_calls"], 9)
        right[2]["ordered"]["actual_final_sources_sha256"] = "different Q or order"
        with self.assertRaises(ValueError):
            compare_gets(left,right)
        with self.assertRaises(ValueError):
            compare_gets(left[:-1],right)

    def test_native_schedule_receipt_preserves_unclaimed_and_signed_words(self):
        sched = np.zeros((4,32), dtype="<u4")
        counts = np.zeros((20,4), dtype=int)
        counts[1] = [0, 100, 100, 100]
        self.assertEqual(scheduling_receipt(sched, counts)["multi_prefix_queries"], 3)
        sched[0, 19] = 1
        sched[1, :20] = np.arange(20)[::-1]
        sched[0, 3:19] = 0x80000014
        sched[0, 5] = 0x80000000
        self.assertEqual(scheduling_receipt(sched.view("<i4"),counts)["early_successors"], {2:0})
        sched[0, 6] = 0x80000000
        with self.assertRaises(ValueError):
            scheduling_receipt(sched,counts)

    def test_promotion_requires_local_natural_and_both_improvements(self):
        record = dict(natural_control={"arms":{"rolling":{"archive":"site-local"}}}, saved_us={"graph":1,"tail":3})
        self.assertEqual(promotion(record), "site-local")
        self.assertIsNone(promotion(dict(record, natural_control=None)))
        self.assertIsNone(promotion(dict(record, saved_us={"graph":1,"tail":-1})))
        self.assertIsNone(promotion(dict(record, saved_us={"graph":0,"tail":3})))


if __name__ == "__main__":
    unittest.main()
