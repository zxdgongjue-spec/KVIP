# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_pure_get import read_call, routes


class PureGetTest(unittest.TestCase):
    def test_observed_teams_and_handoff(self):
        entries = [dict(team=t, row=t, predecessor=None) for t in range(16)]
        entries += [dict(team=3, row=r, predecessor=p) for r,p in ((16,3),(17,16),(18,17),(19,18))]
        chain = routes(entries)
        self.assertEqual(chain[3],3)
        self.assertEqual(chain[16+3],16)
        self.assertEqual(chain[16+18],19)
        entries[-1]["team"] = 4
        with self.assertRaises(ValueError):
            routes(entries)

    def test_whole_transfer_span_uses_overlapping_private_queues(self):
        plan = np.zeros((80,8),dtype=np.uint32)
        receipts = np.zeros((80,32),dtype=np.uint64)
        identities = [(100+i,200+i) for i in range(80)]
        receipts[:,2:4] = identities
        for q,start,finish in ((4,100,260),(5,180,360)):
            plan[q,1:4] = [1,1,1]
            receipts[q,4:7] = [1,1,1]
            receipts[q,8:11] = [start,start+2,finish]
        call = dict(plan=plan, identities=identities, indices=object(), expected=np.arange(2),
                    receipts=Mock(), hot=Mock(),digest="mock")
        call["receipts"].cpu.return_value.numpy.return_value=receipts
        call["hot"].index_select.return_value.cpu.return_value.numpy.return_value=call["expected"]
        result = read_call(call,8,10)
        self.assertEqual(result['bytes'],1312)
        self.assertEqual(result['first_post_to_last_cq_us'],26)
        self.assertAlmostEqual(result['gb_per_s'],1312/26000)
        receipts[4,6]=0
        with self.assertRaisesRegex(RuntimeError,"private SQ/CQ"):
            read_call(call,8,10)


if __name__ == "__main__":
    unittest.main()
