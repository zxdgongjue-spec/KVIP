# SPDX-License-Identifier: Apache-2.0
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_pure_get import measure_p8, p8_plan, read_call, routes


class PureGetTest(unittest.TestCase):
    def test_pending_prefetch_or_private_queue_fails_before_capture(self):
        state=Mock()
        quarantine=Mock()
        for field in ("prefetch","private"):
            rows=np.zeros((32,256),dtype=np.uint32)
            posts=np.zeros((32,4,32),dtype=np.uint32)
            if field=="prefetch":
                rows[13,211]=2
            else:
                posts[4,2,1]=1
            state.rotating.rows.cpu.return_value.numpy.return_value=rows
            state.rotating.final_posts.cpu.return_value.numpy.return_value=posts
            with self.assertRaisesRegex(RuntimeError,"pending"):
                measure_p8(None,[state],[],[],1200,None,quarantine)
        self.assertEqual(quarantine.call_count,2)

    def test_frozen_bs32_plan_and_two_pending_receipts(self):
        counts=np.zeros((32,4),dtype=np.int32)
        counts[0,0]=300
        journal={f"r{row}_q{q}":np.empty((int(counts[row,q]),5),dtype=np.int32)
                 for row in range(32) for q in range(4)}
        verified=dict(route=dict(pairs=np.arange(32).reshape(16,2)),
                      traffic=dict(row_query_final=counts))
        route,cuts=p8_plan(journal,verified)
        self.assertEqual(cuts[0,0],[19,113,207,300])
        plan=np.zeros((128,8),dtype=np.uint32)
        plan[0,:7]=[0,300,4,*cuts[0,0]]
        receipts=np.zeros((128,32),dtype=np.uint64)
        for i in range(128):
            receipts[i,2:4]=[100+i,200+i]
            receipts[i,24:26]=[1+(i//8+i%4)%8,2]
        receipts[0,4:8]=[300,4,4,0]
        receipts[0,26]=2
        receipts[0,8:20]=[10,11,15,12,13,19,16,17,23,20,21,25]
        call=dict(plan=plan,route=route,receipts=Mock(),indices=object(),hot=Mock(),expected=np.arange(300),
                  identities=[tuple(r) for r in receipts[:,2:4]],digest="id")
        call["receipts"].cpu.return_value.numpy.return_value=receipts
        call["hot"].index_select.return_value.cpu.return_value.numpy.return_value=call["expected"]
        sample=read_call(call,0,10,depth=2)
        self.assertEqual((sample["first_post_to_first_cq_us"],sample["first_post_to_last_cq_us"],
                          sample["two_batches_in_flight_Qs"],sample["private_queues_checked"]),(0.5,1.5,1,128))
        with self.assertRaisesRegex(ValueError,"owner or depth"):
            read_call(call,0,10,depth=1)
        receipts[:,25]=1
        with self.assertRaisesRegex(ValueError,"chronology"):
            read_call(call,0,10,depth=1)
        receipts[0,26]=1
        receipts[0,8:20]=[10,11,12,12,12,14,14,15,16,16,17,18]
        sample=read_call(call,0,10,depth=2)
        self.assertEqual((sample["depth_one_fallback_Qs"],sample["two_batches_in_flight_Qs"]),(1,0))
        counts[0,0]-=1
        with self.assertRaisesRegex(ValueError,"journal"):
            p8_plan(journal,verified)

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
