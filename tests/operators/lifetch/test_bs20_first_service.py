# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).parent / 'support'))
from bs20_window_service_replay import Batch, replay
from bs20_w3_probe import private_evidence


class PrivateEvidence(unittest.TestCase):
    def run_evidence(self, word, own=True):
        plane=[[[0]*32 for _ in range(4)] for _ in range(20)]
        plane[5][2][4:9]=word
        batch=dict(post_begin=50,post_end=52,drain_begin=100,cq_observed=160,prefix_end=18)
        clocks=dict(team_assignments=[dict(row=5,predecessor=None)],
                    qs=[dict(row=5,query=3,batches=[batch] if own else [])])
        return private_evidence(plane,clocks,2.)

    def test_ready_on_first_poll_keeps_lower_bound_zero(self):
        q,=self.run_evidence([0,0,0,1,3])
        self.assertEqual(q['exposed_after_poll_visible_us'],[0,30])
        self.assertEqual(q['post_to_visible_us'],[0,55])
        self.assertEqual(q['extra_cycle_reads'],3)

    def test_negative_sample_is_a_lower_bound_pre_read(self):
        q,=self.run_evidence([69,101,153,70,3])
        self.assertEqual(q['exposed_after_poll_visible_us'],[26.5,30])
        self.assertEqual(q['post_to_visible_us'],[50.5,55])
        self.assertEqual(q['extra_cycle_reads'],5)

    def test_count_order_or_stale_negative_rejected(self):
        for word in ([2,100,110,2,3],[0,104,104,1,3],[5,99,110,6,3],[5,100,161,6,3]):
            with self.assertRaises(ValueError):
                self.run_evidence(word)
        with self.assertRaises(ValueError):
            self.run_evidence([0,0,0,1,3],False)


class OpenLoop(unittest.TestCase):
    def test_same_queue_order_for_both_schedulers(self):
        q=[Batch(('W',0,0,i),i,4) for i in range(2)]
        for mode in ('fifo','fair'):
            self.assertEqual(list(replay(q,1,mode).values()),[4,8])
            with self.assertRaises(ValueError):
                replay(q+[q[0]],2,mode)

    def test_distinct_queue_can_enter_mid_transfer(self):
        q=[Batch(('W',0,0,3),0,4),Batch(('F',1,0,0),1,1)]
        self.assertEqual(replay(q,1,'fifo'),{q[0].key:4,q[1].key:5})
        self.assertEqual(replay(q,1,'fair'),{q[1].key:3,q[0].key:5})
