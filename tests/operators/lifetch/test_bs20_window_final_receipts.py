# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
import hashlib
import sys
from pathlib import Path
import unittest

import numpy as np
sys.path.insert(0, str(Path(__file__).parent / "support"))
from bs20_window_final_receipts import recover, timing_plan
from four_rank_controlled import list_digest


def fixture():
    ref = {}
    for r in range(20):
        for part in ("w", "q"):
            for i in range(4):
                ref[f"r{r}_{part}{i}"] = np.empty((0,5), dtype="<i4")
        ref[f"r{r}_w3"] = np.array([[0, 2000, 18, 42, 338]], dtype="<i4")
        ref[f"r{r}_q0"] = np.array([[6, 3005, 112, 98, 115]], dtype="<i4")
    actual = {k:v.copy() for k,v in ref.items()}
    for r in range(20):
        actual[f"r{r}_q0"][:,4] += 4
    hashes = [[dict(count=len(actual[f"r{r}_q{q}"]),
                    ordered_source_slot_sha256=hashlib.sha256(actual[f"r{r}_q{q}"].tobytes()).hexdigest())
               for q in range(4)] for r in range(20)]
    proof = dict(ordered_prefetch_match=True, ordered_tail_source_match=True,
                 actual_window_sha256=list_digest(ref,"w"), actual_final_sources_sha256=list_digest(actual,"q",slice(0,4)),
                 actual_final_destinations_sha256=list_digest(actual,"q",slice(4,5)), actual_final_sha256=list_digest(actual,"q"))
    windows = [dict(row=r,pending_before_drain=1, windows=[dict(window=3,tokens=1,first_post=91+r,last_post=94+r)]) for r in range(20)]
    qs = [dict(row=r,query=q+1,batches=[dict(prefix_end=1,post_begin=200+r)] if q==0 else []) for r in range(20) for q in range(4)]
    call = dict(direct_guard=proof, final_q_fingerprints=hashes,
                tail=dict(final_index_assignments_by_row=[dict(tokens=[6],hot_slots=[119]) for _ in range(20)],
                          decoded=dict(prefetch_by_row=windows,qs=qs), clock_mhz=1000.))
    return ref,call


class Recovery(unittest.TestCase):
    def test_source_fields_kept_and_changed_destination_restored(self):
        ref,c=fixture()
        j,sq,cq=recover(ref,c)
        self.assertEqual((sq,cq),(1,1))
        self.assertEqual(j["r13_q0"][0].tolist(),[6,3005,112,98,119])
        self.assertEqual(ref["r13_q0"][0,-1],115)
        schedule=timing_plan(c,j)
        self.assertEqual(schedule["earliest_final_cycle"],200)
        self.assertAlmostEqual(schedule["latest_w3_to_first_final_us"],.087)

    def test_overlap_mismatch_fingerprints_and_missing_cq_rejected(self):
        ref,good=fixture()
        for value in (338,120):
            call=deepcopy(good)
            call["tail"]["final_index_assignments_by_row"][1]["hot_slots"]=[value]
            with self.assertRaises(ValueError):
                recover(ref,call)
        call=deepcopy(good)
        call["tail"]["decoded"]["prefetch_by_row"][7]["pending_before_drain"]=0
        with self.assertRaises(ValueError):
            timing_plan(call,ref)

    def test_duplicate_row_and_incomplete_doorbell_are_rejected(self):
        ref,good=fixture()
        for mutate in (lambda c: c["qs"][2].update(query=1),
                       lambda c: c["prefetch_by_row"][0]["windows"][0].update(first_post=None),
                       lambda c: c["prefetch_by_row"][0]["windows"][0].update(last_post=220)):
            c=deepcopy(good)
            mutate(c["tail"]["decoded"])
            with self.assertRaises(ValueError):
                timing_plan(c,ref)
