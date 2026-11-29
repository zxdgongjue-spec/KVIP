# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_stage_compare import QUERY_MARKS, address_digest, fine_cq_stats, measure, paired_result, query_marks
from bs20_stage_intervals import inspect_pair
from test_bs20_stage_intervals import example
from bs20_tail_recovery import promotion
from fixed_q4_packed_timing import packed_account
from test_fixed_q4_packed_timing import fixture


def record(arm):
    pairs = [[12,19],[13,18],[14,17],[15,16]]
    calls = []
    values = [[dict.fromkeys(QUERY_MARKS, 30.) for _ in range(4)] for _ in range(2)]
    if arm == "fine_order":
        for role in values:
            for q in role:
                q["last_private_cq_consumed"] = 30.
    for i in range(10):
        calls.append(dict(phase=i, owners=list(range(20)), pairs=pairs, singles=list(range(12)), window="W", final="Q",
                          bound_private_GETs=f"registered{i}", pair_clocks=[dict(first=r,second=s,per_query=copy.deepcopy(values),first_post_us=None,
                          second_post_us=14.,finish_us=33.) for r,s in pairs]))
    for call in calls:
        call["tail_last_exit_us"] = 48.0
    if arm == "fine_order":
        ts, ns = example()
        thresholds = inspect_pair(ts,ns,(12,19),100,2.,require_team_order=True)
        for call in calls:
            for pair in call["pair_clocks"]:
                pair["phase_order"] = thresholds
    return dict(stage_arm=arm,symbol=arm,li_build_fingerprint="li",graph_protocol={"calls":10},stage_calls=calls,
                mean_us={"graph":100.,"LI":60.,"tail":36.},p50_us={"LI":59.,"tail":35.})


class T:
    def __init__(self, value):
        self.value = np.asarray(value)
    def cpu(self): return self
    def numpy(self): return self.value
    def tolist(self): return self.value.tolist()


class StageComparison(unittest.TestCase):
    def test_packed_timing_requires_selected_real_device_symbol(self):
        for arm in ("row_order","stage_order","fine_order"):
            symbol="v9_parallel_terminal_large_bs20_"+arm
            opts=dict(fused=True,batch=20,expected_li23="v9_li_large_bs20_rolling",expected_tail=symbol)
            events=fixture(["v9_li_large_hot",opts["expected_li23"],symbol])
            self.assertEqual(packed_account(events,"scope",1000,**opts)["mean_us"]["graph"],100.)
            with self.assertRaises(ValueError):
                packed_account(events,"scope",1000,**dict(opts,expected_tail="v9_parallel_terminal_large_bs20_overlap"))

    def test_same_addresses_and_fixed_team_pairing_are_required(self):
        row, stage = record("row_order"), record("stage_order")
        stage["mean_us"]["graph"] -= 2
        stage["stage_calls"][0]["pair_clocks"][1]["second_post_us"] -= 10
        cmp = paired_result(row,stage)
        self.assertEqual(cmp["saved_mean_us"]["graph"],2)
        self.assertEqual(cmp["per_pair_critical_timing_saved_us"]["first_post_us"],{"matched":0})
        self.assertEqual(cmp["per_pair_critical_timing_saved_us"]["second_post_us"],
                         {"matched":40, "mean":.25, "P50":0.})
        for k in ("final","bound_private_GETs","pairs","singles","window","phase"):
            wrong = copy.deepcopy(stage)
            wrong["stage_calls"][3][k] = "different"
            with self.assertRaisesRegex(ValueError, k):
                paired_result(row, wrong)

    def test_each_measured_query_uses_real_clocks_with_empty_get_and_monotonic_guards(self):
        ts = np.zeros(32, dtype="int64")
        ts[[0,14,4,16,24,10]] = [110,120,125,128,143,150]
        samples = query_marks(ts, 9, 100, 2)
        self.assertEqual(samples, dict(wqes_ready=10., first_post_returned=12.5, index_done=14.,
                                       retirement_entered=21.5, query_finished=25.))
        ts[23] = 138
        self.assertEqual(query_marks(ts,9,100,2,fine=True)["last_private_cq_consumed"],19.)
        with self.assertRaisesRegex(ValueError,"empty"):
            query_marks(ts,0,100,2,fine=True)
        # A real last CQ can retire before the end of Index.
        ts[4], ts[23], ts[16] = 123,124,137
        self.assertLess(query_marks(ts,9,100,2,fine=True)["last_private_cq_consumed"],
                        query_marks(ts,9,100,2,fine=True)["index_done"])
        ts[23] = 0
        with self.assertRaisesRegex(ValueError,"CQ"):
            query_marks(ts,9,100,2,fine=True)
        ts[4] = 0
        self.assertIsNone(query_marks(ts, 0, 100, 2)["first_post_returned"])
        with self.assertRaisesRegex(ValueError,"first_post_returned"):
            query_marks(ts, 1, 100, 2)
        ts[4] = 119
        with self.assertRaisesRegex(ValueError,"predates"):
            query_marks(ts, 1, 100, 2)
        fine, stage = record("fine_order"), record("stage_order")
        fine["stage_calls"][2]["pair_clocks"][0]["per_query"][1][3]["index_done"] -= 16
        self.assertEqual(fine_cq_stats(fine["stage_calls"])["first"]["first_post_to_last_private_cq"],
                         {"matched":160, "mean":0., "P50":0.})
        fine["stage_calls"][2]["pair_clocks"][0]["per_query"][0][2]["index_done"] = None
        result = paired_result(stage, fine)
        self.assertEqual(result["query_marks_saved_us"]["first"]["index_done"]["matched"],159)
        self.assertEqual(result["last_index_in_row_saved_us"]["first"]["matched"],40)
        self.assertEqual(result["query_marks_saved_us"]["second"]["index_done"],
                         {"matched":160,"mean":0.1,"P50":0.})

    def test_registered_address_digest_covers_source_destination_and_queue(self):
        views = list(range(80))
        bindings = [NS(row=i//4,query=i%4,view=i,output_address=0x12000,queue_address=16*i,
                       entity_address=256*i) for i in views]
        term = NS(bindings=bindings, queue_views=views)
        src, dst = np.zeros((20,8),dtype=int), np.zeros((20,8),dtype=int)
        dates = np.arange(20*8,dtype="<u8").reshape((20,8))+0x12345
        state = NS(forward=NS(terminal=term,events_src=T(src),events_dst=T(dst)),
                   workspace=NS(inputs=NS(row_owners=T(range(20)))), resident=4,history=8,stride=4,
                   input_layout=np.tile(np.arange(8),(20,1)),logical_addresses=dates,
                   output=NS(shape=(20,4,656), data_ptr=lambda:0x12000), token_bytes=656)
        ns=np.zeros((20,4),dtype=int); ns[4,0]=2
        ts=np.zeros((20,4,32),dtype=np.int64); ts[4,0,22]=2
        src[4,2:4]=[4,6]; dst[4,2:4]=[0,1]
        sha=address_digest(state,ns,ts)
        dst[4,4]=1
        self.assertEqual(address_digest(state,ns,ts),sha)
        dst[4,3]=2
        self.assertNotEqual(address_digest(state,ns,ts),sha)
        dst[4,3]=1; dates[4,6]+=1
        self.assertNotEqual(address_digest(state,ns,ts),sha)
        dates[4,6]-=1; bindings[16].queue_address+=128
        self.assertNotEqual(address_digest(state,ns,ts),sha)

    def test_each_site_balances_guarded_order_and_natural_only_submits_stage(self):
        for site in ("B20", "B24"):
            for group in (4, 7):
                seen = []
                states = object()
                def run(ex, torch, active, seq, cfg, directory, args, oracle, control, scope, proof, *, stage_arm):
                    self.assertIs(active, states)
                    seen.append(stage_arm)
                    proof.update(record(stage_arm))
                    self.assertEqual(Path(directory).name, stage_arm if scope == "guarded" else "test")
                    return stage_arm
                for scope in ("guarded", "natural"):
                    seen.clear()
                    proof = {}
                    with patch.dict("os.environ", {"BS20_TAIL_SITE": site}):
                        result = measure(run, None, None, states, None, None, Path("test"), NS(group=group),
                                         None, None, scope, proof)
                    self.assertEqual(result, "stage_order")
                    if scope == "natural":
                        self.assertEqual(seen, ["stage_order"])
                    else:
                        row_first = (site == "B20") == (group == 4)
                        self.assertEqual(seen, ["row_order","stage_order"] if row_first else ["stage_order","row_order"])
                        self.assertEqual(proof["execution_order"], seen)
                        self.assertEqual(proof["stage_over_row"]["equal_registered_final_GETs_and_private_queues"], 10)

    def test_three_arms_share_states_and_no_extra_natural_control_is_run(self):
        orders = []
        for site in ("B20", "B24"):
            for group in (4, 7):
                states = object()
                def run(ex, torch, active, seq, cfg, directory, args, oracle, control, scope, proof, *, stage_arm):
                    self.assertIs(active, states)
                    proof.update(record(stage_arm))
                    return stage_arm
                with patch.dict("os.environ", {"BS20_TAIL_SITE": site, "BS20_TAIL_FINE": "1"}):
                    proof = {}
                    self.assertEqual(measure(run, None, None, states, None, None, Path("out"),
                                             NS(group=group), None, None, "guarded", proof), "fine_order")
                    order = proof["execution_order"]
                    self.assertEqual(sorted(order), ["fine_order","row_order","stage_order"])
                    orders.append(tuple(order))
                    self.assertEqual(proof["fine_over_stage"]["equal_registered_final_GETs_and_private_queues"],10)
                    proof = {}
                    self.assertEqual(measure(run, None, None, states, None, None, Path("out"),
                                             NS(group=group), None, None, "natural", proof), "fine_order")
                    self.assertNotIn("matched_stage",proof)
        self.assertEqual(len(set(orders)),4)
        g = dict(stage_arm="fine_order", saved_us={"graph":7.,"tail":2.},
                 natural_control={"arms":{"rolling":{"archive":"local"}}},
                 fine_over_row={"saved_mean_us":{"graph":4.,"tail":3.}},
                 fine_over_stage={"saved_mean_us":{"graph":2.,"tail":1.}})
        self.assertEqual(promotion(g), "local")
        g["fine_over_stage"]["saved_mean_us"]["graph"] = -.1
        self.assertIsNone(promotion(g))

    def test_strict_uses_same_states_and_measures_natural_after_guarded_regression(self):
        for site in ("B20", "B24"):
            for group in (4, 7):
                seen = []
                states = object()
                def run(ex, torch, active, seq, cfg, directory, args, oracle, control, scope, proof, *, stage_arm):
                    self.assertIs(active, states)
                    seen.append(stage_arm)
                    proof.update(record(stage_arm))
                    return stage_arm

                env = {"BS20_TAIL_SITE": site, "BS20_TAIL_FINE": "1", "BS20_TAIL_STRICT": "1"}
                with patch.dict("os.environ", env):
                    proof = {}
                    measure(run, None, None, states, None, None, Path("out"), NS(group=group), None, None,
                            "guarded", proof)
                    expected = ["row_order","fine_order"] if (site=="B20") == (group==4) else ["fine_order","row_order"]
                    self.assertEqual(seen, expected)
                    self.assertTrue(proof["strict_pair"])
                    self.assertNotIn("fine_over_stage", proof)
                    self.assertEqual(proof["fine_over_row"]["equal_registered_final_GETs_and_private_queues"], 10)
                    proof.update(natural_control={"arms":{"rolling":{"archive":"local"}}}, saved_us={"graph":-5,"tail":-4})
                    self.assertEqual(promotion(proof), "local")
                    self.assertIsNone(promotion(dict(proof, natural_control=None)))
                    seen.clear()
                    measure(run, None, None, states, None, None, Path("out"), NS(group=group), None, None,
                            "natural", {})
                    self.assertEqual(seen, ["fine_order"])

    def test_natural_promotion_checks_both_effects(self):
        g=dict(stage_arm="stage_order",natural_control={"arms":{"rolling":{"archive":"paired"}}},
               saved_us={"graph":2,"tail":1},stage_over_row={"saved_mean_us":{"graph":4,"tail":3}})
        self.assertEqual(promotion(g),"paired")
        for d in ("saved_us", "stage_over_row"):
            bad=copy.deepcopy(g)
            (bad[d] if d=="saved_us" else bad[d]["saved_mean_us"])["tail"]=0
            self.assertIsNone(promotion(bad))


if __name__ == "__main__":
    unittest.main()
