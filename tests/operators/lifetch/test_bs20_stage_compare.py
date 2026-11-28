# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from bs20_stage_compare import address_digest, measure, paired_result
from bs20_tail_recovery import promotion
from fixed_q4_packed_timing import packed_account
from test_fixed_q4_packed_timing import fixture


def record(arm):
    pairs = [[12,19],[13,18],[14,17],[15,16]]
    calls = []
    for i in range(10):
        calls.append(dict(phase=i, owners=list(range(20)), pairs=pairs, singles=list(range(12)), window="W", final="Q",
                          bound_private_GETs=f"registered{i}", pair_clocks=[dict(first=r,second=s,first_post_us=None,
                          second_post_us=14.,finish_us=33.) for r,s in pairs]))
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
        for arm in ("row_order","stage_order"):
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
