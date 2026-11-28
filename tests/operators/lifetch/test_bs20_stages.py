# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parent/'support'))
from bs20_stage_candidate import decode_schedule, expected_table


class BS20Stages(unittest.TestCase):
    def schedule(self,stage):
        words=[0]*128
        order=[int(n) for n in np.random.default_rng(35).permutation(20)]
        words[32:52]=order
        words[64:84]=[15]*20
        words[2]=16
        words[19]=1
        for t in range(16):
            first=order[t]
            child=order[31-t] if t>=12 else 20
            words[3+t]=1+first+(child+1)*32+(stage if t>=12 else 0)*1024
            words[96+first]=child+1
        return words

    def test_gate(self):
        for mode,arm in enumerate(("row_order","stage_order","fine_order")):
            raw=self.schedule(mode)
            receipt=decode_schedule(raw,arm)
            self.assertEqual(len(receipt["singles"]),12)
            self.assertEqual(len(receipt["pairs"]),4)
            self.assertEqual(receipt["retired_queries"],80)
            for pos in (0,2,19,64,66,3,15,96+raw[32],96+raw[51]):
                bad=raw[:]
                bad[pos] ^= 1
                with self.assertRaises(ValueError):
                    decode_schedule(bad,arm)

    def test_guard_offsets(self):
        for counts in (np.arange(80).reshape(20,4),np.full((20,4),2048),np.zeros((20,4),dtype=int)):
            t=expected_table(counts)
            for r in range(20):
                self.assertEqual(t[r,:,1].tolist(),[int(sum(counts[r,:q])) for q in range(4)])
                np.testing.assert_array_equal(t[r,:,0],counts[r])
        for bad in (np.zeros((21,4)),np.zeros((20,4)),np.full((20,4),-1),np.full((20,4),2049)):
            with self.assertRaises(ValueError):
                expected_table(bad)

if __name__=="__main__":
    unittest.main()
