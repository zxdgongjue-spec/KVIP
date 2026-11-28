# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).parent / 'support'))
from bs20_w3_probe import decode


def sample(r,start,words):
    # Starting cursor 3 on a depth-4 ring. Epochs 1..3 wrap into the other phase.
    return [start,start+1,r+1,4<<32|4,3,3,4+4,words[0]|words[1]<<32,words[2]|words[3]<<32,0]


def fixture():
    # depth8: no wrap until cursor8, owner bit 1 for unwritten here is invalid for a ready fixture
    clocks=dict(prefetch_by_row=[dict(drain_begin=400, window_mapping='ordered_one_CQE_per_nonempty_window',
                 windows=[dict(window=k,tokens=6) for k in range(4)]) for _ in range(20)],
                qs=[dict(row=r,query=q+1,batches=[dict(post_begin=140+r,post_end=142+r)] if q==0 else [])
                    for r in range(20) for q in range(4)])
    raw=[[[0]*32 for _ in range(4)] for _ in range(20)]
    for r in range(20):
        raw[r][0][0:10]=sample(r,110,[4,4,4,4] if r==0 else [4,4,4,0])
        raw[r][0][10:20]=sample(r,137+r,[4,4,4,4] if r<2 else [4,4,4,0])
        raw[r][0][20:30]=sample(r,165,[4,4,4,4] if r<3 else [4,4,4,0])
    return raw,clocks


class Probe(unittest.TestCase):
    def test_global_ready_pending_and_uncertain(self):
        raw,c=fixture()
        rows=decode(raw,c)['rows']
        self.assertEqual([r['windows'][3]['at_first_final_post'] for r in rows[:4]],['READY','READY','UNKNOWN','PENDING'])
        self.assertEqual(rows[2]['snapshots'][1]['writer_q'],1)

    def test_skip_racing_or_late_consumer(self):
        raw,c=fixture()
        # Dropped or advanced receipt cannot establish readiness at an earlier time.
        raw[0][0][3] = 4<<32
        raw[0][0][13] = 4<<32
        c['prefetch_by_row'][0]['drain_begin']=160
        self.assertEqual(decode(raw,c)['rows'][0]['windows'][3]['at_first_final_post'],'UNKNOWN')

    def test_error_reversal_missing_snapshot_rejected(self):
        base,c=fixture()
        for mutate in (lambda a:a[3][0].__setitem__(8,4|(0x10004<<32)),
                       lambda a:a[0][0].__setitem__(28,4),
                       lambda a:a[1][0].__setitem__(slice(10,20),[0]*10)):
            raw=deepcopy(base)
            mutate(raw)
            with self.assertRaises(ValueError):
                decode(raw,c)

    def test_wrap_uses_per_entry_phase(self):
        raw,c=fixture()
        for row in raw:
            for words in row:
                for i in (0,10,20):
                    if not words[i+2]:
                        continue
                    words[i+4:i+6] = [7,7]
                    words[i+7]^=4<<32
                    words[i+8]^=4|(4<<32)
        self.assertEqual(decode(raw,c)['rows'][0]['windows'][3]['at_first_final_post'],'READY')
