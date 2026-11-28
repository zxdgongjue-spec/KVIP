# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).with_name("support")))
from four_rank_diagnostic import package
from four_rank_tail_clocks import decode, decode_prefetch


def query(own, cuts):
    t = [0]*32
    stages = [0,1,2,3,6,11,12,7] + ([13] if own else []) + [14,15,4,5,8,26,16,24,17,9,10]
    for k, word in enumerate(stages, 1): t[word] = k*1000
    t[20] = t[21] = own
    extra = [0]*32
    extra[0] = len(cuts)
    extra[1:1+len(cuts)] = cuts
    for i in range(len(cuts)):
        tick = t[16]+8*i
        extra[8+i*4:12+i*4] = ([0,0] if i == 0 else [tick,tick+1]) + [tick+2,tick+5]
    return t,extra


class DiagnosticTest(unittest.TestCase):
    def test_mixed_counts_and_overlapping_prefixes(self):
        packed = [query(0,[]),query(1,[1]), query(2,[1,2]),query(320,[20,120,220,320])]
        t,c = map(list,zip(*packed))
        result = decode([t],[c],1)
        self.assertEqual([len(q["batches"]) for q in result["qs"]],[0,1,2,4])
        self.assertIsNone(result["qs"][0]["last_final_cq_to_exit_us"])
        self.assertIsNone(result["team_assignments"])
        self.assertIsNone(result["prefetch_by_row"])
        last = result["qs"][3]
        self.assertEqual(last["last_final_cq_to_exit_us"], t[3][10]-c[3][23])
        c[3][12] = t[3][16]
        with self.assertRaisesRegex(ValueError,"chronology"):
            decode([t],[c],1)

    def test_private_CQ_observed_inside_each_actual_poll_interval(self):
        pairs = [query(0, []), query(1, [1]), query(2, [1, 2]), query(320, [20, 120, 220, 320])]
        stamps, clocks = map(list, zip(*pairs))
        seen = [[extra[8+i*4+2]+1 for i in range(extra[0])] + [0]*(32-extra[0]) for extra in clocks]
        result = decode([stamps], [clocks], 1000, final_observations=[seen])
        self.assertEqual(result["qs"][3]["batches"][2]["cq_observed"], seen[3][2])
        seen[3][2] += 3000
        with self.assertRaisesRegex(ValueError, "outside drain"):
            decode([stamps], [clocks], 1000, final_observations=[seen])

    def test_reads_actual_team_and_predecessor_for_all_queries(self):
        successors = {16: (3, 3), 17: (5, 5), 18: (3, 16), 19: (11, 11)}
        stamps, details = [], []
        for row in range(20):
            team, predecessor = successors.get(row, (row, None))
            row_stamps, row_details = [], []
            for q in range(4):
                t, extra = query(0, [])
                extra[5:8] = [1, team+1, predecessor+1 if predecessor is not None else 0]
                row_stamps.append([word + row*100_000 + q if word else 0 for word in t])
                row_details.append(extra)
            stamps.append(row_stamps)
            details.append(row_details)
        assignments = decode(stamps, details, 1)["team_assignments"]
        self.assertEqual(assignments[3], dict(row=3, team=3, predecessor=None))
        self.assertEqual(assignments[18], dict(row=18, team=3, predecessor=16))
        details[18][3][7] = 4
        with self.assertRaisesRegex(ValueError, "Qs disagree"):
            decode(stamps, details, 1)
        for extra in details[18]:
            extra[7] = 19  # self edge must never count as a request handoff
        with self.assertRaisesRegex(ValueError, "retirement time"):
            decode(stamps, details, 1)

    def test_maps_ordered_prefetch_cqes_to_the_nonempty_windows(self):
        stamps = [[[0]*32 for _ in range(4)]]
        details = [[[0]*32 for _ in range(4)]]
        for extra in details[0]:
            extra[5] = 2
        q2 = stamps[0][1]
        q2[24], q2[17] = 1000, 1100
        details[0][1][24:] = [2, 1010, 1090, 31, 1030, 1060, 0, 0]
        events = [[[0]*16] for _ in range(4)]
        for epoch, (event,) in enumerate(events):
            event[2], event[3] = epoch << 32, 1
        events[0][0][10:13] = [7, 920, 921]
        events[3][0][10:13] = [12, 965, 970]
        row = decode_prefetch(stamps, details, 2, events)[0]
        self.assertEqual(row["pending_before_drain"], 2)
        self.assertEqual(row["prefetch_join_us"], 50)
        self.assertEqual(row["drain_us"], 40)
        self.assertEqual(row["observed_cqe_cycles"], [1030, 1060])
        self.assertEqual([w["window"] for w in row["windows"]], [0, 3])
        self.assertEqual(row["last_nonempty_window"], dict(window=3, tokens=12, first_post=965, last_post=970,
                                                           observed_cq=1060, first_post_to_observed_us=47.5))
        events[3][0][11:13] = [0, 0]
        missing = decode_prefetch(stamps, details, 2, events)[0]
        self.assertEqual(missing["last_nonempty_window"]["observed_cq"], 1060)
        self.assertIsNone(missing["last_nonempty_window"]["first_post_to_observed_us"])
        self.assertIn("post_clocks_incomplete", missing["window_mapping"])
        events[3][0][10] = 0
        mismatch = decode_prefetch(stamps, details, 2, events)[0]
        self.assertIsNone(mismatch["windows"])
        self.assertEqual(mismatch["observed_cqe_cycles"], row["observed_cqe_cycles"])
        details[0][1][28] = 1100
        with self.assertRaisesRegex(ValueError, "invalid prefetch CQE clocks"):
            decode_prefetch(stamps, details, 2, events)

    def test_packages_current_and_reused_results(self):
        with tempfile.TemporaryDirectory() as tmp:
            area=Path(tmp)/"peer-baseline"
            root=area/"four-rank-diagnostic.latest"
            for group, source in [(7,root), (10,area/"four-rank-diagnostic.previous")]:
                dst=source/f"g{group}/bs32/fused"
                dst.mkdir(parents=True)
                (dst/"placement_verified").touch()
                (dst/"single_diagnostic.json").write_text(json.dumps({"group":group}))
                (dst/"thp.json").write_text("{}")
                if group==10:
                    d=dst/"li-pmu/PROF_123"
                    d.mkdir(parents=True);(d/"op_summary_1.csv").write_text("test")
                idx=root/f"g{group}/bs32/diagnostic_source.txt"
                idx.parent.mkdir(parents=True,exist_ok=True);idx.write_text(str(dst))
            (root/"summary.txt").write_text("2")
            package(root)
            with tarfile.open(root/"four-rank-diagnostics.tar.gz") as archive:
                self.assertEqual(len(archive.getnames()),6)
                self.assertIn("g10/bs32/li-pmu/PROF_123/op_summary_1.csv",archive.getnames())
