# SPDX-License-Identifier: Apache-2.0
"""Regressions for shared Top2048 tracks and hardware block attribution."""

import json
from pathlib import Path
import sqlite3
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / "bs32_wave_plan"))
from report import business_trace
from msprof_blocks import DIAGNOSTIC_MARKER, export_hardware


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data))


def marker(name, start, duration):
    return dict(ph="X", name=name, ts=str(start), dur=str(duration))


def block_anchor(tid, role, task, core, start, name="lifetch_v2_terminal_trial", subtask=0):
    return [
        dict(ph="M", pid=7, tid=tid, name="thread_name", args=dict(name=f"{role} Earliest")),
        dict(ph="X", pid=7, tid=tid, name=f"Stream 27 {name}", ts=str(start),
             args={"Physic Stream Id": 27, "Task Id": task, "Subtask Id": subtask,
                   "Batch Id": 0, "Core Id": core}),
    ]


class WaveTraceTest(unittest.TestCase):
    def test_topk_keeps_one_overview_and_one_track_per_aiv(self):
        raw = [[(20, 25, 30, 35, 40, 70, 80, 10, 20, 0, 0, 0, 0, 0, 0, 0)] * 4,
               [(45, 50, 55, 60, 65, 70, 80, 32, 45, 0, 0, 0, 0, 0, 0, 0)] * 4]
        rows = [dict(round=i, service=1, misses=0, ready_at=q[0][0] - 10, queue=0, dispatch=5,
                     published_at=q[0][4] - 10) for i, q in enumerate(raw, 1)]
        stamps = dict(rows=rows, raw=raw, score_producers=[
            dict(request=1, aiv=60, start_at=0, published_at=10)])
        transport = dict(batch=dict(kv_bytes=0), post_group={}, post_lane={}, score_wave={})
        report = dict(row_order=[0, 1], batch_per_round=1, wave_plan_enabled=True)
        events = business_trace("independent_cq", 1, report, stamps, 1, transport, [])
        lanes = {e["tid"]: e["args"]["name"] for e in events if e["name"] == "thread_name"}
        topk = [e for e in events if e["name"] == "Top2048"]
        self.assertEqual({lanes[e["tid"]] for e in topk}, {f"AIV {i}" for i in range(60, 64)})
        lane0 = next(tid for tid, name in lanes.items() if name == "AIV 60")
        self.assertEqual([e["args"]["wave"] for e in topk if e["tid"] == lane0], [1, 2])
        self.assertTrue(any(e["name"] == "Score shard" and e["tid"] == lane0 for e in events))
        overview = [e for e in events if e["name"] == "Top2048 active AIVs"]
        self.assertEqual({(e["pid"], e["tid"]) for e in overview}, {(1, 0)})
        self.assertEqual([(e["ts"], e["args"]["cores"]) for e in overview],
                         [(15, 4), (20, 0), (40, 4), (45, 0)])

    def test_block_export_uses_observed_cores_and_only_the_marked_task(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            profile = root / "msprof/PROF_capture"
            raw = profile / "mindstudio_profiler_output"
            db = profile / "device_5/sqlite/metric_summary.db"
            db.parent.mkdir(parents=True)
            with sqlite3.connect(db) as connection:
                connection.execute("""CREATE TABLE V6BlockPmu (stream_id INTEGER, task_id INTEGER,
                    subtask_id INTEGER, batch_id INTEGER, start_time INTEGER, duration REAL,
                    core_type INTEGER, core_id INTEGER)""")
                rows = [(27, 13, role, None, 100_000 + i, 72.5, role, offset + i)
                        for role, count, offset in ((0, 32, 16), (1, 64, 64)) for i in range(count)]
                connection.executemany("INSERT INTO V6BlockPmu VALUES (?,?,?,?,?,?,?,?)",
                                       rows + [(27, 99, 0, 0, 300_000, 70, 0, 4)])
            write(raw / "msprof_1.json",
                  [marker(DIAGNOSTIC_MARKER, "449.95", "130"),
                   marker("LIFETCH_MR55_V2_TOPK_DETAIL", 650, 100)])
            blocks = [
                *block_anchor(1, "AIC", 13, 16, "450.000"),
                *block_anchor(2, "AIV", 13, 64, "450.000", subtask=1),
                *block_anchor(3, "AIC", 99, 4, "650.000"),
                *block_anchor(4, "AIC", 12, 4, "451.000", "lifetch_v2_reset_ready"),
            ]
            write(raw / "msprof_2.json", blocks)
            result = export_hardware(root / "msprof", root / "arm", root / "v2_timeline.json")
            self.assertEqual(result["observed_cores"], {"AIC": 32, "AIV": 64})
            self.assertTrue(result["coverage_complete"])
            trace = json.loads(Path(result["hardware_trace"]).read_text())
            events = [e for e in trace["traceEvents"] if e["ph"] == "X"]
            self.assertEqual(len(events), 96)
            self.assertEqual({e["args"]["task"] for e in events}, {13})
            self.assertEqual({e["args"]["subtask"] for e in events}, {0, 1})
            self.assertEqual({e["dur"] for e in events}, {72.5})
            self.assertTrue(any(e["args"]["physical_core"] == 127 and e["ts"] == 0.063 for e in events))

            write(raw / "msprof_1.json", [
                dict(ph="b", pid=3, id="diag", name=DIAGNOSTIC_MARKER, ts=449.95)])
            write(raw / "msprof_2.json", [*blocks,
                dict(ph="e", pid=3, id="diag", name=DIAGNOSTIC_MARKER, ts=579.95)])
            result = export_hardware(root / "msprof", root / "arm", root / "v2_timeline.json")
            self.assertTrue(result["coverage_complete"])

            # Device-side CSV bounds take precedence over a misleading host range.
            (raw / "msprof_tx_1.csv").write_text(
                "Message,Device Start Time(us),Device End Time(us)\n"
                f"{DIAGNOSTIC_MARKER},449.95,579.95\n")
            write(raw / "msprof_1.json", [marker(DIAGNOSTIC_MARKER, 650, 100)])
            result = export_hardware(root / "msprof", root / "arm", root / "v2_timeline.json")
            self.assertEqual(result["marker_source"], "device MSTX CSV")

            write(raw / "msprof_2.json", [*block_anchor(1, "AIC", 13, 16, "450.000"),
                                          *block_anchor(2, "AIV", 13, 64, "451.000", subtask=1)])
            with self.assertRaisesRegex(ValueError, "inconsistent Block Detail clock"):
                export_hardware(root / "msprof", root / "arm", root / "v2_timeline.json")

    def test_op_summary_alone_cannot_supply_physical_core_lanes(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            raw = root / "msprof/PROF_capture/mindstudio_profiler_output"
            write(raw / "msprof_1.json", [marker(DIAGNOSTIC_MARKER, "450", "100")])
            (raw / "op_summary_1.csv").write_text("Op Name,aic_mac_ratio\nlifetch_v2,0.35\n")
            with self.assertRaisesRegex(ValueError, "Block Detail task"):
                export_hardware(root / "msprof", root / "arm", root / "v2_timeline.json")


if __name__ == "__main__":
    unittest.main()
