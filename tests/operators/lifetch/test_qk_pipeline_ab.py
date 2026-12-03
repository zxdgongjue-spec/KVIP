# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parent / 'support'))
from qk_pipeline_ab import FIXTURE, compare, serial_traffic, summarize_source_trace


class QkPipelineComparison(unittest.TestCase):
    def make_leg(self, root, number, arm, final=36):
        invocation = root / str(number)
        case = invocation / 'bs32'
        result = case / 'miss10/case-b32'
        result.mkdir(parents=True)
        (invocation / 'revision.txt').write_text('pinned\n')
        (case / 'worker-result.json').write_text('{"exit_code":0}')
        config = FIXTURE | dict(qk_pipeline_arm=arm, device=0, history=131072, resident=16384,
                                external_msprof=False)
        (case / 'config.json').write_text(json.dumps(config))
        serial = arm == 'serial'
        requests = (serial_traffic([224] * 32 + [7168]) if serial else
                    [dict(windows=[51, 54, 54, 54], prefetch=213, final=final) for _ in range(32)])
        stages = (dict(serial_li_us=290, serial_lidu_us=30, serial_get_us=240) if serial else
                  dict(hot_us=45, li23_us=370, terminal_us=180))
        timing = dict(qk_pipeline_arm=arm, timing_protocol='event_only', graph_calls=2,
                      measured_graphs=1, traffic=[requests] * 2, profiler_traffic=[requests] * 2,
                      samples_us=[600 if serial else 640 if arm == 'native' else 625],
                      stages=stages, stage_trace='torch_trace.json')
        report = dict(correctness='PASS', execution='COMPLETED',
                      timing={('native_chain' if serial else 'prototype_with_update'): timing})
        (result / 'report.json').write_text(json.dumps(report))
        return case

    def test_serial_work_is_reported_and_fused_pair_must_match(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            order = ('serial', 'native', 'q-k2', 'q-k2', 'native', 'serial')
            legs = [self.make_leg(root, i, arm) for i, arm in enumerate(order)]
            output = root / 'summary.json'
            compare(output, legs)
            result = json.loads(output.read_text())
            serial, native, candidate = result['arms']
            self.assertTrue(result['traffic_match'])
            self.assertEqual(serial['total_get'], 7168)
            self.assertEqual(native['total_get'], 7968)
            self.assertEqual(serial['serial_get_us'], 240)
            self.assertIsNone(serial['li23_us_over_native'])
            self.assertAlmostEqual(candidate['kv_ready_p50_us_over_serial'], 625 / 600)
            self.assertAlmostEqual(candidate['kv_ready_p50_us_over_native'], 625 / 640)
            legs[3] = self.make_leg(root, 9, 'q-k2', final=37)
            with self.assertRaisesRegex(ValueError, 'Ratios withheld'):
                compare(output, legs)
            result = json.loads(output.read_text())
            self.assertFalse(result['traffic_match'])
            self.assertNotIn('kv_ready_p50_us_over_native', result['arms'][-1])

    def test_serial_count_requires_consistent_total(self):
        with self.assertRaisesRegex(ValueError, 'LIDU Get counts'):
            serial_traffic([224] * 32 + [0])

    def test_trace_uses_same_request_and_q_for_doorbell_and_cq(self):
        def span(phase, ts, dur, **args):
            return dict(ph='X', pid=2, ts=ts, dur=dur, args=dict(phase_id=phase, **args))

        terminal = dict(stage='Parallel Terminal', request=5, query=2)
        cold = dict(stage='Cold Score + Service', window=2, detail=(5 << 24) | 0xfffff)
        events = [span(165, 12, 1, **terminal), span(167, 19, 2, **terminal),
                  span(168, 21, 8, **terminal), span(223, 10, 1, **cold)]
        trace = summarize_source_trace(events, origin=3)
        query = trace['terminal_queries'][5 * 4 + 1]
        self.assertEqual(query['final_doorbell_to_last_cq_us'], 9)
        self.assertEqual(query['prefetch_cq_join']['max_span_us'], 8)
        self.assertEqual(trace['windows'][5 * 4 + 2]['prefetch_doorbell']['first_us'], 7)
        self.assertIsNone(trace['terminal_queries'][5 * 4]['final_doorbell_to_last_cq_us'])


if __name__ == '__main__':
    unittest.main()
