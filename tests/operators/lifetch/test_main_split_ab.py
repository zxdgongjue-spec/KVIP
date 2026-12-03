# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from support.main_split_ab import initialize, split_profile, write_comparison


def test_profiles_include_both_halves_and_between_halves_gap():
    samples = []
    for i in range(8):
        start = i * 23
        samples.append(dict(start_us=start, end_us=start + 20,
                            intervals_us={'li': [(start, start+2), (start+2, start+5), (start+5, start+13)]},
                            stages_us={'topk_resolve_update': 7}))
    assert split_profile(samples) == dict(hot_us=4, threshold_us=6, cold_service_us=16,
                                          terminal_us=14, between_halves_us=3,
                                          group0_terminal_us=7, group1_li_us=13,
                                          group1_score_overlaps_group0_terminal_us=0)
    samples[1]['start_us'] = 17
    with pytest.raises(ValueError, match='ordered graph execution'):
        split_profile(samples)


@pytest.mark.parametrize('mode,calls,warmup', [('timing', 8, 2), ('trace', 2, 0)])
def test_main_worker_keeps_supported_bs16_and_requested_w4(tmp_path, mode, calls, warmup):
    initialize(tmp_path, mode, '0', '/kvaf', '127.0.0.1:28885')
    config = json.loads((tmp_path / 'config.json').read_text())
    assert config['batches'] == [16]
    assert config['iterations'] == calls and config['warmup'] == warmup
    assert config['intermediate_fetches'] == 4 and config['prefetch_tokens'] == 1024
    assert config['bs32_split_baseline'] == mode


def test_w0_pair_reports_shifted_get_traffic_and_both_order_ratios(tmp_path):
    def leg(arm, duration, w0):
        call = [dict(windows=[w0, 1, 0, 0], prefetch=w0 + 1, final=3 - w0)] * 32
        return dict(arm=arm, fixture={}, device=0, traffic_stable=True,
                    timing=dict(traffic=[call], samples_us=[duration]))

    baseline, candidate = 'group_window', 'group_window_w0'
    output = tmp_path / 'summary.json'
    write_comparison(output, 'timing', [
        leg(baseline, 100, 0), leg(candidate, 95, 1),
        leg(candidate, 108, 1), leg(baseline, 120, 0)
    ], (baseline, candidate), baseline_arm=baseline)
    result = json.loads(output.read_text())
    assert result['forward_reverse_ratios'] == [0.95, 0.9]
    assert result['traffic_match'] is False
    before, after = result['rows']
    assert before['total_get'] == after['total_get'] == 128
    assert after['prefetch_w0_min'] == 32
    assert after['final_get'] == 64
    assert after['delta_vs_baseline_us'] == -8.5
