# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from support.main_split_ab import initialize, split_profile


def test_profiles_include_both_halves_and_between_halves_gap():
    samples = []
    for i in range(8):
        start = i * 23
        samples.append(dict(start_us=start, end_us=start + 20,
                            intervals_us={'li': [(start, start+2), (start+2, start+5), (start+5, start+13)]},
                            stages_us={'topk_resolve_update': 7}))
    assert split_profile(samples) == dict(hot_us=4, threshold_us=6, cold_service_us=16,
                                          terminal_us=14, between_halves_us=3)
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
