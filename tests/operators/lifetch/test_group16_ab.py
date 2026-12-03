# SPDX-License-Identifier: Apache-2.0
import json

import numpy as np
import pytest

from support.group16_ab import exact_overlap_invocations, group_bindings, initialize
from support.workloads import ReplayPagePlan, ReplayRound


@pytest.mark.parametrize('arm,windows', [('group_window', 4), ('group_window_w0', 4), ('group_exact', 0), ('group_exact_overlap', 0)])
def test_config_uses_explicit_windows_and_full_graph(tmp_path, arm, windows):
    initialize(tmp_path, 'timing', arm, '0', '/kvaf', '127.0.0.1:28885')
    config = json.loads((tmp_path / 'config.json').read_text())
    assert config['iterations'] == 8
    assert config['group16_arm'] == arm
    assert config['intermediate_fetches'] == windows


def test_grouping_preserves_global_ddr_identity_and_input_rows():
    data = np.arange(32)
    inputs = ReplayRound(1, 1, tuple((0, str(i), i + 1) for i in data),
                         dict(batch=32, history=256, token_bytes=656),
                         data, data, data, data, data, data, data, data,
                         ((None, None),) * 32, data, data, data, ('fixture',), data, data)
    pages = ReplayPagePlan([inputs])
    addresses = data[:, None] * 4096
    first, second = group_bindings(inputs, pages, addresses)
    for lo, (group, view, group_addresses) in zip((0, 16), (first, second)):
        assert group.geometry['batch'] == 16
        assert group.identities == inputs.identities[lo:lo + 16]
        np.testing.assert_array_equal(group.query, data[lo:lo + 16])
        np.testing.assert_array_equal(group_addresses, addresses[lo:lo + 16])
        assert view.page_count == pages.page_count
        np.testing.assert_array_equal(view.token_payload(0, [5, 189]), pages.token_payload(lo, [5, 189]))
    pages.page_indices[16, 0] = pages.page_indices[0, 0]
    with pytest.raises(ValueError, match='disjoint DDR pages'):
        group_bindings(inputs, pages, addresses)


def test_overlap_uses_kernel_intersection_and_checks_post_dependencies():
    intervals = {'li': [(0, 2), (2, 5), (6, 14), (17, 20), (21, 23), (24, 32)],
                 'topk_resolve_update': [(16, 27), (34, 40)]}
    result = exact_overlap_invocations({'intervals_us': intervals}, 1)
    assert result['stages'] == dict(hot_us=5, threshold_us=5, cold_service_us=16,
                                    terminal_us=17, group0_terminal_us=11, group1_li_us=13,
                                    group1_score_overlaps_group0_terminal_us=8)
    intervals['topk_resolve_update'][-1] = (28, 40)
    with pytest.raises(ValueError, match='stream dependency order'):
        exact_overlap_invocations({'intervals_us': intervals}, 1)
