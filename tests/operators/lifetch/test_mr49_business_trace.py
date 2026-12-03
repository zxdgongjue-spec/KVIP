# SPDX-License-Identifier: Apache-2.0

import struct

import pytest

from support import mr49_business_trace as business


def recording(scopes):
    capacity = 32
    lane_bytes = business.LANE_BYTES + capacity * business.EVENT.size
    raw = bytearray(business.HEADER_BYTES + business.LANES * lane_bytes)
    struct.pack_into('<Q4I', raw, 0, business.MAGIC, business.VERSION, business.LANES,
                     capacity, business.EVENT.size)
    counts = {}
    for i, scope in enumerate(scopes):
        kernel, phase, lane, *detail = scope
        base = business.HEADER_BYTES + lane * lane_bytes
        slot = counts.get(lane, 0)
        counts[lane] = slot + 1
        struct.pack_into('<2I', raw, base, slot + 1, 0)
        offset = base + business.LANE_BYTES + slot * business.EVENT.size
        tick = 25000 + i * 100
        business.EVENT.pack_into(raw, offset, tick, tick + 25, lane,
                                 kernel, phase, lane % 64, 0, 0, detail[0] if detail else 0, 1, 0, 0)
    return raw


@pytest.mark.parametrize('batch, threshold_kernel, terminal_kernel', [
    (16, 'v9_li_kernel_1', 'v9_parallel_terminal'),
    (32, 'v9_li_large_threshold_cold', 'v9_parallel_terminal_large'),
])
def test_export_native_mr49_business_replay(batch, threshold_kernel, terminal_kernel):
    scopes = [(20, 21, 64), (20, 22, 0), (22, 21, 64), (22, 22, 0),
              (22, 25, 2), (22, 150, 2), (22, 151, 2), (22, 155, 2),
              (23, 160, 3), (23, 166, 3)]
    for kernel, lane_count in ((20, 96), (21, 64), (22, 96), (23, 64)):
        scopes.extend((kernel, 1, lane) for lane in range(lane_count))
    for kernel, phase in ((21, 23), (23, 161)):
        scopes.extend((kernel, phase, query % 64, query) for query in range(batch * 4))
    if batch == 32:
        scopes.extend([(22, 257, 71, (7 << 24) | (15 << 20) | 430),
                       (22, 259, 15, (7 << 24) | (2 << 20) | 426)])
    raw = recording(scopes)
    records = business.decode(raw)
    trace = business.render(records, batch, 25, dependency=batch == 32)
    events = [event for event in trace['traceEvents'] if event['ph'] == 'X']
    markers = {event['name']: event for event in events}
    assert markers['Resident Top2048 and threshold']['args']['kernel_entry'] == threshold_kernel
    assert markers['Persistent Index update']['args']['kernel_entry'] == terminal_kernel
    assert markers['Service predecessor wait']['dur'] == 1.0
    assert markers['AIC QK matmul scan']['pid'] == 1
    assert markers['AIV Score and classify scan']['pid'] == 2
    assert trace['metadata']['sample_count'] == 1
    if batch == 32:
        assert trace['metadata']['dependency_rows'] == [0, 7, 15, 16, 23, 31]
        markers = {event['args'].get('phase_id'): event['args'] for event in events}
        assert (markers[257]['request'], markers[257]['tile']) == (7, 430)
        assert (markers[259]['request'], markers[259]['tile'], markers[259]['query']) == (7, 426, 3)
    else:
        assert 'qk_tile_dependency' not in trace['metadata']

    with pytest.raises(ValueError, match='missing source scopes'):
        business.render([r for r in records if r['phase'] != 151], batch, 25)

    with pytest.raises(ValueError, match='incomplete Hot Score core coverage'):
        business.render([r for r in records if (r['kernel'], r['phase'], r['lane']) != (20, 1, 95)],
                        batch, 25)


def test_reject_device_recording_overflow():
    raw = recording([(20, 21, 64)])
    struct.pack_into('<I', raw, business.HEADER_BYTES + 4, 1)
    with pytest.raises(ValueError, match='overflow on lane 0'):
        business.decode(raw)
