# SPDX-License-Identifier: Apache-2.0
"""Log recovery must stay visibly distinct from a receipt-verified site export."""
import json

import pytest

import section53_b20_log as log
from section53_site_merge import merge_parts
from test_section53_site_merge import parts  # noqa: F401


@pytest.fixture(scope='module')
def transcript():
    root = f'/work/peer-baseline/section53-q4-ten-{log.MEASUREMENT}-npu4-{log.B20_BOOT}'
    lines = ['shell prompt', f'RESULT_ROOT={root}',
             'NPU_MAP mode=singleton index=0 physical=4 kvaf_physical=4 free_GiB=90.0',
             'SERIAL_PROVIDER=QuantLightningIndexerV2 library=/lib',
             f'CONTROLLER_SHA={log.CONTROLLER} MEASUREMENT_SHA={log.MEASUREMENT}', log.RANGE, log.CONFIG]
    for i, key in log.assigned_fixtures('B20', three_sites=True):
        case = 'bs%d-seed%d-%s' % key
        specs = log.prepare(key)
        gets = sum(specs['serial']['row_misses'])
        for b, pos, arm, policy, _ in log.planned_schedule(specs, i, key):
            graph = 201 if arm == 'serial' else 170
            lines.append(f'CHECK {case} block={b} position={pos} arm={arm}/{policy} '
                         f'TopK/KV/Index=PASS actual_GETs={gets} graph_us={graph}.000 LI_us=72.550 tail_us=80.001 '
                         f'file={root}/{case}/block{b}/{arm}-{policy}/verified.json')
    return '\n'.join(lines)


def test_log_preserves_precision_but_not_fake_events(tmp_path, transcript):
    src = tmp_path / 'terminal.txt'
    src.write_text(transcript + '\nCHECK bs16-seed11-long_high partial\nRESULT_ROOT=/other\nREUSED test\n')
    log.recover(src, tmp_path)
    data = json.loads((tmp_path / 's53-full_results.json').read_bytes())
    assert data['complete_inputs'] == 3 and data['log_only_graphs'] == 56
    assert len(data['records']) == 66 and all(r['graph_event_us'] is None for r in data['records'])
    assert all(r['mean_active_delta_us'] is None for r in data['comparisons'])
    assert all(r['tail_mean_us'] == 80.001 and r['evidence'] == 'check_log' for r in data['records'])
    excerpt = (tmp_path / 'B20-NPU4-s53-43-45.check.log').read_text()
    assert 'long_high' not in excerpt and 'REUSED' not in excerpt and 'shell prompt' not in excerpt


def test_reject_changed_or_incomplete_prints(transcript):
    for old, new in [('physical=4', 'physical=7'), ('Index=PASS', 'Index=FAIL'), ('actual_GETs=3360', 'actual_GETs=0'),
                     ('position=1 ', 'position=4 '), ('calls_per_graph=10', 'calls_per_graph=1'),
                     ('block1/', 'block2/'), ('QuantLightningIndexerV2', 'QuantLightningIndexerV1')]:
        with pytest.raises(ValueError):
            log.read_b20_log(transcript.replace(old, new, 1).encode())
    with pytest.raises(ValueError, match='Missing CHECK'):
        log.read_b20_log((transcript.rsplit('\n', 1)[0] + '\n' + transcript).replace(
            '\nshell prompt\nRESULT_ROOT=', '\nRESULT_ROOT=', 1).encode())


@pytest.mark.parametrize('parts', ['B24'], indirect=True)
def test_recovery_requires_explicit_opt_in_and_preserves_site_pairing(parts, tmp_path, transcript, monkeypatch):
    import section53_site_merge as merge
    original = merge.assigned_fixtures
    monkeypatch.setattr(merge, 'assigned_fixtures', lambda site, **kw:
                        log.assigned_fixtures(site, **kw) if site == 'B20' else original(site, **kw))
    path = tmp_path / 'middle.log'
    path.write_text(transcript)
    with pytest.raises(OSError):
        merge_parts(parts[0], path, tmp_path / 'failed', third=parts[2])
    result, md = merge_parts(parts[0], path, tmp_path / 'paired', third=parts[2], b20_check_log=True)
    data = json.loads(result.read_bytes())
    assert data['site_sessions']['B20']['session_source'] == 'check_log'
    assert data['complete_inputs'] == 5 and data['log_only_graphs'] == 56
    assert 'CHECK' in md.read_text()
    assert all(row['mean_delta_us'][0] == 31 for row in data['comparisons']
               if row['site'] == 'B20' and row['reference'][0] == 'serial')
