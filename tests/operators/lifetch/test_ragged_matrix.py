# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from contextlib import nullcontext
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import ragged_matrix as matrix


def test_complete_graph_matrix_and_resumption(tmp_path, monkeypatch):
    """Use receipt doubles to check the controller, never as benchmark output."""
    specs = json.loads((matrix.case_input.HERE / 'miss_counts.json').read_text())
    fixtures = {(s['case'], s['target_pct']): dict(**s, fixture_key='fixture', owners=list(range(s['bs'])))
                for s in specs}
    monkeypatch.setattr(matrix, 'prepare', lambda _: fixtures)
    monkeypatch.setattr(matrix, 'cpu_prefix', lambda: [])
    monkeypatch.setattr(matrix, 'local_service', lambda *args: nullcontext('127.0.0.1:1'))
    original = Path.read_text

    def read(path, *args, **kwargs):
        if str(path) == '/proc/sys/kernel/random/boot_id':
            return 'test-boot'
        return original(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'read_text', read)
    monkeypatch.setenv('RAGGED_MAIN_SHA', 'test-main')
    monkeypatch.setenv('RAGGED_TEST_SHA', 'test-runner')
    monkeypatch.setenv('RAGGED_DEVICE', '0')
    calls = []

    def replay(command, **kwargs):
        if command[3] == 'build':
            matrix.atomic_json(Path(command[-1]), {})
        else:
            job = Path(command[-1])
            spec = json.loads(job.read_text())
            case, rate, block, arm = [spec[k] for k in ('case','rate','block','arm')]
            calls.append((case, rate, block, arm))
            s = fixtures[case, rate]
            receipt = dict(graph_calls=10, checked_calls=10, checked_rows=10*s['bs'], checked_queries=40*s['bs'],
                           correctness='PASS', misses_per_call=[s['row_misses']]*10, measured_replays=1,
                           graph_event_us=[100], graph_mean_us=10, LI_mean_us=7, tail_mean_us=2,
                           serial_li_version='QuantLightningIndexerV2', li_v2_launches=10, serial_get_workers=2,
                           li_v2_provider_sha256='mock', first_get_us=2, last_cq_us=7, get_to_cq_us=5,
                           phase_diagnostic_calls=10)
            matrix.atomic_json(job.parent / 'worker.json', receipt)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(matrix.subprocess, 'run', replay)
    args = SimpleNamespace(root=tmp_path, card=0, kvaf_root=tmp_path / 'sdk')
    matrix.execute(args)
    assert len(set(calls)) == 96 and Counter(c[-1] for c in calls) == dict(serial=40, fused=40, clocks=16)
    for rate in matrix.RATES:
        for arm in ('fused','clocks'):
            assert [c for c,r,_,a in calls if r == rate and c in 'DE' and a == arm] == list('DEED')
    calls.clear()
    matrix.execute(args)
    assert not calls
    summary = json.loads((tmp_path / 'ragged_q4_results.json').read_text())
    assert len(summary['results']) == 96 and (tmp_path / 'summary.md').is_file()
    bad = summary['results'][0].copy()
    bad['misses_per_call'] = bad['misses_per_call'][:-1]
    with pytest.raises(ValueError):
        matrix.check(bad, fixtures[bad['case'],bad['rate']], bad['arm'])
