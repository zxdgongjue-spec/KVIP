# SPDX-License-Identifier: Apache-2.0
from collections import Counter
from contextlib import nullcontext
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import ragged_matrix as matrix


def completed_worker(code):
    return SimpleNamespace(wait=lambda timeout=None: code, poll=lambda: code)


def test_complete_graph_matrix_and_resumption(tmp_path, monkeypatch):
    """Use receipt doubles to check the controller, never as benchmark output."""
    specs = json.loads((matrix.case_input.HERE / 'miss_counts.json').read_text())
    fixtures = {(s['case'], s['target_pct']): dict(**s, fixture_key='fixture', owners=list(range(s['bs'])))
                for s in specs}
    monkeypatch.setattr(matrix, 'before_attempt', lambda **kwargs: None)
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
        return completed_worker(0)

    monkeypatch.setattr(matrix.subprocess, 'run', replay)
    monkeypatch.setattr(matrix.subprocess, 'Popen', replay)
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

    # Keep the old serial measurement's own SHA and reuse only matching
    # physical card/boot, owner ordering, SDK and current CANN LI-v2 binary.
    previous = tmp_path / 'interrupted'
    old_sha = '4bee2640d08e0f4ef25cad4ae781a6f929b3e36c'
    binary = tmp_path / 'lib-native-li-v2.so'
    binary.write_bytes(b'test-provider')
    (tmp_path / 'li-v2-provider.txt').write_text(str(binary))
    monkeypatch.setenv('RAGGED_SERIAL_ORIGIN', str(previous))
    for arm in ('fused', 'serial'):
        relative = Path('A/miss05/block1') / arm
        receipt_path = tmp_path / relative / 'verified.json'
        item = json.loads(receipt_path.read_text())
        matrix.atomic_json(previous / relative / 'verified.json',
                           item | dict(test_sha=old_sha, li_v2_provider=str(binary),
                                       li_v2_provider_sha256=hashlib.sha256(binary.read_bytes()).hexdigest()))
        matrix.atomic_json(previous / relative / 'job.json', dict(kvaf_root=str(args.kvaf_root), products={}))
        receipt_path.unlink()
    matrix.execute(args)
    assert calls == [('A', 5, 1, 'fused')]
    reused = json.loads((tmp_path / 'ragged_q4_results.json').read_text())['results'][0]
    assert reused['test_sha'] == old_sha and Path(reused['source_receipt']).is_file()
    calls.clear()
    binary.write_bytes(b'new-provider')
    matrix.execute(args)
    assert calls == [('A', 5, 1, 'serial')]

    # Recreate B20's interruption immediately after its 70th confirmed graph.
    # An incomplete worker output is not a checkpoint. A different card,
    # block, fixture, or boot cannot supply one even if the filenames match.
    source = tmp_path / 'scored'
    monkeypatch.setenv('RAGGED_REPLAY_ORIGIN', str(source))
    monkeypatch.delenv('RAGGED_SERIAL_ORIGIN')
    cells = list(matrix.schedule())
    for i, (case, rate, block, arm) in enumerate(cells):
        relative = Path(case) / f'miss{rate:02d}' / f'block{block}' / arm
        live = tmp_path / relative / 'verified.json'
        data = json.loads(live.read_text()) if live.exists() else reused
        live.unlink(missing_ok=True)
        data = dict(data, test_sha='fa0f44b50bf480702331177a887d34171601e6f8',
                    li_v2_provider=str(binary), li_v2_provider_sha256=hashlib.sha256(binary.read_bytes()).hexdigest())
        old_folder = source / relative
        if i < 70 or i >= 71:
            if i >= 71:
                data['physical_npu'] = 7
            matrix.atomic_json(old_folder / 'verified.json', data)
            matrix.atomic_json(old_folder / 'job.json', dict(kvaf_root=str(args.kvaf_root), products={}))
        else:
            matrix.atomic_json(old_folder / 'worker.json', data)
    # A second reader reused the first 70 receipts externally and completed
    # E/15/block2/clocks before the D diagnostic worker aborted.
    guarded = tmp_path / 'guarded'
    guarded_sha = 'd12162ac0ae01bbb30802863d641c607e5eb6f04'
    monkeypatch.setenv('RAGGED_GUARDED_ORIGIN', str(guarded))
    rel = Path('E/miss15/block2/clocks')
    last = json.loads((source / rel / 'worker.json').read_text())
    assert cells[70] == ('E', 15, 2, 'clocks')
    matrix.atomic_json(guarded / rel / 'verified.json', dict(last, test_sha=guarded_sha))
    matrix.atomic_json(guarded / rel / 'job.json', dict(kvaf_root=str(args.kvaf_root), products={}))
    calls.clear()
    matrix.execute(args)
    assert calls == cells[71:]
    summary = json.loads((tmp_path / 'ragged_q4_results.json').read_text())
    assert all(Path(item['source_receipt']).is_file() for item in summary['results'][:71])
    assert all('source_receipt' not in item for item in summary['results'][71:])


@pytest.mark.parametrize('exit_codes,success', [([75, 0], True), ([1], False), ([75, 75], False)])
def test_only_retry_device_oom_in_a_fresh_session(tmp_path, monkeypatch, exit_codes, success):
    from contextlib import contextmanager
    events = []
    ident = dict(physical_npu=0, device=0, bs=32, case='E', rate=15, block=2, arm='clocks')
    returned = {'checked_calls': 10}
    codes = iter(exit_codes)

    @contextmanager
    def service(*args):
        events.append('open')
        try:
            yield 'localhost:12345'
        finally:
            events.append('closed')

    def worker(*args, **kwargs):
        code = next(codes)
        kwargs['stdout'].write(f'exit {code}'.encode())
        if code == 0:
            matrix.atomic_json(tmp_path / 'worker.json', returned)
        return completed_worker(code)

    monkeypatch.setattr(matrix, 'before_attempt', lambda **kwargs: events.append('probe'))
    monkeypatch.setattr(matrix, 'local_service', service)
    monkeypatch.setattr(matrix.subprocess, 'Popen', worker)
    args = tmp_path, [], tmp_path, tmp_path, ident, {}
    if success:
        assert matrix.run_new_arm(*args) == returned
    else:
        with pytest.raises(RuntimeError, match='E/15/clocks failed'):
            matrix.run_new_arm(*args)
        assert not (tmp_path / 'worker.json').exists()
    assert events == ['probe', 'open', 'closed'] * len(exit_codes)
    assert len(list(tmp_path.glob('worker.oom.*.log'))) == int(exit_codes[0] == 75)


@pytest.mark.parametrize('quarantine', [False, True])
def test_seed_guard_stops_peer_before_worker_exits(tmp_path, monkeypatch, quarantine):
    from contextlib import contextmanager
    popen = subprocess.Popen
    script = """
import os
from pathlib import Path
import socket
import sys
if sys.argv[1] == '1':
    sock = socket.socket(fileno=int(os.environ['RAGGED_SEED_GUARD_FD']))
    sock.settimeout(5)
    Path('holding-source').touch()
    sock.sendall(b'!')
    assert sock.recv(1) == b'K'
    assert Path('stopped-peer').exists()
    Path('confirmed-order').touch()
    os._exit(70)
Path('worker.json').write_text('{"success":true}')
"""
    kids = []

    def spawn(cmd, **kw):
        proc = popen([sys.executable, '-c', script, str(int(quarantine))], **kw)
        kids.append(proc)
        return proc

    @contextmanager
    def service(*args):
        try:
            yield 'localhost:1'
        finally:
            if quarantine:
                assert (tmp_path / 'holding-source').is_file()
                assert kids[0].poll() is None
            (tmp_path / 'stopped-peer').touch()

    monkeypatch.setattr(matrix, 'before_attempt', lambda **kwargs: None)
    monkeypatch.setattr(matrix, 'local_service', service)
    monkeypatch.setattr(matrix.subprocess, 'Popen', spawn)
    ident = dict(physical_npu=0, device=0, bs=32, case='D', rate=15, block=2, arm='clocks')
    args = tmp_path, [], tmp_path, tmp_path, ident, {}
    if quarantine:
        with pytest.raises(RuntimeError, match=r'D/15/clocks failed \(70\)'):
            matrix.run_new_arm(*args)
        assert (tmp_path / 'confirmed-order').is_file()
        assert not (tmp_path / 'worker.json').exists()
    else:
        assert matrix.run_new_arm(*args) == dict(success=True)
    assert len(kids) == 1 and kids[0].returncode == (70 if quarantine else 0)
