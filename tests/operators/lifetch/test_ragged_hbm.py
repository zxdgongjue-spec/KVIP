# SPDX-License-Identifier: Apache-2.0
import subprocess

import pytest

import ragged_hbm as hbm


def test_waits_on_requested_card_and_releases_probe_before_run(monkeypatch):
    seen = []
    values = iter([2, 16])
    def probe(card, device):
        seen.append((card,device))
        return next(values) * hbm.GIB, 92*hbm.GIB
    monkeypatch.setattr(hbm, '_probe', probe)
    monkeypatch.setattr(hbm.time, 'sleep', lambda _: None)
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '40')
    assert hbm.before_attempt(card=7, device=0, batch=32, arm='clocks')[0] == 16*hbm.GIB
    assert seen == [(7,0), (7,0)]


def test_low_hbm_prevents_launch(monkeypatch):
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '0')
    monkeypatch.setattr(hbm, '_probe', lambda *_: (34*1024**2,92*hbm.GIB))
    with pytest.raises(RuntimeError, match='before worker start: physical_NPU=0 BS=32'):
        hbm.before_attempt(card=0, device=0, batch=32, arm='fused')


def test_preflight_timeout_keeps_card_and_floor(monkeypatch, capsys):
    probes = iter([None, 21, 91])
    sleeps = []

    def run(args, **kwargs):
        assert args[-2:] == ['4', '0'] and kwargs['timeout'] == 30
        free = next(probes)
        if free is None:
            raise subprocess.TimeoutExpired(args, 30, output=f'RAGGED_HBM_BYTES 4 {91*hbm.GIB} {92*hbm.GIB}')
        return subprocess.CompletedProcess(args, 0, f'RAGGED_HBM_BYTES 4 {free*hbm.GIB} {92*hbm.GIB}', '')

    monkeypatch.setattr(hbm.subprocess, 'run', run)
    monkeypatch.setattr(hbm.time, 'sleep', sleeps.append)
    monkeypatch.setenv('RAGGED_MIN_FREE_GIB', '85')
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '21600')
    assert hbm.before_attempt(card=4, device=0, batch=20, arm='serial') == (91*hbm.GIB, 92*hbm.GIB)
    assert sleeps == [10, 10]
    assert [line.split()[0] for line in capsys.readouterr().out.splitlines()] == [
        'RETRY_HBM_PROBE', 'WAITING_FOR_HBM', 'HBM_READY']


def test_preflight_probe_timeout_cannot_reset_wait_budget(monkeypatch):
    now = [0]
    calls = []

    def run(args, **kwargs):
        calls.append(now[0])
        now[0] += 30
        raise subprocess.TimeoutExpired(args, 30)

    monkeypatch.setattr(hbm.subprocess, 'run', run)
    monkeypatch.setattr(hbm.time, 'monotonic', lambda: now[0])
    monkeypatch.setattr(hbm.time, 'sleep', lambda seconds: now.__setitem__(0, now[0]+seconds))
    monkeypatch.setenv('RAGGED_HBM_WAIT_S', '70')
    with pytest.raises(RuntimeError, match='wait exhausted before worker start'):
        hbm.before_attempt(card=4, device=0, batch=20, arm='serial')
    assert calls == [0, 40]


@pytest.mark.parametrize('receipt', ['RAGGED_HBM_BYTES 0 100 120', 'not a receipt',
                                     'RAGGED_HBM_BYTES 7 121 120'])
def test_foreign_or_invalid_probe_is_rejected(monkeypatch, receipt):
    monkeypatch.setattr(hbm.subprocess, 'run', lambda *a, **kw: subprocess.CompletedProcess([],0,receipt,''))
    with pytest.raises((ValueError, RuntimeError)):
        hbm._probe(7, 0)


def test_mapping_failure_is_caught_before_opening_wrong_card(monkeypatch):
    from types import SimpleNamespace
    opened, cleanup = [], []
    acl = SimpleNamespace(init=lambda: 0, finalize=lambda: cleanup.append(True),
                          rt=SimpleNamespace(set_device=lambda d: opened.append(d)))
    monkeypatch.setitem(hbm.sys.modules, 'acl', acl)
    monkeypatch.setattr(hbm.ctypes, 'CDLL', lambda name: SimpleNamespace(aclrtGetPhyDevIdByUserDevId=1))
    monkeypatch.setattr(hbm, '_physical', lambda lib, name, device: 0 if 'Logic' in name else 7)
    with pytest.raises(RuntimeError, match='NPU mapping changed'):
        hbm._read_device(7, 0)
    assert opened == [] and cleanup == [True]
