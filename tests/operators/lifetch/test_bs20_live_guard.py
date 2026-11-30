# SPDX-License-Identifier: Apache-2.0
import os
from types import SimpleNamespace

import numpy as np
import pytest

import bs20_live_guard as guard


def identity(tmp_path, monkeypatch):
    monkeypatch.setenv('ASCEND_RT_VISIBLE_DEVICES', '0')
    monkeypatch.setenv('PEER_PHYSICAL_NPU', '0')
    current = tmp_path/'current'
    current.mkdir()
    monkeypatch.setenv('BS20_TAIL_PAIR_ROOT', str(current))
    for base in (current, tmp_path):
        (base/'kvaf.txt').write_text('813f1750a50b7e6c92d5f5397f2fbc05befef6da')
        (base/'kvaf_tree.txt').write_text('1de18e8315137d7a0227c3ae4c82afd45b5fe743')
    archived = dict(physical_npu=7, group=4, batch=20, calls=10, warmup=4, native='source', host=os.uname().nodename,
                    sequence_sha256='digest', hardware='SOC', protocol='ten_independent_states_one_graph_one_event_v1',
                    donor_rows=[*range(16),2,6,10,14], kvaf_get_kernel_sha256='a'*64)
    live = dict(archived, physical_npu=0, kvaf_get_kernel_sha256='b'*64)
    for name, value in [('machine_id','here'), ('native','source'), ('physical_npu','7'),
                        ('bs20_score_donor_phase','2'), ('bs20_roster_arm','fixed')]:
        (tmp_path/(name+'.txt')).write_text(value+'\n')
    key = tmp_path/'machine'
    key.write_text('here')
    return archived, live, key


def test_portable_operands_require_same_identity_and_machine(tmp_path, monkeypatch):
    archived, live, machine = identity(tmp_path, monkeypatch)
    def check():
        return guard.verify_source(tmp_path, archived, live, machine_id=machine, boot_id=tmp_path/'unused')
    assert check() == 7
    for name, changed in [('host', 'other'), ('native', 'other'), ('group', 17), ('hardware', 'other SOC'),
                          ('donor_rows', [1]*20), ('sequence_sha256', 'different'), ('kvaf_get_kernel_sha256', 'other')]:
        original = live[name]
        live[name] = changed
        with pytest.raises(ValueError):
            check()
        live[name] = original
    sdk_tree = tmp_path/'current/kvaf_tree.txt'
    pinned = sdk_tree.read_text()
    sdk_tree.write_text('a'*40)
    with pytest.raises(ValueError, match='KVAF source'):
        check()
    sdk_tree.write_text(pinned)
    machine.write_text('some other host')
    with pytest.raises(ValueError, match='different machine'):
        check()
    machine.unlink()
    with pytest.raises(ValueError, match='missing the machine'):
        check()


def test_wrong_or_absent_card_tag_fails(tmp_path, monkeypatch):
    archived, live, machine = identity(tmp_path, monkeypatch)
    for card in ('0', '4', ''):
        (tmp_path/'physical_npu.txt').write_text(card)
        with pytest.raises(ValueError, match='physical card'):
            guard.verify_source(tmp_path, archived, live, machine_id=machine)


def test_absent_journal_does_not_open_runtime(tmp_path, monkeypatch):
    monkeypatch.setenv('BS20_LIVE_GUARD_SOURCE', str(tmp_path/'missing'))
    assert guard.measure_guarded(*([None]*9))['status'] == 'unavailable'


@pytest.mark.parametrize('changed', [False, True])
def test_bind_local_operands_and_compare_all_ten_submissions(tmp_path, monkeypatch, changed):
    import sys

    archived, current, machine = identity(tmp_path, monkeypatch)
    monkeypatch.setenv('BS20_LIVE_GUARD_SOURCE', str(tmp_path))
    monkeypatch.setenv('BS20_TAIL_SITE', 'B20')
    monkeypatch.delenv('BS20_ROSTER_FIXED_ROOT', raising=False)
    verify = guard.verify_source
    monkeypatch.setattr(guard, 'verify_source', lambda *a: verify(*a, machine_id=machine))
    pages, lease, inputs, registrations = (object() for _ in range(4))
    class AddressTable:
        restored = False
        def __getitem__(self, _):
            return self
        def copy_(self, other):
            self.restored = other.restored
    class State(SimpleNamespace):
        def reset(self):
            self.storage.addresses.restored = True
    orig = SimpleNamespace(bs20_arm='rolling', source_fingerprint='natural')
    guarded = SimpleNamespace(bs20_arm='rolling', source_fingerprint='guarded', frozen_guard_sha256='sha')
    states = [State(large_window_launch=orig, bs20_phase=i, pages=pages, lease=lease, initial=inputs,
                    logical_addresses=registrations, large_window_build_args=(), device=0,
                    storage=SimpleNamespace(addresses=AddressTable())) for i in range(10)]
    (tmp_path/'g4/bs20/block1/fused').mkdir(parents=True)
    rec = dict(identity=archived, bs20_journal_sha256='sha', large_window_policy='four-ranks',
               selection_oracle='captured_logical_scores', diagnostic_ranks={'ranks':[1024,1568,1792,2048]})
    journal = {f'r{r}_q{q}': np.zeros((r + q, 5), dtype='i4') for r in range(20) for q in range(4)}
    def build():
        assert os.environ['BS20_ROSTER_FIXED_ROOT'] == str(tmp_path)
        return guarded
    def bind(state, records):
        assert state.storage.addresses.restored and state.large_window_launch is guarded and records is journal
    monkeypatch.setitem(sys.modules, 'bs20_roster_replay', SimpleNamespace(reference=lambda *_: (rec, journal), bind_ordered=bind))
    monkeypatch.setitem(sys.modules, 'four_rank_controlled', SimpleNamespace(validate_physical_operands=lambda a,b,c:
                                                                             (a is journal and b is inputs and c is pages)))
    monkeypatch.setitem(sys.modules, 'large_two_cold', SimpleNamespace(build=build))
    dev = SimpleNamespace(npu=SimpleNamespace(current_stream=lambda _: SimpleNamespace(synchronize=lambda: None)))
    calls = []
    def arm(ex, torch, local_states, seq, cfg, folder, args, oracle, counts, enabled):
        assert local_states is states and len(local_states) == 10 and all(state.bs20_reference is journal for state in states)
        assert counts.tolist() == [[r + q for q in range(4)] for r in range(20)]
        calls.append(enabled)
        return dict(mean_us=dict(graph=2-enabled, LI=2, tail=2-enabled), p50_us={}, graph_protocol={},
                    tail_build_fingerprint='tail'), [*range(9), 10 if changed and enabled else 9]
    monkeypatch.setattr(guard, 'guarded_arm', arm)
    args = (None, dev, states, SimpleNamespace(inputs=inputs, rounds=[0]), SimpleNamespace(mode='bench', warmup=4),
            tmp_path/'out', SimpleNamespace(group=4), [0]*10, current)
    if changed:
        with pytest.raises(ValueError, match='changed a route'):
            guard.measure_guarded(*args)
    else:
        result = guard.measure_guarded(*args)
        assert result['status'] == 'pass' and result['physical_npu'] == 0 and result['source_card'] == 7
        assert not result['get_kernel_binary_match']
        assert result['flow_saved_us'] == dict(graph=1, LI=0, tail=1)
        assert result['get_control']['identical_address_queue_calls'] == 10
    assert calls == [False, True] and 'BS20_ROSTER_FIXED_ROOT' not in os.environ
