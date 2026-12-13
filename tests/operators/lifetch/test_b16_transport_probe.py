# SPDX-License-Identifier: Apache-2.0
import ctypes
import struct
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from b16_transport_probe import _capture_samples, _device_requests, _freeze, _profile, run_frozen_transport_probe
from workloads import BLOCK, TOKEN_BYTES

torch = pytest.importorskip("torch")


def test_paired_budget_control_reuses_graph_and_restores_original_binding(monkeypatch):
    from b16_ccu_probe import Probe
    from b16_transport_probe import measure_aiv_budgets

    def add_evidence(inspector):
        inspector.checks.append(dict(counts=[20], result_sha256="a" * 64))
        inspector.query_evidence.append([[]])
        inspector.cache_evidence.append(["b" * 64])

    primary = Probe("aiv")
    primary.retained = True
    for _ in range(10):
        add_evidence(primary)
    binding = torch.tensor([0] * 11 + [(1280 << 32) | 1, (4 << 32) | 4096])
    full = binding.clone()
    limited = binding.clone()
    limited[11] = (896 << 32) | 1
    queue = SimpleNamespace(synchronize=lambda: None)
    seen = []

    def replay(_, graph, stream, prepare, n, *, validate_step):
        assert graph == "original" and n == 20
        for i in range(n):
            prepare()
            seen.append(binding[11].item() >> 32)
            validate_step(i)
        return [20 if budget == 1280 else 30 for budget in seen]

    def check(step, inspector):
        assert inspector is not primary and len(inspector.checks) == step
        add_evidence(inspector)
        return 7

    monkeypatch.setattr("b16_transport_probe.replay_graph_samples", replay)
    args = (torch, "original", queue, lambda: None, binding, limited, primary)
    result = measure_aiv_budgets(*args, check)
    assert seen == [1280, 896, 896, 1280] * 5
    assert result["A"]["mean_us"] == 20 and result["B"]["mean_us"] == 30
    assert torch.equal(binding, full) and len(primary.checks) == 10

    def fail(step, inspector):
        if step == 1:
            raise RuntimeError("stop in B")
        return check(step, inspector)

    with pytest.raises(RuntimeError, match="stop in B"):
        measure_aiv_budgets(*args, fail)
    assert torch.equal(binding, full)
    limited[0] = 1
    with pytest.raises(ValueError, match="1280-credit"):
        measure_aiv_budgets(*args, check)


class Graph:
    def __init__(self):
        self.nodes = []
        self.destroyed = False

    def replay(self):
        for node in self.nodes:
            node()

    def reset(self):
        self.destroyed = True


class Stream:
    def __init__(self, device=None):
        pass

    def synchronize(self):
        pass


class Event(Stream):
    def __init__(self, enable_timing):
        pass

    def record(self, stream):
        pass

    def elapsed_time(self, end):
        return 0.05


class FakeNpu:
    NPUGraph, Stream, Event = Graph, Stream, Event

    @contextmanager
    def graph(self, graph, stream):
        self.capturing = graph
        try:
            yield
        finally:
            self.capturing = None


class Runtime:
    def __init__(self, npu, source):
        self.npu, self.source = npu, source
        self.profile = None
        self.leases, self.submissions = {}, []
        self.skip_write = False
        self.status_fault = None
        self.status_checks = []
        self.profile_reads = []
        self.saved_profile = False

    def begin_get_graph(self, execution, output, capacity, stream):
        key = len(self.leases) + 1
        self.leases[key] = dict(execution=execution, output=output, capacity=capacity, stream=stream,
                                report=ctypes.create_string_buffer(4 * 1216), graph=None, replayed=False)
        return key

    def get_graph_urma_resources(self, lease):
        # KVAF's prepared AIV direct node owns a distinct core_status array.
        state = self.leases[lease]
        assert state['execution'] == 'aiv' and state['graph'] is None
        return dict(worker_count=4, jettys_per_core=1, device_core_status=ctypes.addressof(state['report']))

    def batch_get(self, addresses, valid, page, offset, count, dst, output, *, stream, execution,
                  synchronize, graph_lease):
        lease = self.leases[graph_lease]
        assert stream is lease['stream'] and execution == lease['execution'] and output is lease['output']
        assert not synchronize and page.numel() <= lease['capacity']
        n = int(count.item())
        lease.update(graph=self.npu.capturing, count=n, checked=False)
        triples = torch.stack((page[:n], offset[:n], dst[:n]), dim=1)
        self.submissions.append((self.npu.capturing, execution, triples, self.profile))
        src = self.source.reshape(-1, TOKEN_BYTES)[page[:n].long() * BLOCK + offset[:n].long() // TOKEN_BYTES]

        def action():
            lease['checked'] = False
            lease['replayed'] = True
            if execution == 'aiv':
                for worker in range(4):
                    processed = (worker + 1) * n // 4 - worker * n // 4
                    fields = [0x4B5641464247444F, processed, 0, 0, 0, 0, 0xffffffffffffffff, 0]
                    if self.status_fault:
                        self.status_fault(n, worker, fields)
                    struct.pack_into('<8Q', lease['report'], worker * 1216, *fields)
            if not self.skip_write:
                output[dst[:n].long()] = src
        self.npu.capturing.nodes.append(action)

    def check_batch_get_status(self, stream, *, execution, graph_lease):
        lease = self.leases[graph_lease]
        assert stream is lease['stream'] and execution == lease['execution']
        if execution == 'aiv':
            raise RuntimeError('explicit Get status checking requires an AICPU backend')
        assert lease['replayed']
        lease['checked'] = True
        self.status_checks.append(graph_lease)

    def start_batch_get_kernel_profile(self, execution):
        assert self.profile is None and not self.leases
        self.profile = execution
        self.saved_profile = False

    def batch_get_kernel_profile(self, *, execution, graph_lease):
        lease = self.leases[graph_lease]
        assert self.profile == execution == lease['execution'] and lease['replayed']
        if execution == 'ccu':
            assert lease['checked']
        self.profile_reads.append((execution, graph_lease))
        n = lease['count']
        if execution == 'ccu':
            return [dict(active_requests=n, kernel_start_cycle=100, kernel_finish_cycle=350,
                         ccu=dict(used_host_table=False, reads=n, resolve_cycles=74, device_ccu_cycles=176))]
        return [dict(active_requests=(worker + 1) * n // 4 - worker * n // 4, kernel_start_cycle=100 + worker,
                     first_doorbell_cycle=114 + worker if (worker + 1) * n // 4 > worker * n // 4 else 0,
                     completion_done_cycle=241 + worker,
                     kernel_finish_cycle=246 + worker) for worker in range(4)]

    def end_get_graph(self, lease, stream, *, discard_result):
        state = self.leases.pop(lease)
        assert state['stream'] is stream and (state['graph'] is None or state['graph'].destroyed)
        if not discard_result:
            assert self.profile == state['execution'] and state['replayed']
            self.saved_profile = True

    def stop_batch_get_kernel_profile(self, execution):
        assert self.profile == execution and not self.leases
        if not self.saved_profile:
            raise ValueError('no completed snapshot')
        self.profile = None


@pytest.fixture
def case(monkeypatch):
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    npu = FakeNpu()
    monkeypatch.setattr(torch, "npu", npu, raising=False)

    def memcpy(dst, capacity, src, size, direction):
        assert direction == 2 and capacity == size == 4 * 1216
        ctypes.memmove(dst, src, size)
        return 0

    acl = SimpleNamespace(aclrtMemcpy=memcpy)
    monkeypatch.setattr("b16_transport_probe.ctypes.CDLL", lambda name: acl if name == "libascendcl.so" else None)
    counts, pages = [725] * 19 + [724], 6
    tokens = torch.arange(20 * pages * BLOCK, dtype=torch.int32).reshape(20, -1, 1)
    source = ((tokens * 37 + torch.arange(TOKEN_BYTES)) % 251).to(torch.uint8)
    values = []
    for row, n in enumerate(counts):
        ids = torch.arange(n - 1, -1, -1, dtype=torch.int32)
        values.append(torch.stack([ids // BLOCK + row * pages, ids % BLOCK * TOKEN_BYTES], dim=1))
    index, offset = torch.cat(values).T
    n = sum(counts)
    dst = torch.arange(n - 1, -1, -1, dtype=torch.int32)
    table = SimpleNamespace(addresses=torch.arange(1, 20 * pages + 1), valid=torch.ones(20 * pages))
    output = torch.full((n + 3, TOKEN_BYTES), 91, dtype=torch.uint8)
    src_ids = index.long() * BLOCK + offset.long() // TOKEN_BYTES
    output[dst.long()] = source.reshape(-1, TOKEN_BYTES)[src_ids]
    plan = SimpleNamespace(begin=0, end=20, columns=(index, offset, dst, torch.tensor([n])))
    runtime = Runtime(npu, source)
    kvaf = SimpleNamespace(GetExecutionConfig=lambda t, executor, a: executor)
    try:
        yield (torch, kvaf, runtime, table, output, [plan], counts, source, pages, Stream())
    finally:
        torch.set_num_threads(threads)


def test_prefilled_get_poison_and_guard_slots(case):
    from b16_transport_probe import measure_prefilled_post

    _, _, _, table, output, plans, counts, source, pages, stream = case
    initial = output.clone()
    groups, at = [], 0
    for row in range(0, 20, 4):
        n = sum(counts[row:row+4])
        cols = tuple(c[at:at+n] for c in plans[0].columns[:3]) + (torch.tensor([n]),)
        groups.append(SimpleNamespace(begin=row, end=row+4, columns=cols))
        at += n
    graph, checks = Graph(), []
    graph.nodes.append(lambda: output[:at].copy_(initial[:at]))
    frozen = _freeze(torch, table, output, groups, counts, source, pages, None, False)

    def run():
        lengths = [sum(counts[p.begin:p.end]) for p in groups]
        return measure_prefilled_post(torch, graph, stream, output, lengths, counts, frozen,
                                      lambda: checks.append(1), 2, 10)

    result = run()
    assert result["checked"] == 10 and len(checks) == 12
    assert result["reads"] == 14499 and result["gates_open"] == 5
    graph.nodes.append(lambda: output[-1].bitwise_not_())
    with pytest.raises(AssertionError, match="unrelated slots"):
        run()
    graph.nodes.clear()
    with pytest.raises(AssertionError, match="missed payload"):
        run()


def test_same_post_ledger_survives_different_packing_and_group_cuts(case, tmp_path):
    from b16_ccu_probe import post_partitions
    from b16_transport_probe import freeze_post, load_post_columns, measure_aiv_whole

    _, _, runtime, table, output, original, counts, source, pages, stream = case
    path = tmp_path / "post6-get.npz"
    plans = [SimpleNamespace(begin=i, end=i+4, columns=tuple(
        torch.full((size,), -1, dtype=torch.int32) for size in (32768, 32768, 32768, 1))) for i in range(0, 20, 4)]
    lengths = post_partitions(counts)
    ledger = _freeze(torch, table, output, original, counts, source, pages, None, False)[0]
    load_post_columns(torch, plans, lengths["rows"], ledger)
    args = (torch, table, output, plans, counts, source, pages, path)
    tokens = torch.zeros((20, max(counts)), dtype=torch.int32)
    slots = tokens.clone()
    start = 0
    for r, n in enumerate(counts):
        idx, off, dst = ledger[start:start+n].T
        tokens[r, :n] = torch.from_numpy(idx % pages * BLOCK + off // TOKEN_BYTES)
        slots[r, :n] = torch.from_numpy(dst.copy())
        start += n
    def measure():
        return measure_aiv_whole(torch, runtime, "aiv", table, output, output.clone(), stream, counts, tokens, slots,
                                 lambda row, slot: slot, source, pages, path)
    direct = measure()
    assert direct["ledger_mode"] == "captured" and direct["checked"] == 10
    assert direct["group_reads"] == [14499] and direct["gates_open"] == 0 and not runtime.leases
    frozen = freeze_post(*args)
    assert frozen[2] == direct["ledger_sha256"] and frozen[3] == direct["oracle_sha256"]
    # Change the producer's packed order and the token-to-slot assignment.
    for c in plans[0].columns[:2]:
        c[:counts[0]].copy_(c[:counts[0]].flip(0))
    reused = freeze_post(*args)
    assert np.array_equal(frozen[0], reused[0]) and frozen[2:] == reused[2:]
    plans[0].columns[1][0] += TOKEN_BYTES
    with pytest.raises(ValueError, match="per-owner misses"):
        freeze_post(*args)
    for cuts in lengths.values():
        load_post_columns(torch, plans[:len(cuts)], cuts, reused[0])
        assert [int(p.columns[-1].item()) for p in plans[:len(cuts)]] == cuts
    with pytest.raises(ValueError, match="capacity"):
        load_post_columns(torch, [SimpleNamespace(columns=tuple(t[:500] for t in plans[0].columns))],
                          lengths["whole"], reused[0])
    plans[0].columns = (plans[0].columns[1], *plans[0].columns[1:])
    with pytest.raises(ValueError, match="readback"):
        load_post_columns(torch, plans, lengths["rows"], ledger)
    output[0].bitwise_not_()
    with pytest.raises(AssertionError, match="AIV miss list"):
        measure()


def test_aligned_cuts_preserve_every_worker_request():
    from b16_ccu_probe import post_partitions

    lengths = post_partitions([v for n in (2953, 2981, 2830, 3271, 2464) for v in (n, 0, 0, 0)])
    assert lengths["aligned"] == [2688, 3072, 2688, 3456, 2595]
    def order(cuts):
        start, workers = 0, [[] for _ in range(6)]
        for n in cuts:
            for i in range(n):
                workers[(i // 64) % 6].append(start+i)
            start += n
        return workers
    assert order(lengths["rows"]) != order(lengths["whole"])
    assert order(lengths["aligned"]) == order(lengths["whole"])


def test_rolling_control_replays_same_five_ccu_groups_without_producer(case, tmp_path):
    ledger = tmp_path / 'frozen-get.npz'
    initial = case[4].clone()
    records = [run_frozen_transport_probe(*case, ledger_path=ledger, reuse_ledger=reuse, ccu_rows_only=True)
               for reuse in (False, True)]
    assert {r['ledger_mode'] for r in records} == {'captured', 'reused'}
    for field in ('ledger_sha256', 'oracle_sha256', 'row_counts'):
        assert records[0][field] == records[1][field]
    for record in records:
        assert list(record['measurements']) == ['ccu_rows4']
        sample = record['measurements']['ccu_rows4']
        assert len(sample['samples_us']) == 10
        assert [(g['begin_row'], g['end_row']) for g in sample['chunks']] == [(i, i+4) for i in range(0, 20, 4)]
        assert sum(g['reads'] for g in sample['chunks']) == 14499
    assert torch.equal(initial, case[4])


def test_real_count_ledger_order_bytes_clock_and_reuse(case, tmp_path, capsys):
    path = tmp_path / 'frozen-get.npz'
    runtime, table, output, plans = case[2:6]
    initial = output.clone()
    result = run_frozen_transport_probe(*case, ledger_path=path)
    assert result['reads'] == 14499 and result['payload_bytes'] == 9511344
    lines = [s for s in capsys.readouterr().out.splitlines() if s.startswith("TRANSPORT backend=")]
    assert len(lines) == 4 and all("warmup_replays=2 measured_replays=10" in s for s in lines)
    whole = torch.stack(plans[0].columns[:3], dim=1)
    for graph in {s[0] for s in runtime.submissions}:
        nodes = [item for item in runtime.submissions if item[0] is graph]
        assert len(nodes) in (1, 5) and torch.equal(torch.cat([item[2] for item in nodes]), whole)
    assert torch.equal(output, initial) and not runtime.leases and runtime.profile is None
    for key, measurement in result['measurements'].items():
        assert measurement['samples_us'] == [50.0] * 10 and measurement['mean_us'] == measurement['p50_us'] == 50
        assert measurement['effective_GBps'] == 9511344 / 50000
        ns = measurement['profile']['nodes']
        assert len(ns) == (1 if key.endswith('whole') else 5)
        assert all(n['clock_status'] == 'observed' for n in ns) and sum(n['reads'] for n in ns) == 14499
        if key.startswith('ccu'):
            assert ns[0]['resolver_ticks'] == 74 and ns[0]['stage1_end_to_join_ticks'] == 176
        else:
            assert ns[0]['first_doorbell_to_last_cq_ticks'] == 130
            assert "after the first doorbell" in measurement['profile']['bounds']
            assert "CQ draining and queue bookkeeping" in measurement['profile']['bounds']
    # The new runtime publishes its own addresses and allocates its own slots.
    # The transport still consumes the saved original relative indices and order.
    table.addresses.add_(0x10000)
    plans[0].columns[2].zero_()
    output.fill_(31)
    reused = run_frozen_transport_probe(*case, ledger_path=path, reuse_ledger=True)
    assert list(reused['measurements']) == ['ccu_whole'] and reused['ledger_mode'] == 'reused'
    assert reused['ledger_sha256'] == result['ledger_sha256'] and reused['oracle_sha256'] == result['oracle_sha256']
    assert torch.equal(output, torch.full_like(output, 31))


def test_stale_replay_rejected_and_output_restored(case, tmp_path):
    case[2].skip_write = True
    initial = case[4].clone()
    with pytest.raises(AssertionError, match='missed requested bytes'):
        run_frozen_transport_probe(*case, ledger_path=tmp_path / 'f.npz')
    assert torch.equal(case[4], initial) and not case[2].leases


def test_invalid_or_changed_archived_plan(case, tmp_path):
    _, _, _, table, out, plans, counts, source, pages, _ = case
    path = tmp_path / 'f.npz'
    args = torch, table, out, plans, counts, source, pages, path
    triples, *_ = _freeze(*args, False)
    with np.load(path, allow_pickle=False) as f:
        original = {k: f[k] for k in f.files}
    for column, bad_value, message in [(0, -1, 'unpublished'), (1, 1, 'invalid offset'),
                                       (2, triples[1, 2], 'colliding')]:
        altered = triples.copy()
        altered[0, column] = bad_value
        np.savez(path, **(original | dict(descriptors=altered)))
        with pytest.raises(ValueError, match=message):
            _freeze(*args, True)
    altered = triples.copy()
    altered[[0, 1]] = altered[[1, 0]]
    np.savez(path, **(original | dict(descriptors=altered)))
    with pytest.raises(ValueError, match='differs from original capture'):
        _freeze(*args, True)
    np.savez(path, **original)
    table.valid[triples[0, 0]] = 0
    with pytest.raises(ValueError, match='unpublished'):
        _freeze(*args, True)


def test_clock_missing_is_explicit_and_failed_read_accounting_is_rejected():
    ccu = dict(active_requests=4, kernel_start_cycle=0, kernel_finish_cycle=0,
               ccu=dict(reads=4, used_host_table=False, resolve_cycles=0, device_ccu_cycles=0))
    report = _profile('ccu', [[ccu]], [(0, 1, 4)])
    assert report['nodes'][0] == dict(begin_row=0, end_row=1, reads=4, clock_status='unavailable')
    ccu['ccu']['reads'] -= 1
    with pytest.raises(ValueError, match='device descriptor'):
        _profile('ccu', [[ccu]], [(0, 1, 4)])


def test_profile_records_idle_workers_and_unavailable_empty_batch():
    idle = dict(active_requests=0, kernel_start_cycle=20, kernel_finish_cycle=25,
                first_doorbell_cycle=0, completion_done_cycle=24)
    busy = idle | dict(active_requests=5, first_doorbell_cycle=21)
    node, = _profile('aiv', [[busy, idle, idle, idle]], [(0, 4, 5)])['nodes']
    assert (node['configured_workers'], node['active_workers'], node['clock_status']) == (4, 1, 'observed')
    empty, = _profile('aiv', [[idle] * 4], [(0, 4, 0)])['nodes']
    assert (empty['configured_workers'], empty['active_workers'], empty['clock_status']) == (4, 0, 'unavailable')


def test_failed_profile_preserves_transport_error_when_sdk_stop_has_no_snapshot(case, monkeypatch, capsys):
    _, _, runtime, table, output, plans, counts, _, _, stream = case
    raw = torch.stack(plans[0].columns[:3], dim=1).numpy()
    chunks = _device_requests(torch, raw, counts, 4, output.device)

    def fail(*args, **kwargs):
        raise RuntimeError('faulted GET node')

    def no_snapshot(**kwargs):
        assert not runtime.leases
        raise RuntimeError('no completed snapshot')
    monkeypatch.setattr(runtime, 'check_batch_get_status', fail)
    monkeypatch.setattr(runtime, 'stop_batch_get_kernel_profile', no_snapshot)
    runtime.skip_write = True
    with pytest.raises(RuntimeError, match='faulted GET node') as exc:
        _capture_samples(torch, runtime, 'ccu', 'ccu', table, output, chunks, stream,
                         lambda: None, lambda step: None, instrumented=True)
    detail = '\n'.join(getattr(exc.value, '__notes__', [])) + capsys.readouterr().err
    assert 'no completed snapshot' in detail


@pytest.mark.parametrize("field,value,message", [(0, 0, "magic=0x0"), (1, 65535, "processed"),
                                                 (2, 19, "result=19")])
def test_clean_aiv_device_status_fault_even_with_correct_output(case, tmp_path, field, value, message):
    runtime, output = case[2], case[4]
    initial = output.clone()

    def fault(n, worker, fields):
        if worker == 3:
            fields[field] = value
    runtime.status_fault = fault
    with pytest.raises((ValueError, RuntimeError), match=message):
        run_frozen_transport_probe(*case, ledger_path=tmp_path / 'status.npz')
    assert torch.equal(initial, output)
    assert not runtime.status_checks and not runtime.leases and not runtime.profile_reads


def test_aiv_empty_chunk_and_profile_lifetime(case):
    _, _, runtime, table, output, plans, _, _, _, stream = case
    rows = torch.stack(plans[0].columns[:3], dim=1)[:9].numpy()
    chunks = _device_requests(torch, rows, [0, 0, 0, 0, 4, 0, 0, 0, 5], 4, output.device)
    calls = []
    profile = _capture_samples(torch, runtime, 'aiv', 'aiv', table, output, chunks, stream,
                               lambda: None, calls.append, instrumented=True)
    assert calls == [0] and not runtime.status_checks and len(runtime.profile_reads) == 3
    assert not runtime.leases and runtime.profile is None
    assert [n['reads'] for n in profile['nodes']] == [0, 4, 5]
    assert [n['active_workers'] for n in profile['nodes']] == [0, 4, 4]

    def failed_empty_worker(n, worker, fields):
        if not n and worker == 0:
            fields[2] = 6
    runtime.status_fault = failed_empty_worker
    with pytest.raises(RuntimeError, match=r'rows \[0,4\) worker 0:.*result=6'):
        _capture_samples(torch, runtime, 'aiv', 'aiv', table, output, chunks, stream,
                         lambda: None, calls.append, instrumented=False)
    assert not runtime.leases


def test_aiv_profile_error_propagates_and_all_leases_discarded(case, monkeypatch):
    _, _, runtime, table, output, plans, counts, _, _, stream = case
    rows = torch.stack(plans[0].columns[:3], dim=1).numpy()
    chunks = _device_requests(torch, rows, counts, 4, output.device)
    def invalid_timeline(*, execution, graph_lease):
        raise RuntimeError('BatchGet kernel returned an invalid profile timeline')
    monkeypatch.setattr(runtime, 'batch_get_kernel_profile', invalid_timeline)
    with pytest.raises(RuntimeError, match='invalid profile timeline'):
        _capture_samples(torch, runtime, 'aiv', 'aiv', table, output, chunks, stream,
                         lambda: None, lambda step: None, instrumented=True)
    assert not runtime.leases and not runtime.saved_profile


def test_aiv_resource_setup_failure_retires_uncaptured_leases(case, monkeypatch):
    _, _, runtime, table, output, plans, counts, _, _, stream = case
    rows = torch.stack(plans[0].columns[:3], dim=1).numpy()
    chunks = _device_requests(torch, rows, counts, 4, output.device)
    monkeypatch.setattr(runtime, 'get_graph_urma_resources',
                        lambda lease: dict(worker_count=4, device_core_status=0))
    with pytest.raises(ValueError, match='status unavailable'):
        _capture_samples(torch, runtime, 'aiv', 'aiv', table, output, chunks, stream,
                         lambda: None, lambda step: None, instrumented=False)
    assert not runtime.leases and not runtime.submissions
