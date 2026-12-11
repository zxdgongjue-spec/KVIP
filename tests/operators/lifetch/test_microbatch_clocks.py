# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

import microbatch_clocks as clocks
from microbatch_matrix import POLICIES, prepare
from reporting import atomic_json


def _mock_clock_worker(sdk, prefix, folder, root, ident, products):
    counts = ident['row_misses']
    bs = ident['bs']
    positions = [ident['input_owners'].index(o) for o in ident['owners']]
    by_owner = dict(zip(ident['owners'], counts))
    input_counts = [by_owner[o] for o in ident['input_owners']]
    first = 1000 + ident['position']
    last = first + 125
    # Use a different counter offset in each call, so only relative times agree.
    invocations = []
    for call in range(10):
        origin = 20000 + 5000 * call
        markers = dict(origin=clocks.ORIGIN, origin_ticks=origin, first_get_ticks=first,
                       last_cq_ticks=last, get_to_cq_ticks=last-first, reads=sum(counts))
        invocations.append(dict(origin=clocks.ORIGIN, origin_ticks=origin, reads_per_original_row=input_counts,
                                rows=[dict(misses=n) for n in counts], fetch_clocks=markers,
                                **{key + '_us': markers[key + '_ticks'] / 50 for key in clocks.METRICS}))
    atomic_json(folder / 'fetch_clocks.json', dict(library=products['diagnostic_library'],
                graph_row_to_fixture_row=positions, counter_clock_mhz=50, invocations=invocations))
    item = dict(correctness='PASS', graph_calls=10, checked_calls=10, checked_rows=10*bs,
                checked_queries=40*bs, misses_per_call=[counts]*10, graph_row_to_fixture_row=positions,
                graph_row_owners=ident['owners'], phase_diagnostic_calls=10, counter_clock_mhz=50)
    for key in clocks.METRICS:
        item[key + '_samples_us'] = [i[key + '_us'] for i in invocations]
        item[key + '_us'] = item[key + '_samples_us'][0]
    return item


def _base():
    return dict(product_hashes={'diagnostic_library': 'marked-library-hash'}, main_sha='main',
                test_sha='test', physical_npu=4, boot_id='boot', device=0)


@pytest.mark.parametrize('fixture,index', [((12, 0, 'figure'), 0), ((32, 11, 'long_high'), 8)])
def test_opposite_orders_aliasing_and_interrupted_resume(tmp_path, monkeypatch, fixture, index):
    specs = prepare(*fixture)
    products = {'diagnostic_library': '/device/marker.so'}
    calls = []
    interrupted = False

    def launch(sdk, prefix, folder, root, ident, products):
        nonlocal interrupted
        if len(calls) == 2 and not interrupted:
            interrupted = True
            raise RuntimeError('power interrupted')
        assert ident['arm'] == 'clocks'
        calls.append((ident['block'], ident['position'], ident['microbatch_policy']))
        return _mock_clock_worker(sdk, prefix, folder, root, ident, products)

    monkeypatch.setattr(clocks.replay, 'run_new_arm', launch)
    args = (tmp_path, None, [], _base(), products, specs, index)
    with pytest.raises(RuntimeError, match='interrupted'):
        clocks.collect(*args)
    output = clocks.collect(*args)
    raw = output.read_bytes()
    summary = json.loads(raw)
    blocks = summary['blocks']
    unique = len({tuple(specs[p]['owners']) for p in POLICIES})
    assert len(calls) == 2 * unique
    assert [p for b, i, p in calls if b == 1] == [p for b, i, p in reversed(calls) if b == 2]
    assert [i for b, i, p in calls] == list(range(1, unique + 1))*2
    assert summary['unit'] == 'us' and summary['origin'] == 'first_li_score_begin'
    for block in ('1', '2'):
        assert set(blocks[block]) == set(POLICIES)
        for policy, value in blocks[block].items():
            source = value['source_policy']
            assert specs[policy]['owners'] == specs[source]['owners']
            assert value == blocks[block][source]
            assert value['delta_vs_native_us']['first_get'] == value['first_get_us'] - blocks[block]['native']['first_get_us']
            receipt = json.loads(Path(value['source_receipt']).read_text())
            assert receipt['main_sha'] == 'main' and receipt['product_hashes'] == _base()['product_hashes']
            assert Path(receipt['raw_trace']).is_file()
            assert receipt['misses_per_call'] == [specs[policy]['row_misses']]*10
        assert 'graph_mean_us' not in blocks[block]['native']
    # All completed workers and their verified, hashed raw traces are reused on resume.
    assert clocks.collect(*args).read_bytes() == raw
    assert len(calls) == 2 * unique


@pytest.mark.parametrize('corrupt', ['product', 'trace', 'owner', 'sample', 'count'])
def test_stale_hardware_or_corrupt_clock_data_is_rejected(tmp_path, monkeypatch, corrupt):
    base = _base()
    args = (tmp_path, None, [], base, {'diagnostic_library': '/device/marker.so'}, prepare(12, 0, 'figure'), 0)
    monkeypatch.setattr(clocks.replay, 'run_new_arm', _mock_clock_worker)
    report = json.loads(clocks.collect(*args).read_text())
    receipt = Path(report['blocks']['1']['native']['source_receipt'])
    item = json.loads(receipt.read_text())
    if corrupt == 'product':
        base['product_hashes']['diagnostic_library'] = 'different'
    elif corrupt == 'trace':
        Path(item['raw_trace']).write_text('{}')
    elif corrupt == 'owner':
        item['graph_row_owners'].reverse()
    elif corrupt == 'sample':
        item['first_get_samples_us'][0] += 1
    else:
        item['misses_per_call'][0].reverse()
    atomic_json(receipt, item)
    with pytest.raises(ValueError):
        clocks.collect(*args)


def test_diagnostic_is_limited_to_two_workloads(tmp_path):
    assert clocks.collect(tmp_path, None, [], {}, {}, {'native': dict(bs=12, seed=11, mix='short_high')}, 0) is None
    assert not list(tmp_path.iterdir())
