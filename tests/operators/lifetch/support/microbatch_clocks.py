# SPDX-License-Identifier: Apache-2.0
"""Measure Fetch doorbell and successful CQ observation on separate diagnostic graphs."""
import json
import math
from statistics import mean

from microbatch_matrix import schedule
from native_li_v2 import _digest
import ragged_matrix as replay
from reporting import atomic_json

FIXTURES = {(12, 0, 'figure'), (32, 11, 'long_high')}
METRICS = ('first_get', 'last_cq', 'get_to_cq')
ORIGIN = 'first_li_score_begin'


def _check(item, ident, trace_path):
    if any(item.get(k) != v for k, v in ident.items()):
        raise ValueError(f'Foreign clock checkpoint {ident["source_receipt"]}')
    if item['trace_sha256'] != _digest(trace_path):
        raise ValueError(f'Fetch clock trace digest changed: {trace_path}')
    replay.check(item, dict(ident, target_pct='per-owner'), 'clocks')
    trace = json.loads(trace_path.read_text())
    positions = [ident['input_owners'].index(owner) for owner in ident['owners']]
    if (trace['library'] != ident['diagnostic_library'] or
            trace['graph_row_to_fixture_row'] != positions or item['graph_row_to_fixture_row'] != positions or
            item['graph_row_owners'] != ident['owners'] or len(trace['invocations']) != replay.CALLS):
        raise ValueError('Diagnostic library, call count or owner mapping differs from requested schedule')
    mhz = item['counter_clock_mhz']
    if not math.isfinite(mhz) or mhz <= 0 or trace['counter_clock_mhz'] != mhz:
        raise ValueError('Invalid diagnostic counter calibration')
    owner_counts = dict(zip(ident['owners'], ident['row_misses']))
    input_counts = [owner_counts[owner] for owner in ident['input_owners']]
    for call, invocation in enumerate(trace['invocations']):
        markers = invocation['fetch_clocks']
        if (invocation['origin'] != ORIGIN or markers['origin'] != ORIGIN or
                invocation['origin_ticks'] != markers['origin_ticks'] or
                invocation['reads_per_original_row'] != input_counts or
                [r['misses'] for r in invocation['rows']] != ident['row_misses'] or
                markers['reads'] != sum(input_counts)):
            raise ValueError(f'Clock origin or owner GET count mismatch at call {call + 1}')
        first, last = markers['first_get_ticks'], markers['last_cq_ticks']
        if not 0 < first <= last or markers['get_to_cq_ticks'] != last - first:
            raise ValueError(f'Invalid GET or CQ counter at call {call + 1}')
        for name in METRICS:
            samples = item[name + '_samples_us']
            observed = markers[name + '_ticks'] / mhz
            if (len(samples) != replay.CALLS or not math.isclose(samples[call], observed) or
                    not math.isclose(invocation[name + '_us'], observed)):
                raise ValueError(f'Clock sample disagrees with trace: {name}, call {call + 1}')
    if any(not math.isclose(item[name + '_us'], mean(item[name + '_samples_us'])) for name in METRICS):
        raise ValueError('Clock mean disagrees with ten-call samples')


def measure_clock(root, sdk, prefix, folder, ident, products):
    """Return a verified ten-call marker receipt; validate its raw trace again on reuse."""
    path = folder / 'verified.json'
    trace_path = folder / 'fetch_clocks.json'
    if path.exists():
        item = json.loads(path.read_text())
        _check(item, ident, trace_path)
        print(f"CLOCK_REUSED {ident['case']} block={ident['block']} fused/{ident['policy']}", flush=True)
    else:
        print(f"CLOCK_BEGIN {ident['case']} block={ident['block']} fused/{ident['policy']}", flush=True)
        worker = replay.run_new_arm(sdk, prefix, folder, root, ident, products)
        item = dict(ident, **worker, trace_sha256=_digest(trace_path))
        _check(item, ident, trace_path)
        atomic_json(path, item)
    return item


def collect(root, sdk, prefix, base, products, specs, fixture_index):
    """Collect paired clock blocks after every primary arm of this fixture has finished."""
    spec = specs['native']
    bs, seed, mix = (spec[k] for k in ('bs', 'seed', 'mix'))
    if (bs, seed, mix) not in FIXTURES:
        return
    case = f'bs{bs}-seed{seed}-{mix}'
    output = root / f'{case}_paired_fetch_clocks.json'
    blocks = {1: {}, 2: {}}
    positions = {1: 0, 2: 0}
    for block, primary_position, arm, policy, aliases in schedule(specs, fixture_index):
        if arm != 'fused':
            continue
        positions[block] += 1
        folder = root / case / 'clocks' / f'block{block}' / policy
        folder.mkdir(parents=True, exist_ok=True)
        path = folder / 'verified.json'
        trace_path = folder / 'fetch_clocks.json'
        ident = dict(base, **specs[policy], case=case, rate='per-owner', arm='clocks', policy=policy,
                     microbatch_policy=policy, block=block, primary_position=primary_position,
                     position=positions[block],
                     diagnostic_library=str(products['diagnostic_library']), source_receipt=str(path),
                     raw_trace=str(trace_path), alias_policies=aliases, unit='us', origin=ORIGIN,
                     measurement='dedicated ten-call marker-enabled graph')
        item = measure_clock(root, sdk, prefix, folder, ident, products)
        for label in (policy, *aliases):
            blocks[block][label] = dict(source_policy=policy, source_receipt=str(path),
                                        position=ident['position'],
                                        **{name + '_us': item[name + '_us'] for name in METRICS})

    for block, records in blocks.items():
        for policy, record in records.items():
            record['delta_vs_native_us'] = {
                name: record[name + '_us'] - records['native'][name + '_us'] for name in METRICS}
            print(f'CLOCK_PAIR {case} block={block} policy={policy} source={record["source_policy"]} '
                  f'first_GET_us={record["first_get_us"]:.3f} last_CQ_us={record["last_cq_us"]:.3f} '
                  f'GET_to_CQ_us={record["get_to_cq_us"]:.3f}', flush=True)
    atomic_json(output, dict(case=case, fixture_key=spec['fixture_key'], unit='us', origin=ORIGIN,
                             first_get='earliest Fetch lane SQ doorbell for a GET',
                             last_cq='latest successful GET CQE observed by a Fetch lane',
                             aggregation='arithmetic mean across ten calls within each diagnostic graph',
                             comparison='policy minus native within the same block',
                             measurement='dedicated marker-enabled graphs collected after both primary timing blocks',
                             diagnostic_library_sha256=base['product_hashes']['diagnostic_library'], blocks=blocks))
    print(f'CLOCK_REPORT={output}', flush=True)
    return output
