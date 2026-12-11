# SPDX-License-Identifier: Apache-2.0
"""Compare five four-row schedules on the archived 32-owner ragged D/E replay."""
import argparse
import json
import math
import os
from pathlib import Path
import signal
import socket
from statistics import mean

import numpy as np

from de_direction_orders import POLICIES, plans
import microbatch_matrix as matrix
from microbatch_clocks import _check as check_fetch_clocks
from native_li_v2 import _digest
import ragged_matrix as replay
from ragged_inputs import build_cases, case_input
from reporting import atomic_json

CLOCK_POLICIES = ('d_forward', 'd_reverse', 'descending')
# Canonical owner-addressed input digests of the published D/E q4_inputs.npz.
FIXTURE_KEYS = {
    5: '780fbb30af806c485a464f1455093846405df91317d69fda693c18031942414f',
    10: '305f6f14be4f9fa8c97016626bfaf3888ffa02625b56e4ae5a93deb7c80487f4',
    15: 'e203c352f5c42c66ad18d52eadb1953b212953e6fffa3c52ba7f79b3b72fb957',
    20: 'e208859f227d2e91c1c647ecb145912d1ddc0e948fa437eaeec143228971d319',
}


def prepare_archive(root):
    directory = root / 'inputs'
    directory.mkdir(exist_ok=True)
    path = directory / 'q4_inputs.npz'
    if not path.exists():
        temporary = directory / 'building.npz'
        build_cases.build(temporary)
        temporary.replace(path)


def prepare(root, rate):
    manifest = json.loads((case_input.HERE / 'miss_counts.json').read_text())
    cases = {}
    union_per_call = None
    for name in 'DE':
        expected, = (r for r in manifest if r['case'] == name and r['target_pct'] == rate)
        rows = list(case_input.rows(name, rate, archive_dir=root / 'inputs'))
        misses = [len(r['expected_unique_get']) for r in rows]
        unions = [len(np.unique(np.concatenate(r['expected_topk']))) for r in rows]
        actual = dict(bs=len(rows), row_misses=misses, row_union=unions, union=sum(unions),
                      misses=sum(misses), bytes=sum(misses) * 656,
                      realized_pct=100 * sum(misses) / sum(unions))
        if any(expected[k] != v for k, v in actual.items()) or replay.fixture_key(rows) != FIXTURE_KEYS[rate]:
            raise ValueError(f'Archived Q4 fixture or published miss oracle differs for {name}/{rate}')
        if union_per_call is not None and union_per_call != sum(unions):
            raise ValueError('D/E selected union differs')
        union_per_call = sum(unions)
        cases[name] = rows

    d = cases['D']
    ordered = plans(d, cases['E'])
    owners = [r['owner'] for r in d]
    suffix = owners[24:]
    by_owner = {r['owner']: r for r in d}
    if (len(d) != 32 or set(owners) != set(range(1, 33)) or
            [r['fully_resident'] for r in d] != [False] * 24 + [True] * 8 or
            set(ordered) != set(POLICIES)):
        raise ValueError('Unexpected D/E active/resident geometry or policies')

    specs = {}
    for policy, rows in ordered.items():
        scheduled = [r['owner'] for r in rows]
        if (sorted(scheduled) != sorted(owners) or scheduled[24:] != suffix or
                any(r is not by_owner[r['owner']] for r in rows)):
            raise ValueError(f'{policy} changed owner inputs or resident suffix')
        lengths = [r['length'] for r in rows]
        specs[policy] = dict(bs=32, seed=20261210, mix=f'original-de-miss{rate:02d}',
                             input_fixture='original-ragged-D', batch_miss_pct=rate,
                             fixture_key=FIXTURE_KEYS[rate], input_owners=owners, owners=scheduled,
                             row_lengths=lengths, row_misses=[len(r['expected_unique_get']) for r in rows],
                             row_resident=[r['fully_resident'] for r in rows],
                             score_tiles=[(length + 127) // 128 if length > 2048 else 0
                                          for length in lengths], union_per_call=union_per_call)
    return d, specs


def worker_rows(spec):
    d, specs = prepare(Path(spec['root']), spec['batch_miss_pct'])
    expected = specs[spec['microbatch_policy']]
    if any(spec.get(k) != v for k, v in expected.items()):
        raise ValueError('Direction worker and controller fixture or schedule differs')
    return d


def schedule(policies, rotation):
    offset = rotation % len(policies)
    first = policies[offset:] + policies[:offset]
    for block, ordered in ((1, first), (2, reversed(first))):
        for position, policy in enumerate(ordered, start=1):
            yield block, position, policy


def verify_stages(item, library):
    """Bind the uninstrumented graph receipt to its separate post-timing stage replay."""
    receipt = Path(item['source_receipt'])
    path = receipt.with_name('fused_stages.json')
    digest = _digest(path)
    if 'stage_sha256' in item and (item['stage_path'] != str(path) or item['stage_sha256'] != digest):
        raise ValueError(f'Stage trace digest or path changed at {path}')
    trace = json.loads(path.read_text())
    mhz = item['counter_clock_mhz']
    if (trace['library'] != str(library) or trace['graph_row_to_fixture_row'] != item['graph_row_to_fixture_row']
            or mhz != trace['counter_clock_mhz'] or not math.isfinite(mhz) or mhz <= 0
            or len(trace['invocations']) != replay.CALLS or item['phase_diagnostic_calls'] != replay.CALLS):
        raise ValueError(f'Incorrect stage trace geometry, counter calibration or library at {path}')
    for idx, invocation in enumerate(trace['invocations']):
        if (invocation['unit'] != 'ticks' or invocation['origin'] != 'first_li_score_begin' or
                [r['misses'] for r in invocation['rows']] != item['row_misses'] or
                [r['visible'][-1] for r in invocation['rows']] != item['row_lengths'] or
                len(invocation['rounds']) != 8):
            raise ValueError(f'Incorrect stage trace row layout at call {idx + 1} in {path}')
    for metric in ('LI', 'tail'):
        samples = [inv[metric + '_us'] for inv in trace['invocations']]
        if (samples != item[metric + '_samples_us'] or
                not math.isclose(mean(samples), item[metric + '_mean_us'])):
            raise ValueError(f'{metric} stage samples differ from worker receipt at {path}')
    if 'stage_sha256' not in item:
        item.update(stage_path=str(path), stage_sha256=digest)
        atomic_json(receipt, item)


def measure_clocks(root, sdk, prefix, base, products, spec, block, position, policy):
    case = f'bs{spec["bs"]}-seed{spec["seed"]}-{spec["mix"]}'
    folder = root / case / 'clocks' / f'block{block}' / policy
    folder.mkdir(parents=True, exist_ok=True)
    receipt, trace = folder / 'verified.json', folder / 'fetch_clocks.json'
    ident = dict(base, **spec, case=case, rate=spec['batch_miss_pct'], arm='clocks', policy=policy,
                 microbatch_policy=policy, block=block, position=position,
                 diagnostic_library=str(products['diagnostic_library']), source_receipt=str(receipt),
                 raw_trace=str(trace), origin='first_li_score_begin', unit='us')
    if receipt.exists():
        item = json.loads(receipt.read_text())
        check_fetch_clocks(item, ident, trace)
        print(f'CLOCK_REUSED block={block} policy={policy} file={receipt}', flush=True)
    else:
        print(f'CLOCK_BEGIN block={block} position={position} policy={policy}', flush=True)
        worker = replay.run_new_arm(sdk, prefix, folder, root, ident, products)
        item = dict(ident, **worker, trace_sha256=_digest(trace))
        check_fetch_clocks(item, ident, trace)
        atomic_json(receipt, item)
        print(f'CLOCK_CHECK block={block} policy={policy} first_GET_us={item["first_get_us"]:.3f} '
              f'last_CQ_us={item["last_cq_us"]:.3f} file={receipt}', flush=True)
    return {k: item[k] for k in ('batch_miss_pct', 'policy', 'block', 'position', 'first_get_us',
                                 'last_cq_us', 'get_to_cq_us', 'source_receipt', 'raw_trace', 'trace_sha256')}


def publish(root, records, status):
    fields = ('batch_miss_pct', 'block', 'position', 'policy', 'graph_mean_us', 'LI_mean_us', 'tail_mean_us',
              'fixture_key', 'union_per_call', 'actual_gets_per_call', 'actual_miss_pct', 'source_receipt',
              'stage_path', 'stage_sha256')
    atomic_json(root / 'direction_summary.json', dict(status=status, unit='us',
                graph_mean='NPU event around ten production calls divided by ten',
                stage_means='ten-call means from separate post-timing traced graph replay',
                session=str(root / 'direction_session.json'),
                results=[{k: item[k] for k in fields} for item in records]))


def execute(args):
    root, sdk = args.root.resolve(), args.kvaf_root.resolve()
    prepare_archive(root)
    prefix = replay.cpu_prefix()
    products, native = matrix.load_products(root, sdk)
    base = dict(test_sha=os.environ['RAGGED_TEST_SHA'], main_sha=os.environ['RAGGED_MAIN_SHA'],
                physical_npu=args.card, device=int(os.environ['RAGGED_DEVICE']), host=socket.gethostname(),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), cpu_binding=prefix,
                geometry=matrix.GEOMETRY, products_provider=native['li_v2_provider'],
                product_hashes=native['product_hashes'])
    session_file = root / 'direction_session.json'
    session = dict(base, native=native, fixture_keys={str(k): v for k, v in FIXTURE_KEYS.items()})
    if session_file.exists() and json.loads(session_file.read_text()) != session:
        raise ValueError(f'Card, boot, checkout, geometry, fixture or products changed since {session_file}')
    atomic_json(session_file, session)
    print(f'CONFIG direction physical_NPU={args.card} rates={replay.RATES} bs=32 active_rows=24 '
          'rows_per_round=4 policies=5 blocks=2 warmup_graphs=2 calls_per_graph=10', flush=True)
    records = []
    clock_records = []
    try:
        for index, rate in enumerate(replay.RATES):
            _, specs = prepare(root, rate)
            for block, position, policy in schedule(POLICIES, index):
                item = matrix.measure(root, sdk, prefix, base, products, specs[policy],
                                      block, position, 'fused', policy)
                verify_stages(item, products['fused_library'])
                records.append(item)
                publish(root, records, 'in_progress')
            if rate == 15:
                for block, position, policy in schedule(CLOCK_POLICIES, index):
                    clock_records.append(measure_clocks(root, sdk, prefix, base, products, specs[policy],
                                                        block, position, policy))
                    atomic_json(root / 'direction_fetch_clocks.json', dict(
                        unit='us', origin='first_li_score_begin', measurement='separate marker-enabled graph',
                        diagnostic_library_sha256=base['product_hashes']['diagnostic_library'], results=clock_records))
        from de_direction_report import write
        write(root, records)
    except BaseException:
        publish(root, records, 'interrupted')
        raise
    publish(root, records, 'complete')
    print(f'RETURN_FILE={root / "direction_summary.json"}\nREPORT={root / "direction_summary.md"}\nREPLAY_COMPLETE',
          flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('direction',))
    parser.add_argument('--card', type=int, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kvaf-root', type=Path, required=True)
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with matrix.result_lock(args.root):
        execute(args)
