# SPDX-License-Identifier: Apache-2.0
"""Compare host-selected four-row microbatches on the pinned ragged Q4 replay."""
import argparse
from contextlib import contextmanager
import fcntl
from itertools import product
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys

import numpy as np

from microbatch_inputs import BS, SEEDS, MIXES, rows_for
from microbatch_policy import POLICIES, order
from native_li_v2 import _digest
import ragged_matrix as replay
from reporting import atomic_json

GEOMETRY = dict(history=524288, resident=16384, measured_replays=1, warmup=2,
                batch_per_round=4, aic_count=32, post_aiv_count=16, fetch_aiv_count=4,
                fetch_jettys_per_core=1, fetch_inflight_total=1280, fetch_pipeline_depth=4,
                fetch_submit_gap_ticks=0, calls=replay.CALLS, queries=4, topk=2048,
                score_aiv_count=44, serial_get_workers=2)


def fixtures(mode):
    # A full run extends the pilot in place. A fixture's position and therefore
    # its measurement order are identical in both modes, including on resume.
    pilot = [(12, 0, 'figure'), *product((16, 32), (11, 29), MIXES[:3])]
    if mode == 'pilot':
        return pilot
    if mode != 'full':
        raise ValueError(f'Unknown mode {mode}')
    extra = product(BS, SEEDS, MIXES)
    return pilot + [key for key in extra if key not in pilot]


def prepare(bs, seed, mix, policies=POLICIES, *, make_rows=rows_for, planner=order):
    rows = list(make_rows(bs, seed, mix))
    if len(rows) != bs or sorted(r['owner'] for r in rows) != list(range(1, bs + 1)):
        raise ValueError('Expected one immutable row per owner')
    by_owner = {r['owner']: r for r in rows}
    union = sum(len(np.unique(np.concatenate(r['expected_topk']))) for r in rows)
    fixture_hash = replay.fixture_key(rows)
    specs = {}
    arrival = [int(r['owner']) for r in rows]
    for policy in ('serial', *policies):
        ordered = rows if policy == 'serial' else list(planner(rows, policy))
        owners = [int(r['owner']) for r in ordered]
        if (sorted(owners) != sorted(by_owner) or
                any(r is not by_owner[r['owner']] for r in ordered)):
            raise ValueError('A policy must return a permutation of the same rows')
        sizes = [int(r['length']) for r in ordered]
        specs[policy] = dict(bs=bs, seed=seed, mix=mix, fixture_key=fixture_hash, owners=owners,
                             input_owners=arrival,
                             row_lengths=sizes, row_misses=[len(r['expected_unique_get']) for r in ordered],
                             row_estimated_get=[int(r['estimated_get']) for r in ordered],
                             row_target_rates=[int(r['target_rate']) for r in ordered],
                             row_resident=[bool(r['fully_resident']) for r in ordered],
                             score_tiles=[(n + 127) // 128 if n > 2048 else 0 for n in sizes],
                             union_per_call=union)
    return specs


def worker_rows(spec):
    """Keep model inputs, output rows and backing slots in the same arrival layout."""
    if spec.get('input_fixture') == 'original-ragged-D':
        from de_direction import worker_rows as direction_rows
        return direction_rows(spec)
    make_rows, planner = rows_for, order
    if spec.get('input_fixture') == 'section53':
        import section53_inputs
        make_rows, planner = section53_inputs.rows_for, section53_inputs.order
    rows = list(make_rows(spec['bs'], spec['seed'], spec['mix']))
    planned = rows if spec['arm'] == 'serial' else planner(rows, spec['microbatch_policy'])
    if (replay.fixture_key(rows) != spec['fixture_key'] or
            [r['owner'] for r in rows] != spec['input_owners'] or
            [r['owner'] for r in planned] != spec['owners'] or
            [r['estimated_get'] for r in planned] != spec['row_estimated_get'] or
            [r['target_rate'] for r in planned] != spec['row_target_rates'] or
            [r['fully_resident'] for r in planned] != spec['row_resident']):
        raise ValueError('Worker and controller fixture or schedule differs')
    return rows


def scheduled_counts(misses_per_call, spec):
    """The fused oracle verifies in original output-slot order. Report by scheduled owner."""
    index = {owner: i for i, owner in enumerate(spec['input_owners'])}
    positions = [index[owner] for owner in spec['owners']]
    if any(len(counts) != len(positions) for counts in misses_per_call):
        raise ValueError('Incomplete per-owner GET receipt')
    return [[counts[i] for i in positions] for counts in misses_per_call]


def schedule(specs, fixture_index, policies=POLICIES):
    """Rotate measurement position, then reverse the *distinct* arms in block 2."""
    groups = {}
    for policy in policies:
        groups.setdefault(tuple(specs[policy]['owners']), []).append(policy)
    arms = [('serial', 'native'), *(('fused', group[0]) for group in groups.values())]
    shift = fixture_index % len(arms)
    arms = arms[shift:] + arms[:shift]
    for block, sequence in ((1, arms), (2, reversed(arms))):
        for position, (arm, policy) in enumerate(sequence, 1):
            aliases = groups[tuple(specs[policy]['owners'])][1:] if arm == 'fused' else []
            yield block, position, arm, policy, aliases


def load_products(root, sdk):
    checkout = sdk.parents[1]
    entry = checkout / 'tests/operators/lifetch/support/ragged_matrix.py'
    output = root / 'products.json'
    # build_products imports kvip.runtime.build from the existing SDK checkout.
    subprocess.run([sys.executable, '-B', str(entry), 'build', '--kvaf-root', str(sdk),
                    '--output', str(output)], cwd=checkout, check=True,
                   env=dict(os.environ, PYTHONPATH=os.pathsep.join(
                       (str(entry.parent), str(checkout / 'python'), os.environ.get('PYTHONPATH', '')))))
    products = json.loads(output.read_text())
    provider = (root / 'li-v2-provider.txt').read_text().strip()
    files = dict(products, li_v2_provider=provider, li_v2_bridge=os.environ['CACHEOS_LI_V2_BRIDGE'],
                 cpu_service=sdk / 'build-cpu/runtime/kvaf_cpu_service',
                 get_kernel=sdk / 'build-npu/bin/kvaf_execute_batch_get_kernels.o',
                 put_kernel=sdk / 'build-npu/bin/kvaf_execute_batch_put_kernels.o')
    lidu = checkout / 'csrc/operators/lidu'
    for base, pattern in ((lidu / 'torch_extension', '*/_C*.so'),
                          (lidu / '_custom_opp/vendors', '**/*'),
                          (sdk / 'build-npu/python/kvaf', '**/*.so*'),
                          (sdk / 'build-npu/runtime', '**/*.so*')):
        for path in sorted(base.glob(pattern)):
            if path.is_file() and ('.so' in path.name or path.suffix in ('.o', '.json', '.bin')):
                files[str(path.relative_to(checkout))] = path
    hashes = {k: _digest(v) for k, v in files.items()}
    return products, dict(products=products, product_hashes=hashes,
                          li_v2_provider=provider, kvaf_root=str(sdk))


def check(item, ident):
    if any(item.get(k) != v for k, v in ident.items()):
        raise ValueError(f"Foreign checkpoint for {ident['case']} block {ident['block']} {ident['arm']}/{ident['policy']}")
    replay.check(item, dict(ident, target_pct='per-owner'), ident['arm'])
    if ident['arm'] == 'serial':
        if (item.get('li_v2_provider_sha256') != ident['product_hashes']['li_v2_provider'] or
                item.get('li_v2_provider') != ident['products_provider']):
            raise ValueError('Serial LI provider differs from the hashed preflight library')
    else:
        expected = [ident['input_owners'].index(owner) for owner in ident['owners']]
        if item['graph_row_to_fixture_row'] != expected or item['graph_row_owners'] != ident['owners']:
            raise ValueError('Fused graph owner order differs from the requested schedule')
    gets = sum(item['misses_per_call'][0])
    if (item['actual_gets_per_call'] != gets or
            item['actual_miss_pct'] != 100 * gets / ident['union_per_call']):
        raise ValueError('Unverified realized miss summary')


def measure(root, sdk, prefix, base, products, spec, block, position, arm, policy):
    bs, seed, mix = (spec[k] for k in ('bs', 'seed', 'mix'))
    case = f'bs{bs}-seed{seed}-{mix}'
    folder = root / case / f'block{block}' / f'{arm}-{policy}'
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / 'verified.json'
    ident = dict(base, **spec, case=case, rate='per-owner', block=block, position=position,
                 arm=arm, policy=policy, microbatch_policy=policy, source_receipt=str(path), alias_of=None)
    label = f'{case} block={block} position={position} arm={arm}/{policy}'
    if path.is_file():
        item = json.loads(path.read_text())
        check(item, ident)
        print(f'REUSED {label} file={path}', flush=True)
        return item
    print(f'CASE_BEGIN {label}', flush=True)
    worker = replay.run_new_arm(sdk, prefix, folder, root, ident, products)
    gets = sum(worker['misses_per_call'][0])
    item = dict(ident, **worker, actual_gets_per_call=gets,
                actual_miss_pct=100 * gets / spec['union_per_call'])
    check(item, ident)
    atomic_json(path, item)
    print(f"CHECK {label} TopK/KV/Index=PASS actual_GETs={gets} "
          f"graph_us={item['graph_mean_us']:.3f} LI_us={item['LI_mean_us']:.3f} "
          f"tail_us={item['tail_mean_us']:.3f} file={path}", flush=True)
    return item


def publish(root, records, mode, status):
    from microbatch_report import write
    path = root / f'microbatch_{mode}_results.json'
    atomic_json(path, dict(mode=mode, status=status, results=records))
    write(root, records, mode)
    return path


def execute(args):
    root, sdk, mode = args.root.resolve(), args.kvaf_root.resolve(), args.mode
    prefix = replay.cpu_prefix()
    products, native = load_products(root, sdk)
    base = dict(test_sha=os.environ['RAGGED_TEST_SHA'], main_sha=os.environ['RAGGED_MAIN_SHA'],
                physical_npu=args.card, device=int(os.environ['RAGGED_DEVICE']), host=socket.gethostname(),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(), cpu_binding=prefix,
                geometry=GEOMETRY,
                products_provider=native['li_v2_provider'], product_hashes=native['product_hashes'])
    identity = root / 'microbatch_session.json'
    session = dict(base, native=native)
    if identity.exists() and session != json.loads(identity.read_text()):
        raise ValueError(f'Card, boot, checkout, geometry or products changed since {identity}')
    atomic_json(identity, session)
    records = []
    jobs = fixtures(mode)
    print(f"CONFIG mode={mode} fixtures={len(jobs)} physical_NPU={args.card} "
          f"AIV=44+16+4 batch_per_round=4 graph_calls={replay.CALLS} blocks=2 warmup_graphs=2 "
          f"serial_GET_workers=2 policy_preparation=host_before_graph", flush=True)
    try:
        for index, (bs, seed, mix) in enumerate(jobs):
            specs = prepare(bs, seed, mix)
            for block, position, arm, policy, aliases in schedule(specs, index):
                spec = specs['serial' if arm == 'serial' else policy]
                source = measure(root, sdk, prefix, base, products, spec, block, position, arm, policy)
                records.append(source)
                for alias in aliases:
                    # One observed graph, multiple labels for the identical permutation.
                    records.append(dict(source, policy=alias, microbatch_policy=alias, alias_of=policy))
                    print(f"ALIAS {source['case']} block={block} fused/{alias}=fused/{policy} "
                          f"file={source['source_receipt']}", flush=True)
            publish(root, records, mode, 'in_progress')
            from microbatch_clocks import collect
            collect(root, sdk, prefix, base, products, specs, index)
    except BaseException:
        try:
            publish(root, records, mode, 'interrupted')
        except Exception as error:
            print(f'Could not refresh partial report: {error}', file=sys.stderr, flush=True)
        raise
    path = publish(root, records, mode, 'complete')
    print(f'RETURN_FILE={path}\nREPORT={root / f"microbatch_{mode}_summary.md"}\nREPLAY_COMPLETE', flush=True)


@contextmanager
def result_lock(root):
    root.mkdir(parents=True, exist_ok=True)
    with (root / 'microbatch.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('pilot', 'full'))
    parser.add_argument('--card', type=int, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kvaf-root', type=Path, required=True)
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with result_lock(args.root):
        execute(args)
