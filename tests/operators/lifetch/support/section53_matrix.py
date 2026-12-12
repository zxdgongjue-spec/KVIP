# SPDX-License-Identifier: Apache-2.0
"""Paired tests of the components of the length and estimated-miss policy."""
import argparse
from functools import partial
import json
import os
from pathlib import Path
import signal
import socket
from statistics import mean

import microbatch_matrix as matrix
from native_li_v2 import _digest
from ragged_hbm import HBMProbeTimeout
from reporting import atomic_json
import section53_inputs as inputs


def prepare(key):
    specs = matrix.prepare(*key, policies=inputs.POLICIES, make_rows=inputs.rows_for,
                           planner=inputs.order)
    for spec in specs.values():
        spec['input_fixture'] = 'section53'
    return specs


def attach_stage_times(record, library):
    """Measure time until offloaded rows produce scores and finish postprocessing."""
    receipt = Path(record['source_receipt'])
    path = receipt.with_name('fused_stages.json')
    digest = _digest(path)
    if 'stage_sha256' in record and record['stage_sha256'] != digest:
        raise ValueError(f'Stage timestamps changed at {path}')
    trace = json.loads(path.read_text())
    mhz = trace['counter_clock_mhz']
    if (trace['library'] != str(library) or mhz != record['counter_clock_mhz'] or mhz <= 0
            or trace['graph_row_to_fixture_row'] != record['graph_row_to_fixture_row']
            or len(trace['invocations']) != matrix.replay.CALLS):
        raise ValueError(f'Foreign stage trace at {path}')
    scores, plans = [], []
    for i, call in enumerate(trace['invocations']):
        rows = call['rows']
        if (call['origin'] != 'first_li_score_begin' or call['unit'] != 'ticks'
                or [r['misses'] for r in rows] != record['row_misses']
                or [r['visible'][-1] for r in rows] != record['row_lengths']
                or call['LI_us'] != record['LI_samples_us'][i]
                or call['tail_us'] != record['tail_samples_us'][i]):
            raise ValueError(f'Stage trace differs for {path}, call {i + 1}')
        active = [r for r in rows if r['misses'] > 0]
        origin = call['origin_ticks']
        scores.append(mean((r['score_ready_ticks'] - origin) / mhz for r in active))
        plans.append(mean((r['last_post_done_ticks'] - origin) / mhz for r in active))
    record.update(stage_path=str(path), stage_sha256=digest, mean_active_score_ready_us=mean(scores),
                  mean_active_plan_done_us=mean(plans))
    atomic_json(receipt, record)


def reuse_serial(origin, root, session, spec, block, position):
    base = {k: v for k, v in session.items() if k != 'native'}
    key = f"bs{spec['bs']}-seed{spec['seed']}-{spec['mix']}"
    rel = Path(key) / f'block{block}' / 'serial-native' / 'verified.json'
    prior, dest = origin / rel, root / rel
    if dest.exists() or not prior.is_file():
        return
    old_revision = 'afeb4d302a615d6458c46c38dc9b70baf759e142'
    ident = dict(base, **spec, test_sha=old_revision, case=key, rate='per-owner', block=block,
                 position=position, arm='serial', policy='native', microbatch_policy='native',
                 source_receipt=str(prior), alias_of=None)
    try:
        old_session = json.loads((origin / 'section53_session.json').read_text())
        if old_session != dict(session, test_sha=old_revision):
            raise ValueError('session differs')
        old = json.loads(prior.read_text())
        matrix.check(old, ident)
        floor = base['hbm_min_free_gib'] * 2**30
        if min(old['hbm_free_before'], old['hbm_free_after']) < floor:
            raise ValueError('archived HBM below the current floor')
    except (OSError, KeyError, ValueError, TypeError) as exc:
        print(f'SKIP_ARCHIVED_SERIAL file={prior} reason={exc}', flush=True)
        return
    imported = dict(old, test_sha=base['test_sha'], source_receipt=str(dest),
                    measured_test_sha=old_revision, archived_source_receipt=str(prior),
                    archived_source_sha256=_digest(prior))
    atomic_json(dest, imported)
    print(f'REUSED_SERIAL {key} block={block} file={prior}', flush=True)


def measure_checked(root, sdk, prefix, base, products, spec, block, position, arm, policy):
    # before_attempt handles preflight timeouts within its own deadline.
    # A missing postflight receipt invalidates the graph. A later memory
    # snapshot cannot certify it. measure() only publishes verified.json
    # after both guards, and discards the unverified worker.json on retry.
    for attempt in range(1, 4):
        try:
            return matrix.measure(root, sdk, prefix, base, products, spec, block, position, arm, policy)
        except HBMProbeTimeout as exc:
            if attempt == 3:
                raise
            print(f'RETRY_HBM_PROBE phase=after {exc} BS={spec["bs"]} block={block} position={position} '
                  f'arm={arm}/{policy} discarded_graph=1 retry={attempt}/2', flush=True)


def execute(args):
    from section53_clocks import collect
    from section53_report import publish
    first = getattr(args, 'first_fixture', None)
    fast = getattr(args, 'fast', False)
    if fast:
        if first != 46:
            raise ValueError('--fast requires --first-fixture 46')
        from section53_plan import planned_schedule
        publish = partial(publish, fast=True)
    root, sdk = args.root.resolve(), args.kvaf_root.resolve()
    prefix = matrix.replay.cpu_prefix()
    products, native = matrix.load_products(root, sdk)
    base = dict(experiment='section53', test_sha=os.environ['RAGGED_TEST_SHA'],
                main_sha=os.environ['RAGGED_MAIN_SHA'], physical_npu=args.card,
                device=int(os.environ['RAGGED_DEVICE']), host=socket.gethostname(),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                geometry=matrix.GEOMETRY, hbm_min_free_gib=int(os.environ['RAGGED_MIN_FREE_GIB']),
                products_provider=native['li_v2_provider'], product_hashes=native['product_hashes'],
                cpu_binding=prefix)
    session = dict(base, native=native)
    identity = root / 'section53_session.json'
    if identity.exists() and session != json.loads(identity.read_text()):
        raise ValueError(f'Card, boot, products, admission floor or geometry changed since {identity}')
    atomic_json(identity, session)
    assignments = list(enumerate(inputs.fixtures(args.mode)))
    report_root = root
    if first is not None:
        start_key = {43: (12, 47, 'shuffled'), 46: (16, 11, 'long_high')}[first]
        if (args.mode != 's53-full' or args.card != 4 or getattr(args, 'cards', None)
                or len(assignments) != 99 or assignments[first - 1][1] != start_key):
            raise ValueError('Expected the original 99-fixture section 5.3 matrix on a single NPU4')
        assignments = assignments[first - 1:]
        suffix = '-fast' if fast else ''
        report_root = root / f'fixtures-{first}-99{suffix}'
        report_root.mkdir(exist_ok=True)
        bs, seed, mix = start_key
        print(f'FIXTURE_RANGE={first}..99 of 99 first=bs{bs}-seed{seed}-{mix}', flush=True)
        if fast:
            print('FAST_POLICY_PLAN=1 preserve_full_schedule_positions=1', flush=True)
    elif getattr(args, 'cards', None):
        from section53_partition import partition
        cards = tuple(int(c) for c in args.cards.split(','))
        part = cards.index(args.card) + 1
        assignments = partition(root, args.mode, part, cards, args.controller_revision)
        report_root = root / f'shard-{args.controller_revision}-cards-{args.cards}-part{part}'
        report_root.mkdir(exist_ok=True)
        print(f'SHARD part={part}/2 physical_NPU={args.card} cases={len(assignments)} '
              f'indices_1_based={",".join(str(i + 1) for i, _ in assignments)}', flush=True)
    jobs = [key for _, key in assignments]
    print(f'CONFIG {args.mode} fixtures={len(jobs)} blocks=2 calls_per_graph=10 '
          f'AIV=44+16+4 pipeline_depth=4 READ_credits=1280 comparison=LI-v2-serial-two-workers '
          f'physical_NPU={args.card} paired_HBM_floor_GiB={base["hbm_min_free_gib"]}', flush=True)
    old_root = os.environ.get('RAGGED_S53_SERIAL_ORIGIN')
    records = []
    try:
        for index, key in assignments:
            specs = prepare(key)
            schedule = (planned_schedule(specs, index, key, fast=True) if fast
                        else matrix.schedule(specs, index, inputs.POLICIES))
            for block, position, arm, policy, aliases in schedule:
                spec = specs['serial' if arm == 'serial' else policy]
                if arm == 'serial' and old_root:
                    reuse_serial(Path(old_root), root, session, spec, block, position)
                item = measure_checked(root, sdk, prefix, base, products, spec, block, position, arm, policy)
                if arm == 'fused':
                    attach_stage_times(item, products['fused_library'])
                records.append(item)
                for alias in aliases:
                    records.append(dict(item, policy=alias, microbatch_policy=alias, alias_of=policy))
            publish(report_root, records, args.mode, 'in_progress', jobs)
            clock = collect(root, sdk, prefix, base, products, specs, index)
            if clock and report_root != root:
                link = report_root / clock.name
                if not link.exists():
                    link.symlink_to(Path('..') / clock.name)
    except BaseException:
        publish(report_root, records, args.mode, 'interrupted', jobs)
        raise
    results, report = publish(report_root, records, args.mode, 'complete', jobs)
    print(f'RETURN_FILE={results}\nREPORT={report}', flush=True)
    if getattr(args, 'cards', None):
        from section53_merge import merge_if_ready
        combined = merge_if_ready(root, args.mode, cards, args.controller_revision)
        if combined:
            print(f'COMBINED_JSON={combined[0]}\nCOMBINED_REPORT={combined[1]}', flush=True)
    print('REPLAY_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('s53-figure', 's53-pilot', 's53-full'))
    parser.add_argument('--card', type=int, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kvaf-root', type=Path, required=True)
    parser.add_argument('--cards', help='Pair of physical NPUs sharing the fixture matrix')
    parser.add_argument('--controller-revision', help='Revision of the split orchestration')
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument('--after-b16-42', dest='first_fixture', action='store_const', const=43)
    continuation.add_argument('--first-fixture', type=int, choices=(43, 46),
                              help='Continue the matrix with the original forward/reverse arm orders')
    parser.add_argument('--fast', action='store_true', help='Use the reduced policy plan for inputs 46–99')
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with matrix.result_lock(args.root):
        execute(args)
