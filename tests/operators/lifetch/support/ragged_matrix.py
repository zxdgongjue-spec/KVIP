# SPDX-License-Identifier: Apache-2.0
"""Paired mixed-length replay. Only the worker process opens the selected NPU."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
from types import SimpleNamespace

import numpy as np

from ragged_hbm import before_attempt
from ragged_inputs import build_cases, case_input
from reporting import atomic_json

SUPPORT = Path(__file__).resolve().parent
RATES = (5, 10, 15, 20)
CALLS = 10
WORKER_HBM_OOM = 75


def schedule():
    for rate in RATES:
        for name in 'ABC':
            for block, arms in ((1, ('serial', 'fused')), (2, ('fused', 'serial'))):
                for arm in arms:
                    yield name, rate, block, arm
        paired = [('D', 'serial'), ('D', 'fused'), ('E', 'fused'), ('E', 'serial')]
        for block, entries in ((1, paired), (2, reversed(paired))):
            for name, arm in entries:
                yield name, rate, block, arm
        for block, names in ((1, 'DE'), (2, 'ED')):
            for name in names:
                yield name, rate, block, 'clocks'


def fixture_key(rows):
    """Hash every variable input in canonical owner order, independent of row scheduling."""
    h = hashlib.sha256()

    def add(array):
        a = np.ascontiguousarray(array)
        h.update(repr((a.dtype.str, a.shape)).encode() + b'\0')
        h.update(a.tobytes())

    for row in sorted(rows, key=lambda r: r['owner']):
        add(np.asarray([row['owner'], row['source_id'], row['length']], dtype='<i8'))
        for field in ('abc', 'query_ends', 'page_table', 'key4', 'hot_slot_to_token',
                      'lru_candidate_slots', 'expected_unique_get'):
            add(row[field])
        for winners in row['expected_topk']:
            add(winners)
    return h.hexdigest()


def prepare(root):
    directory = root / 'inputs'
    directory.mkdir(exist_ok=True)
    archive = directory / 'q4_inputs.npz'
    if not archive.exists():
        temp = directory / 'building.npz'
        build_cases.build(temp)
        temp.replace(archive)
    manifest = json.loads((case_input.HERE / 'miss_counts.json').read_text())
    receipts = {}
    for spec in manifest:
        name, rate = spec['case'], spec['target_pct']
        rows = list(case_input.rows(name, rate, archive_dir=directory))
        if [len(row['expected_unique_get']) for row in rows] != spec['row_misses']:
            raise ValueError(f'Fixture GET mismatch for {name}/{rate}')
        receipts[name, rate] = dict(**spec, fixture_key=fixture_key(rows), owners=[r['owner'] for r in rows])
    for rate in RATES:
        d, e = receipts['D', rate], receipts['E', rate]
        if d['fixture_key'] != e['fixture_key'] or d['owners'] == e['owners']:
            raise ValueError(f'D/E require identical inputs by owner and different ordering at {rate}%')
    return receipts


def check(result, spec, arm):
    if (result['correctness'] != 'PASS' or result['graph_calls'] != CALLS or result['checked_calls'] != CALLS or
            result['checked_rows'] != CALLS * spec['bs'] or result['checked_queries'] != 4 * CALLS * spec['bs'] or
            result['misses_per_call'] != [spec['row_misses']] * CALLS):
        raise ValueError(f"Incomplete correctness receipt: {spec['case']}/{spec['target_pct']}/{arm}")
    if arm == 'serial' and (result.get('serial_li_version') != 'QuantLightningIndexerV2' or
                            result['li_v2_launches'] != CALLS or result['serial_get_workers'] != 2 or
                            not result['li_v2_provider_sha256']):
        raise ValueError('Unexpected strong serial LI or GET implementation')
    if arm == 'clocks':
        keys = ('first_get_us', 'last_cq_us', 'get_to_cq_us')
        if not (0 < result['first_get_us'] <= result['last_cq_us']) or result['phase_diagnostic_calls'] != CALLS:
            raise ValueError('Incomplete D/E device clocks')
    else:
        keys = ('graph_mean_us', 'LI_mean_us', 'tail_mean_us')
        if (result['measured_replays'] != 1 or len(result['graph_event_us']) != 1 or
                not math.isclose(result['graph_event_us'][0] / CALLS, result['graph_mean_us'], rel_tol=1e-5)):
            raise ValueError('Expected one timed graph containing ten independent calls')
    if any(not math.isfinite(result[k]) or result[k] <= 0 for k in keys):
        raise ValueError(f'Invalid measurement: {keys}')


def cpu_prefix():
    paths = sorted(Path('/sys/devices/system/node').glob('node[0-9]*'), key=lambda p: (p.name != 'node3', p.name))
    for path in paths:
        if not (path / 'cpulist').is_file():
            continue
        node, cpus = path.name[4:], (path / 'cpulist').read_text().strip()
        for cmd in (['numactl', f'--cpunodebind={node}', f'--membind={node}'], ['taskset', '-c', cpus]):
            if shutil.which(cmd[0]) and subprocess.run(cmd + ['true'], capture_output=True).returncode == 0:
                return cmd
    return []


@contextmanager
def local_service(sdk, prefix, folder):
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        port = sock.getsockname()[1]
    cmd = [*prefix, str(sdk / 'build-cpu/runtime/kvaf_cpu_service'), '--listen', '127.0.0.1',
           '--port', str(port), '--memory-page-mode', 'thp']
    if os.environ.get('KVAF_CPU_UB_DEVICE'):
        cmd += ['--ub-device', os.environ['KVAF_CPU_UB_DEVICE']]
    log = folder / 'cpu.log'
    with log.open('wb') as f:
        proc = subprocess.Popen(cmd, stdout=f, stderr=subprocess.STDOUT)
        try:
            for _ in range(300):
                if proc.poll() is not None:
                    raise RuntimeError(f'Local KVAF service exited {proc.returncode}: {log}')
                if f'LISTEN address=127.0.0.1 port={port}'.encode() in log.read_bytes():
                    break
                time.sleep(0.1)
            else:
                raise RuntimeError(f'Local KVAF service startup timed out: {log}')
            yield f'127.0.0.1:{port}'
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()


def worker(args):
    spec = json.loads(args.job.read_text())
    root = Path(spec['root'])
    folder = args.job.parent
    if 'microbatch_policy' in spec:
        from microbatch_matrix import worker_rows
        rows = worker_rows(spec)
    else:
        rows = list(case_input.rows(spec['case'], spec['rate'], archive_dir=root / 'inputs'))
        if fixture_key(rows) != spec['fixture_key'] or [r['owner'] for r in rows] != spec['owners']:
            raise ValueError('Worker and controller input identity differs')
    p = spec['products']
    cfg = SimpleNamespace(
        device=int(os.environ['RAGGED_DEVICE']), kvaf_root=Path(spec['kvaf_root']), kvaf_server=spec['server'],
        library=p['fused_library'], diag_library=p['diagnostic_library'], calibration_library=p['calibration_library'],
        batch=len(rows), history=524288, resident=16384, measured_replays=1, warmup=2,
        batch_per_round=4, aic_count=32, post_aiv_count=16, fetch_aiv_count=4, fetch_jettys_per_core=1,
        fetch_inflight_total=1280, fetch_pipeline_depth=4, fetch_submit_gap_ticks=0)
    if 'microbatch_policy' in spec:
        if any(getattr(cfg, k) != v for k, v in spec['geometry'].items() if hasattr(cfg, k)):
            raise ValueError('Worker replay geometry differs from controller receipt')
        if spec['arm'] in ('fused', 'clocks'):
            cfg.scheduled_owners = spec['owners']
    if spec['arm'] == 'serial':
        from ragged_serial import run
    elif spec['arm'] == 'clocks':
        from ragged_fused import run_diagnostic as run
    else:
        from ragged_fused import run
    try:
        result = run(cfg, rows, folder)
    except Exception as error:
        import torch
        if isinstance(error, torch.OutOfMemoryError) and 'npu out of memory' in str(error).lower():
            traceback.print_exc()
            raise SystemExit(WORKER_HBM_OOM) from None
        raise
    if 'microbatch_policy' in spec and spec['arm'] in ('fused', 'clocks'):
        from microbatch_matrix import scheduled_counts
        result['misses_per_call'] = scheduled_counts(result['misses_per_call'], spec)
    atomic_json(folder / 'worker.json', result)


def run_arm_process(sdk, prefix, folder, job_fields):
    """On uncertain setup DMA, stop the CPU peer before releasing the worker."""
    job = folder / 'job.json'
    parent, child = socket.socketpair()
    proc = None
    with parent, child:
        try:
            with local_service(sdk, prefix, folder) as server:
                atomic_json(job, dict(job_fields, server=server))
                fd = child.fileno()
                with (folder / 'worker.log').open('wb') as stream:
                    proc = subprocess.Popen(
                        [sys.executable, '-B', __file__, 'worker', '--job', str(job)],
                        stdout=stream, stderr=subprocess.STDOUT, cwd=folder, start_new_session=True,
                        pass_fds=(fd,), env=dict(os.environ, RAGGED_SEED_GUARD_FD=str(fd)))
                child.close()
                # A successful worker never writes to this socket. EOF is
                # sufficient; there is no polling during graph capture/replay.
                message = parent.recv(1)
                if message == b'':
                    return proc.wait()
            # local_service has stopped and reaped the peer before this ACK.
            if message != b'!':
                raise RuntimeError(f'Unexpected seed guard message {message!r}')
            parent.sendall(b'K')
            proc.wait(timeout=15)
            return 70  # An uncertain PUT cannot yield a successful receipt or HBM retry.
        finally:
            if proc is not None and proc.poll() is None:
                proc.kill()
                proc.wait()


def run_new_arm(sdk, prefix, folder, root, ident, products):
    """Each attempt owns its worker and local KVAF process, outside the timed graph."""
    log = folder / 'worker.log'
    receipt = folder / 'worker.json'
    for attempt in (1, 2):
        before = before_attempt(card=ident['physical_npu'], device=ident['device'], batch=ident['bs'], arm=ident['arm'])
        receipt.unlink(missing_ok=True)
        fields = dict(**ident, root=str(root), kvaf_root=str(sdk), products=products)
        code = run_arm_process(sdk, prefix, folder, fields)
        if code == 0:
            result = json.loads(receipt.read_text())
            if 'hbm_min_free_gib' in ident:
                from ragged_hbm import GIB, _probe
                after = _probe(ident['physical_npu'], ident['device'])
                floor = ident['hbm_min_free_gib'] * GIB
                if min(before[0], after[0]) < floor or before[1] != after[1]:
                    raise RuntimeError(f'{ident["case"]} {ident["arm"]}: HBM outside measurement '
                                       f'guard before/after={before}/{after}; replay this arm on an idle card')
                result.update(hbm_free_before=before[0], hbm_free_after=after[0], hbm_total=after[1])
            return result
        receipt.unlink(missing_ok=True)
        if code == WORKER_HBM_OOM and attempt == 1:
            saved = folder / f'worker.oom.{time.time_ns()}.log'
            log.rename(saved)
            print(f'RETRY_HBM physical_NPU={ident["physical_npu"]} case={ident["case"]} '
                  f'miss={ident["rate"]} block={ident["block"]} arm={ident["arm"]} log={saved}', flush=True)
            continue
        print('\n'.join(log.read_text(errors='replace').splitlines()[-22:]), file=sys.stderr)
        raise RuntimeError(f'{ident["case"]}/{ident["rate"]}/{ident["arm"]} failed ({code}); log={log}')


def execute(args):
    root, sdk = args.root.resolve(), args.kvaf_root.resolve()
    root.mkdir(parents=True, exist_ok=True)
    fixtures = prepare(root)
    prefix = cpu_prefix()
    base = dict(test_sha=os.environ['RAGGED_TEST_SHA'], main_sha=os.environ['RAGGED_MAIN_SHA'],
                physical_npu=args.card, host=socket.gethostname(),
                boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                device=int(os.environ['RAGGED_DEVICE']), cpu_binding=prefix)
    products_path = root / 'products.json'
    # Native build helpers must run inside the checkout that produced this SDK.
    build_entry = sdk.parents[1] / 'tests/operators/lifetch/support/ragged_matrix.py'
    subprocess.run([sys.executable, '-B', str(build_entry), 'build', '--kvaf-root', str(sdk),
                    '--output', str(products_path)], check=True,
                   env=dict(os.environ, PYTHONPATH=str(build_entry.parent) + os.pathsep + os.environ.get('PYTHONPATH', '')))
    products = json.loads(products_path.read_text())
    sources = [(Path(path), sha, serial_only) for env, sha, serial_only in (
        ('RAGGED_GUARDED_ORIGIN', 'd12162ac0ae01bbb30802863d641c607e5eb6f04', False),
        ('RAGGED_REPLAY_ORIGIN', 'fa0f44b50bf480702331177a887d34171601e6f8', False),
        ('RAGGED_SERIAL_ORIGIN', '4bee2640d08e0f4ef25cad4ae781a6f929b3e36c', True),
    ) if (path := os.environ.get(env))]
    provider = provider_digest = None
    if sources:
        from native_li_v2 import _digest
        provider = (root / 'li-v2-provider.txt').read_text()
        provider_digest = _digest(provider)
    results = []
    print(f'CONFIG physical_NPU={args.card} test={base["test_sha"]} main={base["main_sha"]} '
          f'AIV=44+16+4 batch_per_round=4 cases=ABCDE target_miss_pct=5,10,15,20 calls_per_graph={CALLS} '
          f'blocks=2 warmup_graphs=2 serial_GET_workers=2 CPU_binding={prefix}', flush=True)
    for name, rate, block, arm in schedule():
        spec = fixtures[name, rate]
        ident = dict(**base, case=name, rate=rate, block=block, arm=arm, fixture_key=spec['fixture_key'],
                     owners=spec['owners'], bs=spec['bs'])
        folder = root / name / f'miss{rate:02d}' / f'block{block}' / arm
        folder.mkdir(parents=True, exist_ok=True)
        verified = folder / 'verified.json'
        archived = None
        for source, sha, serial_only in sources:
            if verified.is_file() or (serial_only and arm != 'serial'):
                continue
            prior = source / folder.relative_to(root) / 'verified.json'
            if not prior.is_file():
                continue
            old = json.loads(prior.read_text())
            job = json.loads(prior.with_name('job.json').read_text())
            prior_ident = dict(ident, test_sha=sha)
            if (not all(old.get(k) == v for k, v in prior_ident.items()) or job.get('kvaf_root') != str(sdk)
                    or job.get('products') != products):
                continue
            if arm == 'serial' and (old.get('li_v2_provider') != provider or
                                    old.get('li_v2_provider_sha256') != provider_digest):
                continue
            check(old, spec, arm)
            archived = old | {'source_receipt': str(prior)}
            print(f'REUSED {name} miss={rate} block={block} arm={arm} file={prior}', flush=True)
            break
        if archived is not None:
            item = archived
        elif verified.is_file():
            item = json.loads(verified.read_text())
            if any(item[k] != v for k, v in ident.items()):
                raise ValueError(f'Foreign checkpoint {verified}')
            check(item, spec, arm)
            print(f'REUSED {name} miss={rate} block={block} arm={arm}', flush=True)
        else:
            print(f'CASE_BEGIN {name} BS={spec["bs"]} miss={rate} block={block} arm={arm}', flush=True)
            item = dict(**ident, **run_new_arm(sdk, prefix, folder, root, ident, products))
            check(item, spec, arm)
            atomic_json(verified, item | {'actual_miss_pct': 100 * sum(map(sum, item['misses_per_call'])) /
                                          (CALLS * spec['union']), 'union_per_call': spec['union'],
                                          'actual_gets_per_call': sum(item['misses_per_call'][0])})
            item = json.loads(verified.read_text())
            metrics = ('first_get_us', 'last_cq_us') if arm == 'clocks' else ('graph_mean_us','LI_mean_us','tail_mean_us')
            print(f'CHECK {name} miss={rate} block={block} {arm} TopK/KV/Index=PASS '
                  f'actual_miss_pct={item["actual_miss_pct"]:.5f} ' +
                  ' '.join(f'{k}={item[k]:.2f}' for k in metrics), flush=True)
        results.append(item)
    from ragged_report import write_report
    write_report(root, results)
    path = root / 'ragged_q4_results.json'
    atomic_json(path, dict(**base, results=results))
    print(f'RETURN_FILE={path}\nREPORT={root / "summary.md"}\nREPLAY_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest='mode', required=True)
    matrix = subs.add_parser('matrix')
    matrix.add_argument('--card', type=int, required=True)
    matrix.add_argument('--root', type=Path, required=True)
    matrix.add_argument('--kvaf-root', type=Path, required=True)
    b = subs.add_parser('build')
    b.add_argument('--kvaf-root', type=Path, required=True)
    b.add_argument('--output', type=Path, required=True)
    w = subs.add_parser('worker')
    w.add_argument('--job', type=Path, required=True)
    args = parser.parse_args()
    if args.mode == 'matrix':
        def stop(signum, frame):
            raise SystemExit(128 + signum)
        signal.signal(signal.SIGTERM, stop)
        execute(args)
    elif args.mode == 'worker':
        worker(args)
    else:
        from ragged_build import build_products
        atomic_json(args.output, build_products(args.kvaf_root))
