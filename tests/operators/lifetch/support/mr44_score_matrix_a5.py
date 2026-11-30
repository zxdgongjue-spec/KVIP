# SPDX-License-Identifier: Apache-2.0
"""Compare five Cold scheduling cases to the exact MR41 operators on A5."""

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

from fixed_q4_combo_a5 import (
    FIXED_GROUPS_PER_REQUEST,
    ROOT,
    STAGED_BATCHES,
    case_environment,
    kvaf_service,
    match_counts,
    native_arguments,
    read_arm,
    read_counters,
    read_json,
    write_reports,
)

MR41 = 'ce3968d4bfbb867861c0425d56f7cefb338b19e5'
METRICS = ('kv_ready_us', 'hot_us', 'threshold_us', 'cold_service_us', 'terminal_us',
           'prefetch_per_call', 'final_get_per_call', 'total_get_per_call')


def plan(args):
    pairs = []
    for batch in dict.fromkeys(args.batch or STAGED_BATCHES):
        windows = 2 if batch == 1 else 4
        hot = batch * FIXED_GROUPS_PER_REQUEST.get(batch, 2)
        cold = batch * 16 if batch <= 2 else hot
        common = dict(batch=batch, windows=windows, miss_percent=10,
                      service_lanes=max(2, batch), score_groups=hot, q_policy='last',
                      q_workers=4, prefetch_tokens=1024, prefetch_window_limit=256,
                      hot_kernel='v9_li_kernel' if batch == 16 else 'v9_li_fixed_hot')
        base = dict(common, arm='mr41_default', cold_score_groups=2 * hot if batch == 1 else hot,
                    q_policy='none' if batch == 16 else 'last', q_workers=1 if batch == 16 else 4,
                    cold_kernel='v9_li_kernel_2' if batch == 16 else 'v9_li_fixed_cold',
                    source_commit=MR41)
        active = [cold] * (windows - 1) if batch <= 2 else [cold, cold - batch // 2, cold - batch // 2]
        candidate = dict(common, arm='mr44_score', binding_arm='p2_q1' if batch == 16 else 'fixed_q1',
                         pressure_mode='score_matrix', cold_score_groups=cold, score_reassign=batch >= 4,
                         cold_kernel='v9_li_fixed_cold', expected_cold_score_groups_by_window=active)
        pairs.append(dict(batch=batch, baseline=base, candidate=candidate))
    return dict(mr41_commit=MR41, history=131072, resident=16384, queries_per_request=4, index_heads=32,
                miss_percent=10, seed=43, requested_windows=4, prefetch_tokens=1024,
                prefetch_window_limit=256, prefetch_rank_start=1024, device=args.device,
                warmup=(0 if args.trace_only else args.warmup),
                iterations=(1 if args.trace_only else args.iterations), trace_only=args.trace_only, cases=pairs)


def exact_source(directory, commit=None):
    head = subprocess.check_output(['git', '-C', str(directory), 'rev-parse', 'HEAD'], text=True).strip()
    if commit is not None and head != commit:
        raise ValueError(f'Expected {commit} at {directory}, found {head}')
    if subprocess.check_output(
        ['git', '-C', str(directory), 'status', '--porcelain', '--untracked-files=no'], text=True
    ).strip():
        raise ValueError(f'Expected a clean tracked source at {directory}')
    return head


def compare(base, candidate):
    if base['fixture_sha256'] != candidate['fixture_sha256']:
        raise ValueError('MR41 and candidate used different input fixtures')
    outcome = {key: base[key] for key in ('batch', 'miss_percent', 'windows', 'score_groups')}
    outcome.update(baseline_cold_score_groups=base['cold_score_groups'],
                   candidate_cold_score_groups=candidate['cold_score_groups'])
    for metric in METRICS:
        outcome[f'baseline_{metric}'] = base[metric]
        outcome[f'candidate_{metric}'] = candidate[metric]
        if metric.endswith('_us'):
            outcome[metric.removesuffix('_us') + '_savings_us'] = base[metric] - candidate[metric]
    outcome['kv_ready_savings_percent'] = 100.0 * outcome['kv_ready_savings_us'] / base['kv_ready_us']
    outcome['get_match'] = match_counts(base['counts'], candidate['counts'])
    return outcome


def compare_trace_tokens(baseline, candidate):
    def requests(capture):
        detail = read_json(capture['window_cycles'])
        result = {}
        for row in detail['algorithm']['requests']:
            windows = {window['window']: [] for window in row['windows']}
            for transfer in row['prefetch_transfers']:
                windows[transfer['window']].append(transfer['token'])
            if any(len(windows[w['window']]) != w['posted'] for w in row['windows']):
                raise ValueError('Trace admission identities do not cover every posted token')
            result[row['request']] = windows
        return result

    base, score = map(requests, (baseline, candidate))
    if base.keys() != score.keys() or any(base[row].keys() != score[row].keys() for row in base):
        raise ValueError('Trace prefetch request or window identities differ')
    changed = []
    for row, windows in base.items():
        for window, tokens in windows.items():
            candidate_tokens = score[row][window]
            if sorted(tokens) != sorted(candidate_tokens):
                changed.append(dict(request=row, window=window,
                                    baseline_only=sorted(set(tokens) - set(candidate_tokens)),
                                    candidate_only=sorted(set(candidate_tokens) - set(tokens))))
    return dict(changed_request_windows=changed, same_tokens=not changed)


def baseline_trace(directory, case, *, launch_case, profiler):
    from fixed_q4_pressure_msprof import STEPS, _export, _label_capture
    from reporting import atomic_json

    raw = directory / 'msprof'
    raw.mkdir(parents=True)
    row = launch_case(case, directory / 'worker', env={'KVIP_FIXED_Q4_PRESSURE_PROFILE': str(raw)}, iterations=1)
    receipt = raw / 'capture.json'
    check = read_json(receipt)
    if (check.get('correctness') != 'PASS' or check.get('status') != dict.fromkeys(STEPS, 0)
            or check.get('scope') != 'warmed_eager_mr41_forward'):
        raise ValueError(f'Unchecked MR41 baseline capture: {receipt}')
    timelines = _export(profiler, raw, directory / 'msprof-export.log')
    detail = read_json(raw / 'window_cycles.json')
    counts = read_counters([{'accounting': {'invocation': 0}, 'algorithm': detail['algorithm']}], case, 1)
    capture = dict(arm=case['arm'], receipt=str(receipt), raw=[str(path) for path in timelines],
                   fixture_sha256=row['fixture_sha256'], library_sha256=row['library_sha256'],
                   source_commit=MR41, source_scopes=False, window_cycles=str(raw / 'window_cycles.json'))
    capture.update(_label_capture(timelines, directory, case['arm'], case, atomic_json))
    atomic_json(directory / 'capture_summary.json', capture)
    if capture.get('attribution') != 'VERIFIED':
        print(f'MR41 trace has no verified stage names, inspect raw CANN timeline: {timelines[0]}', flush=True)
    return capture, row, counts


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mr41-root', type=Path, default=os.environ.get('KVIP_MR41_ROOT'))
    parser.add_argument('--batch', choices=STAGED_BATCHES, type=int, action='append')
    parser.add_argument('--warmup', default=2, type=int)
    parser.add_argument('--iterations', default=5, type=int)
    parser.add_argument('--device', default=os.environ.get('KVIP_A5_DEVICE', '0'), type=int)
    parser.add_argument('--timeout-seconds', default=2400, type=int)
    parser.add_argument('--kvaf-server', default=os.environ.get('KVIP_KVAF_SERVER', '127.0.0.1:28986'))
    parser.add_argument('--output', type=Path, default=os.environ.get('KVIP_AB_OUTPUT', ROOT / 'tests/results/lifetch-score-matrix'))
    parser.add_argument('--trace-only', action='store_true', help='collect one checked scoped msprof forward per arm')
    parser.add_argument('--dry-run', action='store_true')
    args = parser.parse_args(argv)
    if min(args.device, args.warmup) < 0 or min(args.iterations, args.timeout_seconds) <= 0:
        parser.error('device and warmup must be nonnegative; iterations and timeout must be positive')
    try:
        host, port = args.kvaf_server.rsplit(':', 1)
        if not host or not 0 < int(port) <= 65535:
            raise ValueError
    except ValueError:
        parser.error('KVAF server must be HOST:PORT')
    matrix = plan(args)
    if args.dry_run:
        print(json.dumps(matrix, indent=2))
        return 0
    if args.mr41_root is None:
        parser.error('provide --mr41-root or KVIP_MR41_ROOT for the pinned baseline checkout')
    if not os.environ.get('KVIP_KVAF_ROOT'):
        parser.error('set KVIP_KVAF_ROOT to the built shared KVAF checkout')
    baseline = args.mr41_root.resolve()
    exact_source(baseline, MR41)
    candidate = exact_source(ROOT)
    args.kvaf_root = Path(os.environ['KVIP_KVAF_ROOT']).resolve()
    if args.trace_only:
        args.warmup = 0
    sys.path.insert(0, str(ROOT / 'python'))
    from execution import launch
    from reporting import atomic_json
    from workloads import configuration

    def launch_case(case, worker, *, env=None, iterations=1):
        is_mr41 = case['arm'] == 'mr41_default'
        config = configuration(native_arguments(args, case, iterations=iterations))
        options = dict(KVIP_FIXED_Q4_MR41_ROOT=str(baseline) if is_mr41 else None,
                       KVIP_FIXED_Q4_COMBO_ARM=None if is_mr41 else case['binding_arm'],
                       KVIP_LIFETCH_WINDOW_Q=None, KVIP_LARGE_WINDOW_QUERIES_PER_WORKER=None)
        options.update(env or {})
        with case_environment(case, options):
            if launch(config, worker):
                raise RuntimeError(f'Failed arm {case["arm"]}. See {worker / "summary.log"}')
        row = read_arm(worker, case, iterations)
        row['source_commit'] = MR41 if is_mr41 else candidate
        return row

    args.output.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix='mr44-score-matrix.', dir=args.output.resolve()))
    print(f'Run output: {output}', flush=True)
    kvaf = subprocess.check_output(['git', '-C', str(args.kvaf_root), 'rev-parse', 'HEAD'], text=True).strip()
    atomic_json(output / 'manifest.json', dict(matrix, candidate_commit=candidate,
                kvaf_commit=kvaf, mr41_root=str(baseline)))
    if args.trace_only:
        from fixed_q4_pressure_msprof import _profiler_path, collect_arm

        profiler = _profiler_path()
    rows, outcomes = [], []
    libraries = {}
    with kvaf_service(args, output):
        for index, pair in enumerate(matrix['cases']):
            folder = output / f"bs{pair['batch']}" / 'miss10'
            arms = {}
            arm_order = ('baseline', 'candidate') if index % 2 == 0 else ('candidate', 'baseline')
            for label in arm_order:
                case = pair[label]
                directory = folder / case['arm']
                print(f"BS{case['batch']} {case['arm']} W{case['windows']}, "
                      f"{case['score_groups']} Hot/{case['cold_score_groups']} Cold MIX", flush=True)
                if args.trace_only:
                    if label == 'baseline':
                        capture, row, counts = baseline_trace(directory, case, launch_case=launch_case,
                                                              profiler=profiler)
                    else:
                        capture, row, counts = collect_arm(directory, case['arm'], case, launch_case=launch_case,
                                                           profiler=profiler)
                    arms[label] = (capture, row, counts)
                    print(f"msprof: {capture.get('trace', capture['raw'][0])}", flush=True)
                else:
                    row = launch_case(case, directory, iterations=args.iterations)
                    if libraries.setdefault(label, row['library_sha256']) != row['library_sha256']:
                        raise RuntimeError(f'The {label} library changed during the matrix')
                    arms[label] = row
                    rows.append(row)
                    write_reports(output, rows, outcomes)
            if args.trace_only:
                base, base_row, base_counts = arms['baseline']
                score, score_row, score_counts = arms['candidate']
                if base_row['fixture_sha256'] != score_row['fixture_sha256']:
                    raise ValueError('MR41 and candidate trace inputs differ')
                atomic_json(folder / 'trace_comparison.json', dict(baseline=base, candidate=score,
                            fixture_sha256=base_row['fixture_sha256'], get_match=match_counts(base_counts, score_counts),
                            baseline_counts=base_counts, candidate_counts=score_counts,
                            prefetch_admissions=compare_trace_tokens(base, score)))
            else:
                outcome = compare(arms['baseline'], arms['candidate'])
                outcomes.append(outcome)
                write_reports(output, rows, outcomes)
                print(f"KV ready {outcome['baseline_kv_ready_us']:.2f} → {outcome['candidate_kv_ready_us']:.2f} µs, "
                      f"{outcome['kv_ready_savings_percent']:+.2f}% ({outcome['get_match']})", flush=True)
    summary = 'per-batch trace_comparison.json' if args.trace_only else str(output / 'comparison.csv')
    print(f'Completed {len(matrix["cases"])} checked pairs. Summary: {summary}', flush=True)
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
