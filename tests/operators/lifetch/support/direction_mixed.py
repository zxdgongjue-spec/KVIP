# SPDX-License-Identifier: Apache-2.0
"""Paired short-first / long-first fused graphs on the 85 synthetic Q4 fixtures."""
import argparse
import json
import os
from pathlib import Path
import signal
import socket
from statistics import mean

import microbatch_matrix as matrix
from reporting import atomic_json

POLICIES = ('short', 'long')
FIELDS = ('bs', 'seed', 'mix', 'fixture_key', 'block', 'position', 'policy', 'source_receipt',
          'owners', 'row_lengths', 'row_misses', 'row_resident', 'actual_gets_per_call',
          'actual_miss_pct', 'correctness', 'graph_calls', 'graph_event_us', 'graph_mean_us', 'LI_mean_us', 'tail_mean_us')


def publish(root, records, status, total):
    results = root / 'direction_mixed_results.json'
    report = root / 'direction_mixed_summary.md'
    atomic_json(results, dict(status=status, expected_fixtures=total, unit='us/call',
                              session='direction_mixed_session.json', results=records))
    cases = {}
    for record in records:
        key = (record['bs'], record['seed'], record['mix'])
        cases.setdefault(key, {})[record['block'], record['policy']] = record
    complete = sum(len(cells) == 4 for cells in cases.values())
    lines = ['# 不同长度与 miss 分布下的长短请求优先顺序', '',
             f'已有 {complete}/{total} 组输入完成两个区块，共取得 {len(records)} 次融合图计时。'
             '每个数值为设备 event 时长除以图内十次调用，单位为 µs/调用。', '',
             '可能补取的请求按长度升序（短先）或降序（长先）排列，同长度保持到达顺序。'
             '两者均把全驻留请求按到达顺序放到末尾，随后每四条组一轮。'
             '“分组变化”按每轮 owner 集合比较，忽略轮序和轮内顺序。', '',
             '每格依次为短先 / 长先。正差表示长先耗时较低。两个区块交换执行顺序，'
             '两个完整配对等权计入均值。', '',
             '| BS | 种子 | miss 分布 | 分组变化 | 区块 1 | 区块 2 | 均值 | 短先减长先均值 |',
             '|---:|---:|---|---|---:|---:|---:|---:|']
    for (bs, seed, mix), cells in sorted(cases.items()):
        by_policy = {p: [cells[b, p] for b in (1, 2) if (b, p) in cells] for p in POLICIES}
        values = []
        for b in (1, 2):
            values.append(' / '.join(f"{cells[b, p]['graph_mean_us']:.2f}" if (b, p) in cells else '—'
                                     for p in POLICIES))
        changed = '—'
        if all(by_policy.values()):
            groups = []
            for members in by_policy.values():
                owners = members[0]['owners']
                groups.append({frozenset(owners[i:i+4]) for i in range(0, bs, 4)})
            changed = '有' if groups[0] != groups[1] else '无'
        average = delta = '—'
        if len(cells) == 4:
            short, long = (mean(r['graph_mean_us'] for r in by_policy[p]) for p in POLICIES)
            average = f'{short:.2f} / {long:.2f}'
            delta = f'{short - long:+.2f}'
        lines.append(f'| {bs} | {seed} | {mix} | {changed} | {values[0]} | {values[1]} | {average} | {delta} |')
    lines += ['', '两种排法的每轮请求、实际 GET 数、独立采集的 LI 与尾部时长和设备回执路径均保存在'
              f'[逐次记录]({results.name})。']
    temp = report.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temp.replace(report)
    return results, report


def execute(args):
    root, sdk = args.root.resolve(), args.kvaf_root.resolve()
    prefix = matrix.replay.cpu_prefix()
    products, native = matrix.load_products(root, sdk)
    base = dict(experiment='direction-mixed', test_sha=os.environ['RAGGED_TEST_SHA'],
                main_sha=os.environ['RAGGED_MAIN_SHA'], physical_npu=args.card, device=int(os.environ['RAGGED_DEVICE']),
                host=socket.gethostname(), boot_id=Path('/proc/sys/kernel/random/boot_id').read_text().strip(),
                geometry=matrix.GEOMETRY, cpu_binding=prefix, products_provider=native['li_v2_provider'],
                product_hashes=native['product_hashes'])
    session = dict(base, native=native)
    identity = root / 'direction_mixed_session.json'
    if identity.is_file() and session != json.loads(identity.read_text()):
        raise ValueError(f'Card, boot, checkout, geometry or products changed since {identity}')
    atomic_json(identity, session)
    jobs = matrix.fixtures('full')
    records = []
    print(f'CONFIG mode=direction-mixed physical_NPU={args.card} fixtures={len(jobs)} '
          f'policies=short,long blocks=2 calls_per_graph={matrix.replay.CALLS}', flush=True)
    try:
        for index, (bs, seed, mix) in enumerate(jobs):
            specs = matrix.prepare(bs, seed, mix, policies=POLICIES)
            first = POLICIES if index % 2 == 0 else POLICIES[::-1]
            for block, sequence in enumerate((first, first[::-1]), start=1):
                for position, policy in enumerate(sequence, start=1):
                    verified = matrix.measure(root, sdk, prefix, base, products, specs[policy],
                                              block, position, 'fused', policy)
                    records.append({k: verified[k] for k in FIELDS})
            publish(root, records, 'in_progress', len(jobs))
    except BaseException:
        publish(root, records, 'interrupted', len(jobs))
        raise
    results, report = publish(root, records, 'complete', len(jobs))
    print(f'RETURN_FILE={results}\nREPORT={report}\nREPORT_URI={report.as_uri()}\nREPLAY_COMPLETE', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('direction-mixed',))
    parser.add_argument('--card', type=int, required=True)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--kvaf-root', type=Path, required=True)
    args = parser.parse_args()

    def stop(signum, frame):
        raise SystemExit(128 + signum)

    signal.signal(signal.SIGTERM, stop)
    with matrix.result_lock(args.root):
        execute(args)
