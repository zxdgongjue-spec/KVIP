# SPDX-License-Identifier: Apache-2.0
"""Same-input comparisons that separate four-row membership, order and lane assignment."""
import json
import math
from pathlib import Path
from statistics import mean

from de_direction_orders import POLICIES

COMPARISONS = (
    ('d_forward', 'd_reverse', '相同的集中分组，重轮提前'),
    ('e_reverse', 'e_forward', '相同的分散分组，重轮提前'),
    ('e_reverse', 'd_forward', '两者均轻轮先，分散改集中'),
    ('e_forward', 'd_reverse', '两者均重轮先，分散改集中'),
    ('d_reverse', 'descending', '相同轮顺序，轮内也改为长到短'),
    ('d_forward', 'descending', '逐请求升序对逐请求降序'),
    ('e_forward', 'd_forward', '原 D/E 两种排法'),
)
METRICS = ('graph_mean_us', 'LI_mean_us', 'tail_mean_us')


def round_stages(path):
    data = json.loads(Path(path).read_text())
    calls = data['invocations']
    mhz = data['counter_clock_mhz']
    if len(calls) != 10 or not math.isfinite(mhz) or mhz <= 0:
        raise ValueError(f'Expected ten calibrated calls in {path}')
    rounds = [[] for _ in range(8)]
    for call in calls:
        origin = call['origin_ticks']
        if call['origin'] != 'first_li_score_begin' or len(call['rows']) != 32:
            raise ValueError(f'Unexpected stage origin or BS in {path}')
        for idx, group in enumerate(rounds):
            rows = call['rows'][4*idx:4*idx+4]
            scored = [r for r in rows if not r['score_skipped']]
            if not scored or any(r['round'] != idx+1 for r in rows):
                raise ValueError(f'Unexpected D/E microbatch in {path}')
            first_ready = min(r['score_ready_ticks'] for r in scored)
            last_ready = max(r['score_ready_ticks'] for r in scored)
            post_start = min(r['first_post_start_ticks'] for r in rows)
            post_end = max(r['last_post_done_ticks'] for r in rows)
            ready_to_post = max(r['first_post_start_ticks'] - r['score_ready_ticks'] for r in scored)
            group.append(((first_ready-origin)/mhz, (last_ready-origin)/mhz, (post_start-origin)/mhz,
                          (post_end-origin)/mhz, ready_to_post/mhz))
    return [tuple(map(mean, zip(*g))) for g in rounds]


def write(root, records):
    root = Path(root)
    table = {(r['batch_miss_pct'], r['block'], r['policy']): r for r in records}
    if len(table) != len(records):
        raise ValueError('Duplicate rate/block/policy')
    lines = [
        '# BS32 变长请求：四行分组与轮序的同卡比较', '',
        'D 把相邻长度放在同一轮，E 把长请求分散。两组均有六轮卸载请求、两轮全驻留请求。'
        'forward 表示归档的轮序：D 先轻后重，E 先重后轻。reverse 只反转前六轮，保留每轮四条请求及其后处理组。'
        'descending 在 D 的重轮优先基础上，轮内也按长度递减。最后八条驻留请求始终保持原位。', '',
        '每个时间为每调用 µs。整图取单次设备 event 除以图内的十次调用；另行采集 LI 和尾部。'
        '每项比较按同一卡、同一 miss 档、同一测试区块配对，正数表示右侧方案更快。', '',
        '| miss | 左侧 → 右侧 | 改动 | 区块 1 整图差 | 区块 2 整图差 | 整图 / LI / 尾部平均差 |',
        '|---:|---|---|---:|---:|---:|'
    ]
    for rate in sorted({k[0] for k in table}):
        for a,b,label in COMPARISONS:
            pairs = [(table.get((rate,i,a)),table.get((rate,i,b))) for i in (1,2)]
            if any(l is None or r is None for l,r in pairs):
                continue
            deltas = [tuple(l[m]-r[m] for m in METRICS) for l,r in pairs]
            avgs = ' / '.join(f'{v:+.2f}' for v in map(mean, zip(*deltas)))
            lines.append(f'| {rate}% | {a} → {b} | {label} | {deltas[0][0]:+.2f} | {deltas[1][0]:+.2f} | {avgs} |')
    clocks = root / 'direction_fetch_clocks.json'
    if clocks.is_file():
        observed = json.loads(clocks.read_text())
        lines += ['', '## 15% miss 的设备 GET 与 CQ', '',
                  '时间从本次调用首个打分核开始计，单位 µs。专用诊断图每块包含十次调用。', '',
                  '| 区块 | 排法 | 首笔 GET 门铃 | 末次成功 CQ 观测 | 两者间隔 |',
                  '|---:|---|---:|---:|---:|']
        for r in sorted(observed['results'], key=lambda x: (x['block'], x['position'])):
            lines.append(f"| {r['block']} | {r['policy']} | {r['first_get_us']:.2f} | "
                         f"{r['last_cq_us']:.2f} | {r['get_to_cq_us']:.2f} |")
    lines += ['', '## 各微批进度', '',
              '各列取十次调用的均值。前四个时间戳从本次调用首个 LI 打分核开始计时。'
              '最后一列是这一轮已出分请求中，行就绪至本行开始后处理的最长间隔。该间隔可能包含多种等待。'
              '后处理时间戳记录准备及发布工作，真实 GET 门铃及成功 CQ 观测另见 15% 档的 direction_fetch_clocks.json。', '',
              '| miss | 区块 | 排法 | 轮 | 请求 owner | 该轮 GET 数 | 首行 / 末行分数就绪 | 最早后处理开始 / 最晚发布完成 | 最长就绪后等待 |',
              '|---:|---:|---|---:|---|---:|---:|---:|---:|']
    for (rate,block,name), rec in sorted(table.items()):
        if name not in POLICIES:
            raise ValueError(f'Unexpected policy {name}')
        for idx, (a,b,c,d,e) in enumerate(round_stages(rec['stage_path'])):
            span = slice(4*idx,4*idx+4)
            owners = ','.join(map(str,rec['owners'][span]))
            count = sum(rec['row_misses'][span])
            lines.append(f'| {rate}% | {block} | {name} | {idx+1} | {owners} | {count} | {a:.2f} / {b:.2f} | {c:.2f} / {d:.2f} | {e:.2f} |')
    out = root / 'direction_summary.md'
    temp = out.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines)+'\n', encoding='utf-8')
    temp.replace(out)
    return out
