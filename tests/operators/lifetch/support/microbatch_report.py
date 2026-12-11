# SPDX-License-Identifier: Apache-2.0
"""Report paired graph timings for alternate orders of the same microbatch."""
from collections import Counter, defaultdict
import math
from pathlib import Path
from statistics import mean

from microbatch_policy import POLICIES


ARMS = [('serial', 'native'), *(('fused', p) for p in POLICIES)]
# Each tuple names the reference and candidate. Positive deltas favor the candidate.
COMPARISONS = [
    *((('fused', 'native'), ('fused', p)) for p in POLICIES[1:]),
    (('fused', 'short'), ('fused', 'joint')),
    (('fused', 'miss'), ('fused', 'joint')),
    (('fused', 'joint'), ('fused', 'ratio')),
    *((('serial', 'native'), ('fused', p)) for p in POLICIES),
]
METRICS = ('graph_mean_us', 'LI_mean_us', 'tail_mean_us')
ROW_FIELDS = ('row_lengths', 'row_target_rates', 'row_estimated_get', 'row_misses', 'score_tiles')


def _table(header, rows):
    def line(cells):
        return '| ' + ' | '.join(map(str, cells)) + ' |'
    return [line(header), line(['---'] * len(header)), *map(line, rows)]


def _format(values, signed=False):
    if values is None:
        return '—'
    return ' / '.join(format(v, '+.2f' if signed else '.2f') for v in values)


def _two_block_mean(blocks):
    if None in blocks:
        return None
    return tuple(map(mean, zip(*blocks)))


def _name(arm):
    return '串行 native' if arm[0] == 'serial' else arm[1]


def _comparison(left, right):
    return f'{_name(left)} − {_name(right)}'


def _index(records, arms=ARMS):
    fixtures = defaultdict(dict)
    inputs = {}
    for r in records:
        case = (r['bs'], r['mix'], r['seed'])
        arm = (r['arm'], r['policy'])
        block = r['block']
        cell = (block, arm)
        if arm not in arms or block not in (1, 2) or cell in fixtures[case]:
            raise ValueError(f'Invalid or duplicate cell {case}/{cell}')
        if r['correctness'] != 'PASS' or any(
                not math.isfinite(r[field]) or r[field] < 0 for field in METRICS) or r['graph_mean_us'] <= 0:
            raise ValueError(f'Unverified measurement {case}/{cell}')
        owners = r['owners']
        if len(set(owners)) != len(owners) or any(len(r[k]) != r['bs'] for k in ('owners', *ROW_FIELDS)):
            raise ValueError(f'Invalid per-owner inputs {case}/{cell}')
        gets, union = r['actual_gets_per_call'], r['union_per_call']
        if (not 0 <= gets <= union or union == 0 or gets != sum(r['row_misses'])
                or not math.isclose(r['actual_miss_pct'], 100 * gets / union)):
            raise ValueError(f'Invalid realized miss rate {case}/{cell}')
        contents = (r['fixture_key'], union, sorted(zip(owners, *(r[k] for k in ROW_FIELDS))))
        if inputs.setdefault(case, contents) != contents:
            raise ValueError(f'Different fixtures in paired measurements {case}/{cell}')
        source = r.get('alias_of')
        if source is not None and (arm[0] != 'fused' or ('fused', source) not in arms or source == arm[1]):
            raise ValueError(f'Invalid policy alias {case}/{cell}')
        fixtures[case][cell] = r

    for case, cells in fixtures.items():
        for (block, arm), r in cells.items():
            other = cells.get((3 - block, arm))
            if other and r['owners'] != other['owners']:
                raise ValueError(f'Policy order changed between blocks {case}/{arm}')
            if r.get('alias_of') is not None:
                source = cells.get((block, (arm[0], r['alias_of'])))
                if source and (source.get('alias_of') is not None or any(
                        source[k] != r[k] for k in ('owners', 'source_receipt', *METRICS))):
                    raise ValueError(f'Alias does not match its physical replay {case}/{arm}')
    return fixtures


def _classify(deltas, alias):
    if None in deltas:
        return '待配对'
    if alias:
        return '同序复用'
    first, second = (v[0] for v in deltas)
    if first == 0 and second == 0:
        return '持平'
    if first == 0 or second == 0:
        return '一区块持平'
    if first * second < 0:
        return '方向翻转'
    return '均变快' if first > 0 else '均变慢'


def _pair(cells, left, right):
    deltas, aliases = [], []
    for block in (1, 2):
        a, b = cells.get((block, left)), cells.get((block, right))
        if a is None or b is None:
            deltas.append(None)
            continue
        deltas.append(tuple(a[m] - b[m] for m in METRICS))
        aliases.append(left[0] == right[0] and a['source_receipt'] == b['source_receipt'])
    return deltas, _classify(deltas, all(aliases))


def write(root, records, mode):
    """Refresh the mode-specific report atomically, including partial runs."""
    if mode not in ('pilot', 'full'):
        raise ValueError(f'Unknown microbatch mode {mode!r}')
    fixtures = _index(records)
    cells_total = sum(map(len, fixtures.values()))
    replays = sum(r.get('alias_of') is None for cells in fixtures.values() for r in cells.values())
    complete = sum(len(cells) == 2 * len(ARMS) for cells in fixtures.values())
    case_rows, absolute_rows, delta_rows = [], [], []
    groups = defaultdict(list)
    for (bs, mix, seed), cells in sorted(fixtures.items()):
        r = next(iter(cells.values()))
        lengths = r['row_lengths']
        case_rows.append([bs, mix, seed, f'{min(lengths)}–{max(lengths)}', r['union_per_call'],
                          r['actual_gets_per_call'], f"{r['actual_miss_pct']:.3f}", f'{len(cells)}/12'])
        for arm in ARMS:
            samples = [cells.get((i, arm)) for i in (1, 2)]
            if not any(samples):
                continue
            blocks = [tuple(s[m] for m in METRICS) if s else None for s in samples]
            sources = [(s.get('alias_of') or '实测') if s else '—' for s in samples]
            absolute_rows.append([bs, mix, seed, _name(arm), _format(blocks[0]), _format(blocks[1]),
                                  _format(_two_block_mean(blocks)), ' / '.join(sources)])
        for left, right in COMPARISONS:
            deltas, status = _pair(cells, left, right)
            avg = _two_block_mean(deltas)
            groups[bs, mix, left, right].append((status, avg, r['actual_miss_pct']))
            delta_rows.append([bs, mix, seed, _comparison(left, right), _format(deltas[0], True),
                               _format(deltas[1], True), _format(avg, True), status])

    aggregate_rows = []
    for bs, mix in sorted({(bs, mix) for bs, mix, _ in fixtures}):
        for left, right in COMPARISONS:
            group = groups[bs, mix, left, right]
            paired = [(s, values, rate) for s, values, rate in group if values is not None]
            counts = Counter(s for s, _, _ in paired)
            avg = tuple(map(mean, zip(*(v for _, v, _ in paired)))) if paired else None
            rate = mean(rate for _, _, rate in paired) if paired else None
            directions = ' / '.join(str(counts[s]) for s in
                                    ('均变快', '均变慢', '方向翻转', '持平', '一区块持平', '同序复用'))
            aggregate_rows.append([bs, mix, _comparison(left, right), f'{len(paired)}/{len(group)}',
                                   '—' if rate is None else f'{rate:.3f}', _format(avg, True), directions])

    json_name = f'microbatch_{mode}_results.json'
    lines = [
        f'# Q4 变长微批排序实验（{mode}）', '',
        f'已记录 {len(fixtures)} 组输入，其中 {complete} 组的五种融合排序和一条原生顺序串行基线均已完成两个区块。'
        f'{cells_total} 条已校验记录对应 {replays} 次独立图计时，其余 {cells_total - replays} 条复用同序测量。', '',
        '串行基线按原始到达顺序处理整批请求。融合路径把完全驻留的请求稳定地放在末尾，'
        'native 在各分区内保留到达顺序。其余策略只重排前面可能需要 GET 的请求，每四行组成一个微批。'
        'short 按长度升序，miss 按预计 GET 数降序，joint 按长度升序并在同长度内按预计 GET 数降序。'
        'ratio 按预计 GET 数除以 ⌈长度 / 128⌉ 的比值降序，比值相同时短行在前。各策略同优先级保留到达顺序。', '',
        '整图时间取设备 event 时长除以 10，单位为单调用 µs。'
        '融合 LI 是首条打分开始至最后一条分数就绪的时间，尾部是其后至 Post 收齐完成回执的时间。'
        '串行 LI 使用 QuantLightningIndexerV2，尾部为 LIDU 与 KVAF GET 的时长之和。'
        '阶段来自独立诊断。图 5-3 和 BS32 / 种子 11 / 长行高 miss 额外采集首个 GET 门铃与末次成功 CQ 观测。'
        '对应的两区块结果分别见 bs12-seed0-figure_paired_fetch_clocks.json 与 bs32-seed11-long_high_paired_fetch_clocks.json。', '',
        '调度器使用捕图前提供的长度与预计 GET 数。在构造输入时，每条非完全驻留请求的预计 GET 数取 3,200 乘以已知目标 miss 率，'
        '缓存初态按该数量构造，实测再从回执校验。调度在捕图前完成，计时范围不含取得估计和计算行序的宿主开销。输入和输出槽保留原始到达布局。'
        '每行的 owner、长度、目标 miss 率、预估与实际 GET 数、打分 tile 数及对应回执路径见'
        f'[逐次记录]({json_name})。', '',
        '## 按批大小与输入分布汇总', '',
        '下表用同一输入、同一区块内的左项时长减右项时长，正值表示右项更快。'
        '每个种子先平均两个区块的配对差，再对完整种子等权平均。同序复用计为零差。'
        '“种子”分母为本报告已有测量的种子数。两个区块重复测量同一输入。'
        '实际 miss 率对完整种子等权平均。方向计数仅看整图，依次为两次均变快、均变慢、翻转、'
        '两次持平、一次持平、同序复用。', '',
        *_table(['BS', '输入分布', '左项 − 右项', '完整种子 / 已见', '实际 miss %', '整图 / LI / 尾部差 (µs)',
                 '快 / 慢 / 翻 / 双平 / 单平 / 复用'], aggregate_rows), '',
        '## 每个输入的实际工作量', '',
        'figure 对应图 5-3 的 12 条请求。short_high 给短行较高目标 miss 率，long_high 给长行较高目标 miss 率，'
        'shuffled 打散同一组目标值，uniform 给非完全驻留行统一设为 10%。种子 11、29 保留相同长度的行。'
        '种子 47 为对照，其非完全驻留行长度各异，因此 short 和 joint 生成相同顺序。'
        '实际 miss 率为每调用 GET 数除以各行四个 Q 的 TopK 并集大小之和。', '',
        *_table(['BS', '输入分布', '种子', '长度范围', 'TopK 并集总数', 'GET / 调用', '实际 miss %', '已记录 / 预期'],
                case_rows), '',
        '## 每组输入的配对差', '',
        '各格依次列出整图、LI 与尾部的配对差（µs）。方向列取舍入前的整图差。空格（—）表示尚未取得对应配对。', '',
        *_table(['BS', '输入分布', '种子', '左项 − 右项', '区块 1', '区块 2', '两块平均', '整图方向'], delta_rows), '',
        '## 各路径绝对时长', '',
        '各格依次列出整图、LI 与尾部（µs）。来源列依次给出两个区块的测量来源，策略名表示复用该策略相同行顺序的回执。', '',
        *_table(['BS', '输入分布', '种子', '策略', '区块 1', '区块 2', '两块平均', '来源 1 / 2'], absolute_rows),
    ]
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    target = root / f'microbatch_{mode}_summary.md'
    temp = target.with_suffix('.md.tmp')
    temp.write_text('\n'.join(lines) + '\n', encoding='utf-8')
    temp.replace(target)
    return target
