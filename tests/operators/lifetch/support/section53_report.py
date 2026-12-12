# SPDX-License-Identifier: Apache-2.0
"""Report paired measurements for the four-row request scheduling study."""
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from microbatch_report import METRICS, _format, _index, _pair, _table, _two_block_mean
from reporting import atomic_json
from section53_inputs import POLICIES
from section53_plan import CORE, kept_policies

SERIAL = ('serial', 'native')
ARMS = (SERIAL, *(('fused', policy) for policy in POLICIES))
FUSED_PAIRS = (
    *(('arrival', policy) for policy in POLICIES if policy != 'arrival'),
    ('native', 'short'), ('short', 'joint'), ('miss', 'joint'),
    ('short', 'group_reverse'), ('short', 'spread'), ('spread', 'spread_reverse'),
    ('short', 'spread_reverse'), ('group_reverse', 'spread'),
    ('short', 'long'), ('group_reverse', 'long'), ('joint', 'ratio'),
)
PAIRS = tuple((('fused', a), ('fused', b)) for a, b in FUSED_PAIRS) + tuple(
    (SERIAL, ('fused', p)) for p in POLICIES)
ACTIVE_TIMES = ('mean_active_score_ready_us', 'mean_active_plan_done_us')
OUTCOMES = ('均变快', '均变慢', '方向翻转', '持平', '一区块持平', '同序复用')


def label(arm):
    return '串行 LI-v2' if arm == SERIAL else arm[1]


def compact(r):
    fields = ('bs', 'mix', 'seed', 'arm', 'policy', 'block', 'position', 'fixture_key', 'source_receipt',
              'input_owners', 'owners', 'row_resident', 'row_lengths', 'row_target_rates', 'row_estimated_get',
              'row_misses', 'score_tiles', 'union_per_call', 'actual_gets_per_call', 'actual_miss_pct',
              'graph_calls', 'graph_event_us', 'correctness', *METRICS)
    item = {k: r[k] for k in fields}
    item['alias_of'] = r.get('alias_of')
    if r.get('evidence') == 'check_log':
        item.update(evidence='check_log', log_line=r['log_line'])
    if r['arm'] == 'fused':
        item.update({k: r[k] for k in (*ACTIVE_TIMES, 'stage_path', 'stage_sha256')})
        misses = r['row_misses']
        item['round_gets'] = [sum(misses[i:i + 4]) for i in range(0, len(misses), 4)]
    return item


def publish(root, records, mode, status, jobs, *, fast=False):
    if mode not in ('s53-figure', 's53-pilot', 's53-full'):
        raise ValueError(f'Unknown section 5.3 mode {mode}')
    keys = [(bs, mix, seed) for bs, seed, mix in jobs]
    if len(keys) != len(set(keys)):
        raise ValueError('Duplicate planned section 5.3 fixture')
    fixtures = _index(records, ARMS)
    if set(fixtures) - set(keys):
        raise ValueError('Receipt outside the requested fixture set')
    planned, arms_by_case = [], {}
    complete = 0
    for bs, mix, seed in keys:
        case = (bs, mix, seed)
        item = dict(bs=bs, mix=mix, seed=seed)
        arms = ARMS
        if fast:
            policies = kept_policies((bs, seed, mix))
            item.update(policies=list(policies), serial=True)
            arms = (SERIAL, *(('fused', p) for p in policies))
        planned.append(item)
        arms_by_case[case] = arms
        expected = {(block, arm) for block in (1, 2) for arm in arms}
        cells = fixtures.get(case, {})
        if cells.keys() - expected:
            raise ValueError(f'Unexpected policy outside the section 5.3 plan for {case}')
        if fast and any(r.get('alias_of') and ('fused', r['alias_of']) not in arms for r in cells.values()):
            raise ValueError(f'Alias outside the section 5.3 plan for {case}')
        complete += cells.keys() == expected
    root = Path(root)
    json_path = root / f'{mode}_results.json'
    report = root / f'{mode}_summary.md'
    if status == 'complete' and complete != len(keys):
        raise ValueError(f'Incomplete section 5.3 matrix: {complete}/{len(keys)}')
    observed = [compact(r) for r in records]
    absolute, comparison, pairs_json = [], [], []
    outcomes = defaultdict(list)
    denominators = Counter()
    for bs, mix, seed in keys:
        cells = fixtures.get((bs, mix, seed), {})
        arms = arms_by_case[bs, mix, seed]
        for arm in arms:
            items = [cells.get((b, arm)) for b in (1, 2)]
            r = next((item for item in items if item is not None), None)
            if r is None:
                continue
            phases = [tuple(item[m] for m in METRICS) if item else None for item in items]
            original = [item.get('alias_of') or '实测' if item else '—' for item in items]
            absolute.append([bs, mix, seed, label(arm), r['actual_gets_per_call'], f"{r['actual_miss_pct']:.3f}",
                             _format(phases[0]), _format(phases[1]), _format(_two_block_mean(phases)),
                             ' / '.join(original)])
        for left, right in PAIRS:
            if left not in arms or right not in arms:
                continue
            denominators[left, right] += 1
            deltas, direction = _pair(cells, left, right)
            if not any(d is not None for d in deltas):
                continue
            avg = _two_block_mean(deltas)
            pct = None
            if avg is not None:
                ref = mean(cells[b, left]['graph_mean_us'] for b in (1, 2))
                pct = 100 * avg[0] / ref
                outcomes[left, right].append((direction, avg))
            active = None
            if (avg is not None and left[0] == right[0] == 'fused'
                    and all(cells[b, arm].get('evidence') != 'check_log' for b in (1, 2) for arm in (left, right))):
                active = tuple(mean(cells[b, left][k] - cells[b, right][k] for b in (1, 2)) for k in ACTIVE_TIMES)
            pairs_json.append(dict(bs=bs, mix=mix, seed=seed, reference=list(left), candidate=list(right),
                                   block_deltas_us=deltas, mean_delta_us=avg, graph_gain_pct=pct,
                                   direction=direction, mean_active_delta_us=active))
            comparison.append([bs, mix, seed, label(left), label(right), _format(deltas[0], True),
                               _format(deltas[1], True), _format(avg, True),
                               '—' if pct is None else f'{pct:+.2f}', _format(active, True), direction])

    summary, coverage = [], []
    for left, right in PAIRS:
        paired = outcomes[left, right]
        counts = Counter(d for d, _ in paired)
        avg = tuple(map(mean, zip(*(delta for _, delta in paired)))) if paired else None
        goal = denominators[left, right]
        coverage.append(dict(reference=list(left), candidate=list(right), paired_inputs=len(paired),
                             planned_inputs=goal, total_inputs=len(keys)))
        summary.append([label(left), label(right), f'{len(paired)}/{goal}', _format(avg, True),
                        ' / '.join(str(counts[key]) for key in OUTCOMES)])
    clock_files = []
    for bs, mix, seed in keys:
        name = f'bs{bs}-seed{seed}-{mix}_section53_fetch_clocks.json'
        if (root / name).is_file():
            clock_files.append(name)
    physical = sum(r['alias_of'] is None for r in observed)
    details, note = {}, []
    logged = sum(r.get('evidence') == 'check_log' and r['alias_of'] is None for r in observed)
    if logged:
        details.update(log_only_graphs=logged)
        note.extend([f'其中 {logged} 张图使用 B20 物理卡 4 第 43～45 组的 CHECK 日志，精度为 0.001 µs。'
                     '行序、复用策略和 miss 分母按原输入重建，逐项核对实测 GET 总数。'
                     '缺失的行级时间以 — 标注，原始事件与阶段哈希留空。', ''])
    if fast:
        details.update(plan='fast', pair_coverage=coverage)
        full = sum(arms == ARMS for arms in arms_by_case.values())
        note.extend([f'精简方案保留每组的 LI-v2 强串行及 {", ".join(CORE)} 六种融合行序。'
                f'其中 {full}/{len(keys)} 组测全部十种融合行序。'
                '表中分母为该对策略共同计划的输入数。未测项不计入均值。'
                '不同覆盖范围的均值不能直接排名，请在共同输入上比较配对差。', ''])
    atomic_json(json_path, dict(mode=mode, status=status, expected_inputs=len(keys), complete_inputs=complete,
                                independent_graph_measurements=physical, delta_metrics=METRICS,
                                active_delta_metrics=ACTIVE_TIMES, planned_fixtures=planned, **details,
                                records=observed, comparisons=pairs_json, fetch_clock_files=clock_files))
    lines = [
        '# Q4 变长请求的微批排序实测', '',
        f'本次选取 {len(keys)} 组输入，已有 {complete} 组完成所有双区块对照。'
        f'共取得 {physical} 张独立计时图，另有 {len(records)-physical} 条策略因行序完全相同而复用回执。', '',
        *note,
        '整图取一次设备 event 覆盖的十调用图，用总时长除以十。融合 LI 从首次打分到全批分数就绪，'
        '尾部从分数就绪到收尾完成。两者由单独的诊断图测得。串行使用 LI-v2，尾部为 LIDU 与 GET。'
        '时间单位均为 µs/调用。排序在主机捕图前完成。', '',
        'arrival 为原始到达顺序。native 将需补取行提前，分区内保持原序。short 按长度升序，'
        'miss 按预计 GET 量优先，joint 在长度相同时优先补取量大的请求。group_reverse 用于检验'
        '集中分组的轮序。spread 将短长行分散，先发总长度较大的完整微批，spread_reverse 反转这些完整微批。'
        'short 对 spread_reverse、group_reverse 对 spread 可在同方向上比较成员变化。'
        'long 对全部需补取行按长度降序再分组，连轮内也会变；若最后不足四条，连成员也可能变化。'
        'ratio 按预计 GET 数与打分 tile 数的比值从高到低排列。各策略的具体执行序以回执中的 owner 为准。', '',
        '各格依次列出整图 / LI / 尾部。配对差等于同一输入、同一区块的对照值减受测值，'
        '正值表示受测策略更快。总收益百分比以两区块平均对照整图为分母。'
        '只有两个区块的配对都齐全才计算均值。两个区块的方向描述观察结果，不代表统计显著性。', '',
        '## 已完成的配对', '',
        '每组输入先等权平均两个区块，再对配对完整的输入等权平均。六项计数依次表示两块均快、'
        '两块均慢、方向翻转、两块均平、一块持平、同序复用。同序复用计零差。', '',
        *_table(['对照', '受测', '已配对 / 计划输入', '平均节省', '快 / 慢 / 翻 / 双平 / 单平 / 复用'], summary), '',
        '## 各输入的策略比较', '',
        '“补取行出分 / 组单完成提前量”取需要补取的行，从首个 LI 打分开始计时，'
        '按行分别平均分数就绪时刻和四个 Q 的后处理全部完成时刻，再做同块配对差。'
        '后处理完成包括映射更新。真实 GET 门铃与末次成功 CQ 观测以额外通信打点为准。', '',
        *_table(['BS', '构造', '种子', '对照', '受测', '区块 1 节省', '区块 2 节省',
                 '平均节省', '整图收益 %', '补取行出分 / 组单完成提前量', '方向'], comparison), '',
        '## 各输入的绝对时延', '',
        *_table(['BS', '构造', '种子', '策略', 'GET/调用', '全批实际 miss %', '区块 1', '区块 2',
                 '均值', '回执来源 1 / 2'], absolute), '',
        '全批实际 miss 率为实测 GET 数除以各行四个 Q 的 TopK 并集之和。JSON 中的 input_owners 保留'
        '原始到达序，owners 给出执行序，row_misses 给出同序各行的实际补取量，round_gets 按连续四行求和。'
        '每轮 GET 数表示需求量。实际在途量取决于 GET 何时提交和回收。'
        f'回执路径和所有逐组配对见[原始记录]({json_path.name})。', '',
    ]
    if clock_files:
        lines += ['## 首笔 GET 与末个 CQ', '',
                  '下列文件从独立的通信打点图采集。每个区块分别给出最早 SQ 门铃、'
                  'GET 核观察到的最后一个成功 CQE 和两者间隔，单位为 µs。', '']
        lines.extend(f'- [{name}]({name})' for name in clock_files)
        lines.append('')
    temporary = report.with_suffix('.md.tmp')
    temporary.write_text('\n'.join(lines))
    temporary.replace(report)
    return json_path, report
