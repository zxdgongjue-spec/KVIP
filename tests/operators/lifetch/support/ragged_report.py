# SPDX-License-Identifier: Apache-2.0
"""Summarize both counterbalanced ten-call graph samples and D/E device clocks."""
import math
from pathlib import Path
from statistics import mean


CASES = 'ABCDE'
RATES = (5, 10, 15, 20)
BLOCKS = (1, 2)
METRICS = ('graph_mean_us', 'LI_mean_us', 'tail_mean_us')
CLOCKS = ('first_get_us', 'last_cq_us', 'get_to_cq_us')
NAMES = ('整图', 'LI', '尾部')
CLOCK_NAMES = ('首次 GET', '最后 CQ', 'GET 至 CQ')


def _number(value, *, signed=False):
    return '—' if value is None else format(value, '+.2f' if signed else '.2f')


def _triplet(values, *, signed=False):
    return ' / '.join(_number(v, signed=signed) for v in values)


def _table(columns, rows):
    return ['| ' + ' | '.join(columns) + ' |', '| ' + ' | '.join(['---']*len(columns)) + ' |',
            *['| ' + ' | '.join(map(str, row)) + ' |' for row in rows]]


def _pair_mean(values):
    return mean(values) if len(values) == 2 and all(v is not None for v in values) else None


def _difference(a, b):
    return None if a is None or b is None else a-b


def write_report(root, results):
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    by_key = {}
    for r in results:
        case, rate, block, arm = r['case'], int(r['rate']), int(r['block']), r['arm']
        key = (case, rate, block, arm)
        if (case not in CASES or len(case) != 1 or rate not in RATES or block not in BLOCKS
                or arm not in ('serial','fused','clocks') or (arm == 'clocks' and case not in 'DE')):
            raise ValueError(f'Unexpected benchmark row {key}')
        if key in by_key:
            raise ValueError(f'Duplicate benchmark row {key}')
        if r['correctness'] != 'PASS' or r['checked_calls'] != 10 or r['graph_calls'] != 10:
            raise ValueError(f'Unverified ten-call graph {key}')
        for metric in CLOCKS if arm == 'clocks' else METRICS:
            value = r.get(metric)
            if value is None or not math.isfinite(value) or value < 0 or (metric=='graph_mean_us' and value == 0):
                raise ValueError(f'Invalid metric {metric} in {key}')
        by_key[key] = r

    def metric(case, rate, block, arm, name):
        return by_key.get((case, rate, block, arm), {}).get(name)

    def averages(case, rate, arm, fields=METRICS):
        return [_pair_mean([metric(case, rate, block, arm, field) for block in BLOCKS]) for field in fields]

    def deltas(rate, block, arm, fields):
        return [_difference(metric('D',rate,block,arm,f), metric('E',rate,block,arm,f)) for f in fields]

    def sign_flips(a, b, labels):
        flips = [name for x,y,name in zip(a,b,labels) if x is not None and y is not None and x*y < 0]
        return '、'.join(flips) if flips else ('无' if None not in a+b else '待补')

    n_performance = sum(k[-1] != 'clocks' for k in by_key)
    n_clocks = len(by_key) - n_performance
    lines = ['# 变长 Q4 主线融合与 LI-v2 强串行实测', '',
             f'通过逐调用校验的性能图 {n_performance}/80 张，D/E 专用时钟图 {n_clocks}/16 张。'
             '每张图含 10 个独立调用。表内时间均为单调用微秒，整图时间取设备 event 时长除以 10，'
             '跨区块取两次测量的算术平均。空项表示对应测量尚未齐全。', '',
             '串行 LI、尾部分别取 profiler 中的原生 LI-v2，以及 LIDU 与 KVAF GET 的时长之和。'
             '融合 LI 从第一个实际打分的核开始，计至最后一条需要打分的请求分数就绪。可见总长度不超过 2,048 的请求直接选出全部可见 token。融合尾部从最后一条分数就绪计至最后一个 Post 通道收尾。'
             '阶段来自独立诊断回放。', '',
             '## 五组输入的 20 个工作点', '',
             '速比按串行整图时长除以融合整图时长计算。时长缩减率以串行整图为分母。'
             '实际 miss 率以每行四个 Q 的 TopK 并集大小之和为分母。GET 列为一次调用实际完成的读取数。', '']
    main_rows = []
    terminal = ['Q4 单调用 µs，两个区块均值。图 / LI / 尾部',
                '组  BS  目标%  实际%  GET    串行 图/LI/尾     融合 图/LI/尾    速比']
    per_case = {}
    for case in CASES:
        for rate in RATES:
            records = [r for (c,t,_,_),r in by_key.items() if c == case and t == rate]
            get, bs, actual = None, None, None
            if records:
                counts = [tuple(row) for r in records for row in r['misses_per_call']]
                if not counts or len(set(counts)) != 1 or not len(counts[0]):
                    raise ValueError(f'Mismatched GET counts in {case}{rate}')
                get, bs = sum(counts[0]), len(counts[0])
                actual = records[0]['actual_miss_pct']
                if (not math.isfinite(actual) or not 0 <= actual <= 100 or
                        any(not math.isclose(r['actual_miss_pct'],actual) for r in records)):
                    raise ValueError(f'Mismatched realized miss rate in {case}{rate}')
            sm, fm = averages(case,rate,'serial'), averages(case,rate,'fused')
            speed = None if sm[0] is None or fm[0] is None else sm[0]/fm[0]
            gain = None if speed is None else 100*(1-1/speed)
            actual_text = '—' if actual is None else f'{actual:.4f}'
            speed_text = '—' if speed is None else f'{speed:.3f}×'
            main_rows.append([case,bs if bs is not None else '—',rate,actual_text,get if get is not None else '—',
                              *map(_number,sm),*map(_number,fm),speed_text,_number(gain,signed=True)])
            terminal.append(f'{case}  {str(bs or "—"):>2}   {rate:>2}   {actual_text:>7}  {str(get if get is not None else "—"):>5}'
                            f'   {_triplet(sm)}    {_triplet(fm)}    {speed_text}')
            per_case[case,rate] = (sm,fm)
    lines += _table(['组','BS','目标 miss %','实际 miss %','GET','串行整图','串行 LI','串行尾部',
                     '融合整图','融合 LI','融合尾部','速比','缩减率 %'],main_rows)
    lines += ['', '## D/E 排序对照', '',
              'D、E 使用相同 owner 的输入、页号与缓存初态。E 的输入顺序在捕图前已排好，图时延不含在线重排及还原开销。'
              '每格依次列出整图、LI、尾部。'
              'D−E 为同一区块配对差，正值表示 E 耗时更短。最后一列列出两个区块方向相反的指标。', '']
    pair_rows, delta_rows, clock_rows = [], [], []
    terminal += ['', 'D/E 两区块均值（整图 / LI / 尾部）']
    for rate in RATES:
        sd, fd = per_case['D',rate]
        se, fe = per_case['E',rate]
        pair_rows.append([rate,_triplet(sd),_triplet(fd),_triplet(fe),_triplet(se)])
        terminal.append(f'{rate}% 串行D {_triplet(sd)}  融合D {_triplet(fd)}  融合E {_triplet(fe)}  串行E（复核） {_triplet(se)}')
        for arm, label in [('serial','串行'),('fused','融合')]:
            d1,d2 = [deltas(rate,b,arm,METRICS) for b in BLOCKS]
            av = [_pair_mean(list(pair)) for pair in zip(d1,d2)]
            flip = sign_flips(d1,d2,NAMES)
            delta_rows.append([rate,label,_triplet(d1,signed=True),_triplet(d2,signed=True),_triplet(av,signed=True),flip])
            terminal.append(f'    {label} D−E 区块1 {_triplet(d1,signed=True)}  区块2 {_triplet(d2,signed=True)}  均值 {_triplet(av,signed=True)}  方向翻转 {flip}')
        residuals = []
        for block in BLOCKS:
            fused_delta = deltas(rate,block,'fused',METRICS)
            serial_delta = deltas(rate,block,'serial',METRICS)
            residuals.append([_difference(a,b) for a,b in zip(fused_delta,serial_delta)])
        d1,d2 = residuals
        residual_mean = [_pair_mean(list(pair)) for pair in zip(d1,d2)]
        delta_rows.append([rate,'Δ融合−Δ串行',_triplet(d1,signed=True),_triplet(d2,signed=True),
                           _triplet(residual_mean,signed=True),sign_flips(d1,d2,NAMES)])
        terminal.append(f'    Δ融合−Δ串行 区块1 {_triplet(d1,signed=True)}  区块2 {_triplet(d2,signed=True)}  均值 {_triplet(residual_mean,signed=True)}')
        d1,d2 = [deltas(rate,b,'clocks',CLOCKS) for b in BLOCKS]
        for block, delta in zip(BLOCKS, (d1,d2)):
            observed = [[metric(c,rate,block,'clocks',f) for f in CLOCKS] for c in ('D','E')]
            flip = sign_flips(d1,d2,CLOCK_NAMES)
            clock_rows.append([rate,block,_triplet(observed[0]),_triplet(observed[1]),_triplet(delta,signed=True),flip])
            terminal.append(f'    GET/CQ/窗口 区块{block} D {_triplet(observed[0])}  E {_triplet(observed[1])}  D−E {_triplet(delta,signed=True)}  方向翻转 {flip}')
    lines += _table(['目标 miss %','串行 D','融合 D','融合 E','串行 E（复核）'],pair_rows)
    lines += ['', '### 区块内 D−E', '', 'Δ融合−Δ串行用同一区块的融合 D−E 减去串行 D−E。整图差为正表示 E 的排序给融合带来的时长缩减大于串行。', '']
    lines += _table(['目标 miss %','路径','区块 1 D−E','区块 2 D−E','平均 D−E','方向翻转指标'],delta_rows)
    lines += ['', '### 首次 GET 与最后一次成功 CQ 观测', '',
              '每格依次为首次 SQ doorbell、最后一次成功 CQE 观测，以及两者间隔。'
              '前两项都以本次调用最早开始 LI 打分为零点，各区块取 10 次调用的均值。'
              'D−E 的正值表示 E 的事件更早或区间更短。', '']
    lines += _table(['目标 miss %','区块','融合 D','融合 E','D−E','方向翻转指标'],clock_rows)
    target = root/'summary.md'
    temporary = root/'summary.md.tmp'
    temporary.write_text('\n'.join(lines)+'\n',encoding='utf-8')
    temporary.replace(target)
    print('\n'.join(terminal),flush=True)
    return target
