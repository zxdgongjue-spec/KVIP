# SPDX-License-Identifier: Apache-2.0
"""Time hardware GET doorbells and successful CQ observations for representative schedules."""
import json
from pathlib import Path
from statistics import mean

from microbatch_clocks import METRICS, ORIGIN, measure_clock
from reporting import atomic_json

FIXTURES = {(12, 0, 'figure'), (32, 11, 'uniform'), (32, 11, 'skew_short'), (32, 11, 'skew_long')}
POLICIES = ('arrival', 'native', 'short', 'joint')
GROUP_FIXTURE = (32, 11, 'skew_long')
GROUP_POLICIES = ('group_reverse', 'spread', 'spread_reverse')
GROUP_PAIRS = (('short', 'group_reverse'), ('spread', 'spread_reverse'),
               ('short', 'spread_reverse'), ('group_reverse', 'spread'))


def _rounds(spec, item):
    """Use the marker graph's existing Post traces. Report score and Post markers apart from hardware CQ."""
    trace = json.loads(Path(item['raw_trace']).read_text())
    mhz = trace['counter_clock_mhz']
    observations = trace['invocations']
    result = []
    for start in range(0, spec['bs'], 4):
        end = min(start + 4, spec['bs'])
        first_ready, last_ready, first_post, last_post = [], [], [], []
        for call in observations:
            rows, origin = call['rows'][start:end], call['origin_ticks']
            ready = [row['score_ready_ticks'] for row in rows if not row['score_skipped']]
            if ready:
                first_ready.append((min(ready) - origin) / mhz)
                last_ready.append((max(ready) - origin) / mhz)
            first_post.append((min(row['first_post_start_ticks'] for row in rows) - origin) / mhz)
            last_post.append((max(row['last_post_done_ticks'] for row in rows) - origin) / mhz)
        result.append(dict(owners=spec['owners'][start:end], gets=sum(spec['row_misses'][start:end]),
                           first_score_ready_us=mean(first_ready) if first_ready else None,
                           last_score_ready_us=mean(last_ready) if last_ready else None,
                           postprocessing_start_us=mean(first_post), postprocessing_done_us=mean(last_post)))
    return result


def collect(root, sdk, prefix, base, products, specs, fixture_index):
    spec = specs['native']
    bs, seed, mix = (spec[name] for name in ('bs', 'seed', 'mix'))
    if (bs, seed, mix) not in FIXTURES:
        return
    case = f'bs{bs}-seed{seed}-{mix}'
    by_order = {}
    policies = POLICIES + GROUP_POLICIES if (bs, seed, mix) == GROUP_FIXTURE else POLICIES
    for name in policies:
        by_order.setdefault(tuple(specs[name]['owners']), []).append(name)
    arms = list(by_order.values())
    rotate = fixture_index % len(arms)
    arms = arms[rotate:] + arms[:rotate]
    blocks = {}
    for block, order in ((1, arms), (2, reversed(arms))):
        records = blocks[block] = {}
        for position, labels in enumerate(order, start=1):
            policy = labels[0]
            folder = root / case / 'clocks' / f'block{block}' / policy
            folder.mkdir(exist_ok=True, parents=True)
            ident = dict(base, **specs[policy], case=case, rate='per-owner', arm='clocks', policy=policy,
                         microbatch_policy=policy, block=block, position=position, alias_policies=labels[1:],
                         origin=ORIGIN, unit='us', diagnostic_library=str(products['diagnostic_library']),
                         source_receipt=str(folder / 'verified.json'), raw_trace=str(folder / 'fetch_clocks.json'))
            item = measure_clock(root, sdk, prefix, folder, ident, products)
            observed = {metric + '_us': item[metric + '_us'] for metric in METRICS}
            row_groups = _rounds(specs[policy], item)
            for label in labels:
                records[label] = dict(source_policy=policy, source_receipt=item['source_receipt'],
                                      trace_sha256=item['trace_sha256'], raw_trace=item['raw_trace'],
                                      position=position, rounds=row_groups, **observed)
            print(f'CLOCK_CHECK {case} block={block} policies={",".join(labels)} '
                  f'first_GET_us={observed["first_get_us"]:.3f} last_CQ_us={observed["last_cq_us"]:.3f} '
                  f'GET_to_CQ_us={observed["get_to_cq_us"]:.3f}', flush=True)
        for record in records.values():
            record['saved_vs_reference_us'] = {
                ref: {m: records[ref][m + '_us'] - record[m + '_us'] for m in METRICS}
                for ref in ('arrival', 'native')
            }
    group_pairs = []
    if (bs, seed, mix) == GROUP_FIXTURE:
        for before, after in GROUP_PAIRS:
            for block, records in blocks.items():
                saved = {m: records[before][m + '_us'] - records[after][m + '_us'] for m in METRICS}
                group_pairs.append(dict(block=block, before=before, after=after, saved_us=saved))
    output = root / f'{case}_section53_fetch_clocks.json'
    atomic_json(output, dict(case=case, fixture_key=spec['fixture_key'], unit='us', origin=ORIGIN,
                             geometry=base['geometry'], physical_npu=base['physical_npu'],
                             diagnostic_library_sha256=base['product_hashes']['diagnostic_library'],
                             first_get='earliest Fetch SQ doorbell',
                             last_cq='last successful CQE observed by a Fetch lane',
                             get_to_cq='elapsed span including idle gaps and work overlapped with LI',
                             postprocessing_done='Post AIV software marker, may follow Index update',
                             aggregation='ten calls per separate marker graph; each block reported separately',
                             comparison='reference minus policy within each block', blocks=blocks, group_pairs=group_pairs))
    print(f'CLOCK_REPORT={output}', flush=True)
    return output
