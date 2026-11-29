# SPDX-License-Identifier: Apache-2.0
"""Add a passive prefetch probe to the same guarded ten-state diagnostic graph."""
from pathlib import Path
from statistics import median
import argparse
from collections import Counter
import hashlib
import json
import os
from tempfile import NamedTemporaryFile
import shutil


def instrument(stage, src):
    path = stage/'row_kernel.h'
    text = path.read_text()
    header = 'template<bool LargeBatch>\n__aicore__ inline void RunTerminalRow('
    setup = ' uint32_t query=b*4+q;'
    pre = ' if(profile)ts[15]=GetSystemCycle();'
    post = ' if(profile)ts[4]=GetSystemCycle();'
    for required in (header,setup,pre,post):
        if text.count(required)!=1:
            raise ValueError(f'W3 snapshot source anchor mismatch {required}')
    shutil.copyfile(src/'window_ready.h', stage/'window_ready.h')
    text=text.replace(header, '#include "window_ready.h"\n'+header).replace(setup,setup+'''
 auto snap=reinterpret_cast<__gm__ uint64_t*>(runtime->times)+(uint64_t(3)*s.batch*4+query)*32;
 auto tags=reinterpret_cast<__gm__ uint64_t*>(runtime->times)+(uint64_t(s.batch)*4+query)*32;
 const uint32_t observer=GetBlockIdx();
 const bool initialObserver=observer<s.batch && !tags[7];
 if(initialObserver) SnapshotWindowQueue(ctx,observer,snap);
''')
    text=text.replace(pre,' if(own)SnapshotWindowQueue(ctx,b,snap+10);\n'+pre)
    text=text.replace(post,post+'''
 if(initialObserver)SnapshotWindowQueue(ctx,(observer+10)%s.batch,snap+20);
 kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(snap),256);
''')
    flush = 'kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(observed),32);'
    if text.count(flush) != 1:
        raise ValueError("Missing native private CQ writeback")
    path.write_text(text.replace(flush, flush.replace('32);','128);')))
    # Both front ends now hold the untouched native shared drain implementation.
    # Only the first private final batch uses the decorated Read. Prefetch keeps
    # its original exclusive reader, and later batches keep the old fast drain.
    shutil.copyfile(src/'private_ready.h',stage/'private_ready.h')
    drain=stage/'staged_fetch_worker.h'
    s=drain.read_text()
    next_fn='__aicore__ inline void CompletePrefetch('
    if s.count(next_fn)!=1:
        raise ValueError("Missing original private CQ context")
    drain.write_text(s.replace(next_fn,'#include "private_ready.h"\n'+next_fn))
    transport=stage/'terminal_transport.h'
    s=transport.read_text()
    original='DrainQueue(entity, queue, post->pending, observed)'
    if s.count(original)!=1:
        raise ValueError("Cannot identify first real private CQ drain")
    transport.write_text(s.replace(original,'DrainPrivateFirst(entity, queue, post->pending, observed)'))


def decode(peeks, clocks):
    firsts=[batch for q in clocks['qs'] for batch in q['batches'][:1]]
    if not firsts or len(peeks)!=20:
        raise ValueError('Expected G7 BS20 ten-call diagnostic with real final GETs')
    cut_lo=min(b['post_begin'] for b in firsts)
    cut_hi=min(b['post_end'] for b in firsts)
    if not 0 < cut_lo <= cut_hi:
        raise ValueError('Invalid first final doorbell bounds')
    rows=clocks['prefetch_by_row']
    by_row=[[] for _ in rows]
    by_query = {(q['row'], q['query']-1): q for q in clocks['qs']}
    for observer, row in enumerate(peeks):
        for q, words in enumerate(row):
            for i,kind in ((0,'entry'),(10,'before_local_post'),(20,'after_team_commit')):
                start,end,tag,counts,h0,h1,depth,w01,w23,error=words[i:i+10]
                if not tag:
                    if any(words[i:i+10]):
                        raise ValueError('Incomplete window CQ record')
                    continue
                if not 1<=tag<=20 or not 0<start<=end or depth<2 or error:
                    raise ValueError('Invalid prefetch CQ observation or queue state')
                r=tag-1
                windows=rows[r]['windows']
                if not windows or rows[r]['window_mapping']!='ordered_one_CQE_per_nonempty_window':
                    raise ValueError('Expected verified per-window doorbells')
                before,after = counts>>32, counts&0xffffffff
                if before>len(windows) or after>len(windows) or before>=depth:
                    raise ValueError('Invalid outstanding window count')
                local=by_query[observer, q]['batches']
                if kind == 'before_local_post' and (observer!=r or not local or end>local[0]['post_begin']):
                    raise ValueError("An alleged pre-Post snapshot lies outside its own Q's pre-doorbell interval")
                item=dict(kind=kind,writer_row=observer,writer_q=q+1,cycles=[start,end],
                          stable=(before==after==len(windows) and h0==h1 and end<=rows[r]['drain_begin']),
                          consumer=[h0,h1], pending=[before,after], depth=depth)
                if item['stable']:
                    status=[w01&0xffffffff,(w01>>32)&0xffffffff,w23&0xffffffff,(w23>>32)&0xffffffff][:before]
                    ok=[]
                    for j,word in enumerate(status):
                        valid=((word>>2)&1)!=(((h0+j)//depth)&1)
                        if valid and word>>16:
                            raise ValueError('CQE has an error status')
                        ok.append(valid)
                    item.update(ready=ok)
                by_row[r].append(item)
    result=[]
    for r, observations in enumerate(by_row):
        entry=[x for x in observations if x['kind']=='entry']
        after=[x for x in observations if x['kind']=='after_team_commit']
        if len(entry)!=1 or len(after)!=1:
            raise ValueError(f'R{r} missing first-wave observation')
        good=[x for x in observations if x['stable']]
        if len({x['consumer'][0] for x in good})>1:
            raise ValueError('Prefetch consumer advanced before its original Q2 drain')
        local=[x for x in observations if x['kind']=='before_local_post']
        if len(local)!=sum(bool(by_query[r,q]['batches']) for q in range(4)):
            raise ValueError(f'R{r} incomplete local first-Post snapshots')
        states=[]
        for j,w in enumerate(rows[r]['windows']):
            early=any(x['cycles'][1]<=cut_lo and x['ready'][j] for x in good)
            late=any(x['cycles'][0]>=cut_hi and not x['ready'][j] for x in good)
            if early and late:
                raise ValueError('CQ readiness reversed within the same unconsumed ring generation')
            state='READY' if early else 'PENDING' if late else 'UNKNOWN'
            states.append(dict(window=w['window'],tokens=w['tokens'],at_first_final_post=state))
        result.append(dict(row=r,windows=states,snapshots=observations))
    return dict(first_final_cycle_bounds=[cut_lo,cut_hi],rows=result)


def private_evidence(plane, clocks, mhz):
    """Extract a lower and upper bound for first-CQE visibility. No timestamp is assigned to packet transmission."""
    entries=[]
    initial={a['row'] for a in clocks['team_assignments'] if a['predecessor'] is None}
    for row in clocks['qs']:
        r,q=row['row'],row['query']-1
        miss,first,last,polls,clock_ticks=plane[r][q][4:9]
        if not row['batches']:
            if any((miss,first,last,polls,clock_ticks)):
                raise ValueError("Empty private queue has a poll receipt")
            continue
        b=row['batches'][0]
        post_begin,post_end,begin,ready=(b[k] for k in ('post_begin','post_end','drain_begin','cq_observed'))
        if (polls!=miss+1 or not post_begin<=post_end<=begin<=ready
                or (miss and not begin<=first<=last<=ready) or (not miss and (first or last))):
            raise ValueError(f"R{r} Q{q+1} private CQ phase, poll count or chronology inconsistent")
        entries.append(dict(row=r,query=q+1,initial_row=r in initial,paired_clock_read_ticks=clock_ticks,
                            extra_cycle_reads=miss//32+3,first_batch_tokens=b['prefix_end'],batches=len(row['batches']),
                            negative_polls=miss,post_cycles=[post_begin,post_end],first_poll_start=begin,
                            first_negative_lower_bound=first,last_sampled_negative_lower_bound=last,
                            first_positive_upper_bound=ready,post_to_poll_us=(begin-post_end)/mhz,
                            post_to_visible_us=[max(0,last-post_end)/mhz,(ready-post_begin)/mhz],
                            exposed_after_poll_visible_us=[max(0,last-begin)/mhz,(ready-begin)/mhz]))
    return entries


def publish(path, dest):
    payload = path.read_bytes()
    result = json.loads(payload)
    if (result["correctness"] != "PASS" or result["arm"] != "rolling"
            or [c["ordinal"] for c in result["calls"]] != list(range(10))):
        raise ValueError("Expected ten checked G7 rolling calls before publishing")
    for call in result["calls"]:
        states = [w for r in call["rows"] for w in r["windows"]]
        w3 = Counter(w["at_first_final_post"] for w in states if w["window"] == 3)
        w012 = Counter(w["at_first_final_post"] for w in states if w["window"] < 3)
        if sum(w3.values()) != 20:
            raise ValueError("Missing W3 observations")
        private=call['private_first_CQ']
        negative=[q for q in private if q['negative_polls']]
        clock_count = sum(q['extra_cycle_reads'] for q in private)
        clock_empty_us = median(q['paired_clock_read_ticks'] for q in private)/call['clock_mhz']
        busiest = max(q['extra_cycle_reads'] for q in private)
        bounds=[median(q['exposed_after_poll_visible_us'][idx] for q in private) for idx in range(2)]
        print(f"G7 BS20 call={call['ordinal']+1} W3_ready/pending/unknown="
              f"{w3['READY']}/{w3['PENDING']}/{w3['UNKNOWN']} earlier_windows_ready/pending/unknown="
              f"{w012['READY']}/{w012['PENDING']}/{w012['UNKNOWN']} "
              f"last_W3_to_first_final_us={call['last_w3_to_first_final_us'][0]:.2f}.."
              f"{call['last_w3_to_first_final_us'][1]:.2f} longest_single_observation_us={call['longest_snapshot_us']:.2f} "
              f"first_private_CQ_with_real_negative={len(negative)}/{len(private)} "
              f"first_private_unready_after_poll_P50_bounds_us={bounds[0]:.2f}..{bounds[1]:.2f} "
              f"added_private_clock_reads={clock_count} max_per_Q={busiest} "
              f"clock_read_interval_P50_us={clock_empty_us:.4f}")
    dest=dest.resolve()
    with NamedTemporaryFile(dir=dest.parent, delete=False) as tmp:
        try:
            tmp.write(payload)
            tmp.flush()
            os.fsync(tmp.fileno())
            os.replace(tmp.name,dest)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
    if dest.read_bytes()!=payload:
        raise ValueError("Published CQ diagnostic differs from the checked worker output")
    print(f"RETURN_FILE={dest} bytes={len(payload)} sha256={hashlib.sha256(payload).hexdigest()}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("source",type=Path)
    parser.add_argument("output",type=Path)
    args = parser.parse_args()
    publish(args.source,args.output)
