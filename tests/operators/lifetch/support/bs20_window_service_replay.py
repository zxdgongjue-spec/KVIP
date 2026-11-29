# SPDX-License-Identifier: Apache-2.0
"""Replay recorded GET release times on CPU. Calibrate on nine other pure-GET calls, score the tenth."""
import argparse
from collections import defaultdict, deque
from dataclasses import dataclass
import json
from math import inf, isfinite
from pathlib import Path
from statistics import mean, median
import tarfile


@dataclass(frozen=True)
class Batch:
    key: tuple
    at: float
    tokens: int

    @property
    def queue(self):
        return self.key[:3]


def replay(events, tokens_per_us, discipline):
    if not events or not 0 < tokens_per_us < inf:
        raise ValueError("Expected a finite service rate and actual GETs")
    events = sorted(events, key=lambda e: (e.at, e.key))
    if len({e.key for e in events}) != len(events) or any(e.tokens < 1 or not isfinite(e.at) for e in events):
        raise ValueError("Duplicate receipt, empty descriptor group or invalid clock")
    done = {}
    time = events[0].at
    if discipline == 'fifo':
        for item in events:
            time = max(time, item.at) + item.tokens/tokens_per_us
            done[item.key] = time
        return done
    if discipline != 'fair':
        raise ValueError("Unknown scheduler")
    # Each nonempty SQ gets an equal share; FIFO within a queue. A new doorbell can
    # join while another queue is transferring. Inputs in both treatments stay fixed.
    queues = defaultdict(deque)
    left = {}
    i = 0
    while i < len(events) or queues:
        if not queues:
            time = events[i].at
        while i < len(events) and events[i].at <= time:
            item = events[i]
            if item.queue not in queues:
                left[item.queue] = float(item.tokens)
            queues[item.queue].append(item)
            i += 1
        share = tokens_per_us/len(queues)
        next_arrival = events[i].at if i < len(events) else inf
        next_end = time + min(left.values())/share
        now = min(next_arrival, next_end)
        for key in list(queues):
            left[key] -= (now-time)*share
            if left[key] <= 1e-7:
                item = queues[key].popleft()
                done[item.key] = now
                if queues[key]:
                    left[key] = float(queues[key][0].tokens)
                else:
                    del left[key], queues[key]
        time = now
    return done


def workload(call, pure, clock_pure):
    terminal = call['tail']['decoded']
    hz = call['tail']['clock_mhz']
    ref = terminal['origin']
    pure_ref = min(clock[0] for q in pure['per_q'] for clock in q['post_begin_post_end_cq_cycles'])
    def us(tick): return (tick-ref)/hz
    def pure_us(tick): return (tick-pure_ref)/clock_pure
    pure_q = {(q['row'],q['query']):q for q in pure['per_q']}
    first_rows = {r['row'] for r in terminal['team_assignments'] if r['predecessor'] is None}
    window, final, control = [], [], []
    samples = {}
    for r in terminal['prefetch_by_row']:
        for w in r['windows']:
            window.append(Batch(('W', r['row'], 0, w['window']), us(w['last_post']), w['tokens']))
    for q in terminal['qs']:
        row, query = q['row'],q['query']
        p=pure_q[row,query]
        if p['tokens'] != q['own'] or p['prefix_ends'] != [b['prefix_end'] for b in q['batches']]:
            raise ValueError("Pure and original Q have different cuts")
        start=0
        for index,(b,pclock) in enumerate(zip(q['batches'],p['post_begin_post_end_cq_cycles'],strict=True)):
            key=('F',row,query,index)
            tokens=b['prefix_end']-start
            final.append(Batch(key,us(b['post_end']),tokens))
            control.append(Batch(key,pure_us(pclock[1]),tokens))
            samples[key]=dict(poll=us(b['drain_begin']), seen=us(b['cq_observed']),
                              post=us(b['post_end']), pure_seen=pure_us(pclock[2]), pure_post=pure_us(pclock[1]),
                              first_wave=(row in first_rows and index == 0), cuts=p['prefix_ends'],
                              fingerprint=call['final_q_fingerprints'][row][query-1]['ordered_source_slot_sha256'])
            start=b['prefix_end']
    if len(pure_q)!=80 or 656*sum(x.tokens for x in final)!=pure['bytes'] or call['ordinal']!=pure['ordinal']:
        raise ValueError("Did not recover all the original GETs")
    return window, final, control, samples


def one_arm(item, group):
    pc = item['pure_get']
    if (item['correctness'] != 'PASS' or pc['correctness'] != 'PASS'
            or len(pc['calls']) != 10 or len(item['calls']) != 10 or
            item['identity']['batch'] != 20 or item['identity']['group'] != group):
        raise ValueError("Expected a verified ten-call BS20 pair")
    calls=[]
    for i,(call,control) in enumerate(zip(item['calls'],pc['calls'],strict=True)):
        if call['ordinal']!=i or control['private_queues_checked']!=80:
            raise ValueError("Missing live private queue receipt")
        others=[p['gb_per_s'] for j,p in enumerate(pc['calls']) if j!=i]
        speed=median(others)/0.656
        windows,final,quiet,qs = workload(call,control,pc['clock_mhz'])
        counts = [sum(e.tokens for e in windows if e.key[3] == j) for j in range(4)]
        if counts != call['traffic']['posted_per_window'] or (not call['direct_guard']['ordered_prefetch_match']
                or not call['direct_guard']['ordered_tail_source_match']):
            raise ValueError("Unverified prefetch list or ordered final sources")
        for alg in ('fifo','fair'):
            held_out = replay(quiet,speed,alg)
            off = replay([e for e in windows if e.key[3]!=3]+final,speed,alg)
            on = replay(windows+final,speed,alg)
            for key,q in qs.items():
                q[alg] = dict(pure_completion_error_us=held_out[key]-q['pure_seen'],
                              model_poll_to_seen_with_w3_us=max(0.,on[key]-q['poll']),
                              model_w3_exposed_increment_us=max(0.,on[key]-q['poll'])-max(0.,off[key]-q['poll']))
                q['pure_elapsed_us']=q['pure_seen']-q['pure_post']
        calls.append(qs)
    return calls


def summary(archive,group):
    with tarfile.open(archive) as t:
        records=[json.load(t.extractfile(f'g{group}/{arm}/tail-diagnostic.json')) for arm in ('fixed','rolling')]
    if records[0]['identity']!=records[1]['identity']:
        raise ValueError("Run both arms on the same host and card")
    out=[]
    count=4 if group==7 else 1
    for a,b in zip(*(one_arm(d,group) for d in records),strict=True):
        keys=[k for k in a if k in b and a[k]['first_wave'] and b[k]['first_wave']
              and a[k]['fingerprint']==b[k]['fingerprint'] and a[k]['cuts']==b[k]['cuts'] and len(a[k]['cuts'])==count]
        if not keys:
            raise ValueError("No matching initial private queries")
        def delta(value):return median(value(b[k])-value(a[k]) for k in keys)
        row=dict(matched=len(keys),
                 measured_post_to_poll_delta_us=delta(lambda q:q['poll']-q['post']),
                 measured_poll_to_seen_delta_us=delta(lambda q:q['seen']-q['poll']),
                 measured_pure_post_to_seen_delta_us=delta(lambda q:q['pure_elapsed_us']))
        for alg in ('fifo','fair'):
            row[alg]=dict(w3_only_rolling_minus_fixed_us=delta(lambda q:q[alg]['model_w3_exposed_increment_us']),
                          model_all_wait_rolling_minus_fixed_us=delta(lambda q:q[alg]['model_poll_to_seen_with_w3_us']),
                          held_out_pure_MAE_us=mean(abs(arm[k][alg]['pure_completion_error_us']) for arm in (a,b) for k in keys))
        out.append(row)
    return dict(group=group,device=records[0]['identity']['physical_npu'],calls=out,
                scope='fixed observed submit times, physical-address identities, ordered descriptors and per-query cuts. '
                      'No queue scheduling, polling or timing constants fitted to a fused run. '
                      'Service disciplines and exact CQ readiness are not measured on this trace.')


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('archive',type=Path)
    args=parser.parse_args()
    print(json.dumps([summary(args.archive,g) for g in (4,7)],indent=2))
