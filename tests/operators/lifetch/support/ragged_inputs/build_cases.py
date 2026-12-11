"""Build compact Q4 decode fixtures. Run with python build_cases.py in this directory."""
import argparse
import json
from pathlib import Path
from collections import Counter
import numpy as np

ROOT = Path(__file__).resolve().parent
BINS = np.array([1,4,16,32,64,128,256,512])*1024
POOL = [51,77,51,51,205,51,26]
MIXES = [[1,1,1,0,2,1,0], [2,2,1,2,6,2,1], [3,5,4,3,13,3,1], [3,5,3,3,13,3,2]]
RATES = (5,10,15,20)
HOT, ABC = 16384, 128
PIN = "1ad360fc8460334e1f1ffc28825ac84d9060f848"

def manifest():
    rng = np.random.default_rng(20261210)
    pool, buckets = [], []
    for i, n in enumerate(POOL):
        # One length drawn inside each stratum. The final bucket includes 512 Ki.
        edges = np.linspace(BINS[i], BINS[i+1]+int(i==6), n+1).astype(int)
        vals = np.array([rng.integers(lo, hi) for lo,hi in zip(edges,edges[1:])])
        if i == 0: vals[[0,16,17,18]] = [1024,2047,2048,2049]
        if i == 6: vals[-1] = 524288
        buckets.append(list(rng.permutation(np.arange(len(pool), len(pool)+n)).astype(int)))
        pool.extend(map(int,vals))
    # Guarantee the boundary rows are exercised. Keep other selections seeded.
    for idx,idlist in [(0,[0,16,17,18]), (6,[511])]:
        buckets[idx] = idlist + [o for o in buckets[idx] if o not in idlist]
    cases = []
    for idx,mix in enumerate(MIXES):
        ids = []
        for n,b in zip(mix,buckets):
            ids.extend(b[:n])
            del b[:n]
        rng.shuffle(ids)
        owners = dict(zip(ids, range(1,len(ids)+1)))
        def save(name,order):
            cases.append(dict(name=name,bs=len(order),lengths=[pool[o] for o in order],
                              owners=[owners[o] for o in order],source_ids=list(map(int,order)),
                              histogram=mix, history_capacity=524288, resident_capacity=HOT,
                              abc_capacity=ABC, miss_pct=list(RATES)))
        if idx < 3:
            save(["A","B","C"][idx],ids)
        else:
            # Identical 32 requests. Put eight longest in the last two eligible
            # rounds for D as far as the stable resident partition allows.
            cold=sorted((o for o in ids if pool[o]>HOT),key=lambda o:pool[o])
            resident=[o for o in ids if pool[o]<=HOT]
            save("D",cold+resident)
            # Distribute the longest non-resident rows across rounds and Post groups.
            rounds=(len(cold)+3)//4
            slots=list(range(len(cold)))
            permutation=sorted(slots,key=lambda s:((s%4-s//4)%4,s//4))
            spread=[None]*len(cold)
            for slot,o in zip(permutation,reversed(cold)):
                spread[slot]=o
            save("E",spread+resident)
    result=dict(main=PIN,unit="token, K=1024; L is final Q visible end; ends=[L-3,L-2,L-1,L]",
                source_counts=POOL,pool_lengths=pool,
                pool_note="Stratified synthetic lengths, four short-boundary examples and a 512K endpoint",
                bin_edges=BINS.tolist(),seed=20261210,
                layout="Owner-addressed; lengths <= 16384 fully resident; other rows use 16384 history slots + a resident final 128-token ring",
                rates_denominator="sum over requests of number of distinct selected tokens across the four valid Q prefixes",
                cases=cases)
    for c in cases:
        measured=np.histogram(c["lengths"],bins=BINS)[0].tolist()
        assert measured==c["histogram"] and len(set(c["owners"]))==c["bs"]
    assert np.histogram(pool,bins=BINS)[0].tolist() == POOL
    return result

def allot(total,weights,caps):
    """Proportionally divide an integer budget with per-row capacity and stable ID ties."""
    if sum(caps)<total:
        raise ValueError("Insufficient evictable selected history for requested batch rate")
    take=[0]*len(caps)
    while total:
        idx=[i for i,w in enumerate(weights) if w and caps[i]>take[i]]
        den=sum(weights[i] for i in idx)
        assert den
        nums={i:total*weights[i] for i in idx}
        for i in idx:
            n=min(caps[i]-take[i],nums[i]//den)
            take[i]+=n
            total-=n
        for i in sorted(idx,key=lambda j: (-(nums[j]%den),j)):
            if total and take[i]<caps[i]:
                take[i]+=1
                total-=1
    return take

def build(output):
    from .score_fixture import make_row, validate_row
    spec=manifest()
    assert spec == json.loads((ROOT/"cases.json").read_text())
    archive={}
    rows={}
    for c in spec["cases"]:
        for sid,L in zip(c["source_ids"],c["lengths"]):
            if sid in rows: continue
            k4, ids=make_row(L,20261210+sid)
            validate_row(k4,ids)
            u=np.unique(np.concatenate(ids)).astype(np.int32)
            assert len(ids)==4 and all(len(w)==min(2048,L-3+q) and np.max(w)<L-3+q for q,w in enumerate(ids))
            end=L-ABC
            elig=u[u<end] if L>HOT else np.empty(0,np.int32)
            np.random.default_rng(20261211+sid).shuffle(elig)
            rows[sid]=(L,u,elig)
            for q,a in enumerate(ids): archive[f"s{sid}_q{q}"]=a.astype(np.int32)
            # Each stored column is a score-generating K component for that query.
            archive[f"s{sid}_key4"]=k4
    summary=[]
    for c in spec["cases"]:
        # Number by source ID to preserve the exact same selections across permutations D and E.
        sids=sorted(c["source_ids"])
        denom=sum(len(rows[s][1]) for s in sids)
        for rate in RATES:
            total=(denom*rate+50)//100
            weights=[len(rows[s][1]) if rows[s][0]>HOT else 0 for s in sids]
            caps=[min(len(rows[s][2]),max(0,rows[s][0]-ABC-HOT)) for s in sids]
            take=allot(total,weights,caps)
            by_id={}
            for s,n in zip(sids,take):
                L,u,eligible=rows[s]
                misses=eligible[:n]
                if L<=HOT:
                    hot=np.arange(L,dtype=np.int32)
                    hits=hot
                else:
                    hits=np.setdiff1d(u[u<L-ABC],misses)
                    assert len(hits)<=HOT
                    # Fill all unused slots with history tokens outside the four-Q union.
                    available=np.ones(L-ABC,dtype=bool)
                    available[u[u<L-ABC]]=False
                    fillers=np.flatnonzero(available).astype(np.int32)
                    rng=np.random.default_rng(20261212+s)
                    extra=rng.choice(fillers,HOT-len(hits),replace=False)
                    hot=np.concatenate((hits,extra)).astype(np.int32)
                    rng.shuffle(hot)
                    hits=np.r_[hot,np.arange(L-ABC,L,dtype=np.int32)]
                assert len(np.unique(hot))==min(L,HOT)
                actual=np.setdiff1d(u,hits)
                assert np.array_equal(actual,np.sort(misses))
                prefix=f"{c['name']}_{rate}_s{s}"
                archive[prefix+"_hot"]=hot
                archive[prefix+"_get"]=actual
                by_id[s]={"union":len(u),"get":len(actual)}
            assert sum(v["get"] for v in by_id.values())==total
            summary.append(dict(case=c["name"],bs=c["bs"],target_pct=rate,union=denom,
                                misses=total,bytes=656*total,realized_pct=100*total/denom,
                                row_union=[by_id[s]["union"] for s in c["source_ids"]],
                                row_misses=[by_id[s]["get"] for s in c["source_ids"]]))
    for r in RATES:
        for sid in spec["cases"][-1]["source_ids"]:
            for suf in ("hot","get"):
                assert np.array_equal(archive[f"D_{r}_s{sid}_{suf}"],archive[f"E_{r}_s{sid}_{suf}"])
    assert summary == json.loads((ROOT/"miss_counts.json").read_text())
    np.savez_compressed(output, **archive)
    print(f"PASS 5 cases × 4 rates; {len(rows)} unique requests, {len(summary)} checks; output={output}")
