"""Read one mixed Q4 fixture. Basic arrays are NumPy; hardware views are bound by the caller."""
import json
from pathlib import Path
import numpy as np
from .score_fixture import encode_e4m3fn, visible_lengths

HERE = Path(__file__).resolve().parent
PAGE = 128

def rows(case, rate, *, archive_dir=HERE):
    spec = json.loads((HERE / "cases.json").read_text())
    c = next(c for c in spec["cases"] if c["name"] == case)
    if rate not in c["miss_pct"]:
        raise ValueError(f"Unknown miss rate {rate}")
    owner_lengths = sorted(zip(c["owners"], c["lengths"]))
    page_start = {}
    cursor = 0
    for owner, length in owner_lengths:
        page_start[owner] = cursor
        cursor += (length + PAGE - 1) // PAGE
    with np.load(Path(archive_dir) / "q4_inputs.npz", allow_pickle=False) as data:
        for s,L,owner in zip(c["source_ids"],c["lengths"],c["owners"]):
            prefix = f"{case}_{rate}_s{s}"
            hot = data[prefix + "_hot"]
            get = data[prefix + "_get"]
            selected = [data[f"s{s}_q{q}"] for q in range(4)]
            union = np.unique(np.concatenate(selected))
            resident = L <= c["resident_capacity"]
            # Choose occupied background slots for eviction, so a selected hit is never
            # accidentally reclassified as an obligatory refetch through the LRU bitmap.
            lru = np.empty(0,np.int32) if resident else np.flatnonzero(~np.isin(hot,union))[:2048].astype(np.int32)
            assert len(lru)>=len(get) and not np.intersect1d(hot[lru],union).size
            p = page_start[owner]
            yield dict(owner=owner, source_id=s, length=L, query_ends=visible_lengths(L),
                       fully_resident=resident, abc=(0,0) if resident else (L-128,L),
                       page_table=np.arange(p,p+(L+PAGE-1)//PAGE,dtype=np.int32),
                       key4=data[f"s{s}_key4"], expected_topk=selected, hot_slot_to_token=hot,
                       lru_candidate_slots=lru, expected_unique_get=get)

def packed_key_pages(row):
    """Raw E4M3FN bits of a single row's PA_BSND K. Insert at row['page_table']."""
    key=np.zeros((len(row["page_table"]),PAGE,1,128),dtype=np.uint8)
    key.reshape(-1,128)[:row["length"],:4]=encode_e4m3fn(row["key4"])
    return key

def kv_payload(source_id, token_ids):
    """Deterministic 656-byte KV records. The prefix explicitly identifies the request and token."""
    ids=np.asarray(token_ids,dtype="<u4").reshape(-1)
    a=np.arange(656,dtype=np.uint32)[None,:]
    payload=((ids[:,None]*17 + source_id*29 + a*7) & 255).astype(np.uint8)
    payload[:,:4]=np.full(len(ids),source_id,dtype="<u4").view(np.uint8).reshape(-1,4)
    payload[:,4:8]=ids.view(np.uint8).reshape(-1,4)
    return payload

if __name__=="__main__":
    import argparse
    p=argparse.ArgumentParser()
    p.add_argument("case",choices=list("ABCDE"))
    p.add_argument("rate",type=int,choices=(5,10,15,20))
    a=p.parse_args()
    for r in rows(a.case,a.rate):
        missed=r["expected_unique_get"]
        print(f"owner={r['owner']} length={r['length']} union={len(np.unique(np.concatenate(r['expected_topk'])))} GET={len(missed)}")
