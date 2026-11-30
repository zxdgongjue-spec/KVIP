# SPDX-License-Identifier: Apache-2.0
import copy
from pathlib import Path
import sys
from types import SimpleNamespace as NS
from unittest.mock import patch

import numpy as np
import pytest

sys.path.insert(0,str(Path(__file__).resolve().with_name("support")))
from bs20_stage_compare import compare_index
from bs20_stage_diagnostic import collect_at_validation_end, index_envelope
from bs20_stage_intervals import inspect_pair
from test_bs20_stage_intervals import example


def test_full_index_clock_uses_two_rows_of_mailbox_and_includes_join():
    stamps, counts=example()
    rows=(12,19)
    words=np.zeros(81*16,dtype=np.int64)
    words[0]=20
    clock=words[16:].reshape(20,4,16)
    clock[12,:,0]=[360,361,362,363]
    clock[12,:,1]=[450,452,453,451]
    assert index_envelope(words,rows,stamps,2.,4)["team_join_span_us"]==46.5
    with pytest.raises(ValueError):
        index_envelope(words,rows,stamps,2.,2)
    clock[12,2,1]=300
    with pytest.raises(ValueError):
        index_envelope(words,rows,stamps,2.,4)
    ok=inspect_pair(stamps,counts,rows,100,2.,require_team_order=True,row_totals=[90,90],index_workers=4)
    assert ok["phase_summary"]["index"]["work_qs"]==[[0,1,2,3],[0,1,2,3]]
    with pytest.raises(ValueError):
        inspect_pair(stamps,counts,rows,100,2.,require_team_order=True,row_totals=[90,90],index_workers=2)


def arm(workers):
    stamps,counts=example()
    if workers==2:
        for row,qs in ((12,[2,3]),(19,[0,1])):
            for q in qs: stamps[row,q,8]=stamps[row,q,16]=0
    pair=dict(first=12,second=19,
              phase_order=inspect_pair(stamps,counts,(12,19),100,2.,require_team_order=True,
                                       row_totals=[90,90],index_workers=workers),
              index_envelope=dict(team_join_span_us=workers+3))
    point=dict(phase=1,owners={},pairs=[],singles=[],window="w",final="f",bound_private_GETs="addr",
               tail_last_exit_us=99+workers,pair_clocks=[pair]*4)
    return dict(index_workers=workers,symbol="same",stage_arm="fine_order",tail_build_fingerprint="sameT",
                li_build_fingerprint="sameL",graph_protocol={"official_graph_submissions":1},
                stage_calls=[point]*10,stage_evidence={"additional_untimed_submissions":1},
                mean_us=dict(graph=200+workers,LI=100,tail=90+workers),
                p50_us=dict(LI=100,tail=80+workers))


def test_rejects_a_second_variable():
    four,two=arm(4),arm(2)
    ok=compare_index(four,two)
    assert ok["same_address_queue_route_calls"]==10 and ok["team_join_span_saved_us"]==dict(mean=2,P50=2,n=40)
    for key in ("symbol","tail_build_fingerprint","li_build_fingerprint","graph_protocol"):
        invalid=copy.deepcopy(two)
        invalid[key]="changed"
        with pytest.raises(ValueError): compare_index(four,invalid)
    invalid=copy.deepcopy(two)
    invalid["stage_calls"][0]["final"]="changed"
    with pytest.raises(ValueError): compare_index(four,invalid)


class Ledger:
    def __init__(self):
        self.traffic=[]; self.roster_checks=[]; self.stream_work=[]; self.stream_controls=[]; self.exact=0
    def validate(self,state,inputs,ordinal):
        assert len(self.traffic)==ordinal
        self.traffic.append(ordinal); self.roster_checks.append(ordinal)
    def reset(self,state):
        pass


class Probe(np.ndarray):
    def numel(self): return self.size
    def zero_(self): self[...] = 0


@pytest.mark.parametrize("workers, missing, extra",[(None,False,0),(None,True,1),(2,False,1)])
def test_reuses_exact_official_graph(monkeypatch,workers,missing,extra):
    import bs20_stage_diagnostic as d
    count=[]
    graph=NS(replay=lambda:count.append("replay"))
    lease=NS()
    stream=NS(synchronize=lambda:None)
    torch=NS(npu=NS(current_stream=lambda device:stream))
    frozen=Ledger()
    states=[NS(device="npu",batch=20,lease=lease,
               forward=NS(set_diagnostics=lambda flag:None,terminal=NS(times=np.zeros(1).view(Probe))),
               _bs20_index_probe=np.r_[workers or 0,np.zeros(16*81-1,dtype=int)].view(Probe),
               check_completion=lambda:None) for _ in range(10)]
    proof={}
    monkeypatch.setattr(d,"missing_stage_clocks",lambda *args:missing)
    monkeypatch.setattr(d,"signatures",lambda s,f,sched:(f.traffic,sched))
    with patch("bs20_stage_compare.guarded_calls",lambda s,t,r,sch,arm,**kwargs:list(r)):
        with collect_at_validation_end(torch,states,frozen,"fine_order",workers,lambda *_:{},proof):
            lease.retain_graph(graph)
            for i,s in enumerate(states):frozen.validate(s,None,i)
    assert not hasattr(lease, "retain_graph")
    assert "validate" not in vars(frozen)
    assert len(count)==extra and frozen.traffic==list(range(10)) and proof["stage_calls"]==list(range(10))
    assert proof["stage_evidence"]["additional_untimed_submissions"]==extra
    if workers:assert all(s._bs20_index_probe[0]==workers for s in states)


def test_capture_hook_restored_on_error_between_arms():
    class RetainingLease:
        def __init__(self):
            self.retained = []

        def retain_graph(self, graph):
            self.retained.append(graph)

    lease = RetainingLease()
    frozen = Ledger()
    states = [NS(lease=lease) for _ in range(10)]
    graph = object()
    with pytest.raises(ValueError, match="multiple graphs"):
        with collect_at_validation_end(None, states, frozen, "row_order", None, None, {}):
            lease.retain_graph(graph)
            lease.retain_graph(object())
    assert lease.retained == [graph]
    assert "retain_graph" not in vars(lease) and "validate" not in vars(frozen)
    with pytest.raises(ValueError, match="no captured graph"):
        with collect_at_validation_end(None, states, frozen, "row_order", None, None, {}):
            for ordinal, state in enumerate(states):
                frozen.validate(state, None, ordinal)
    assert "retain_graph" not in vars(lease) and "validate" not in vars(frozen)
