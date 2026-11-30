# SPDX-License-Identifier: Apache-2.0
"""Regression coverage for ten-call graph ordering and two quota-specific references."""
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import pytest

from support import window_flow_worker as worker


class Graph:
    def replay(self):
        pass

    def reset(self):
        pass


class Stream:
    def synchronize(self):
        pass


def test_reverse_order_same_graph_and_replay_protocol(monkeypatch, tmp_path):
    run = worker.FlowReplay.__new__(worker.FlowReplay)
    stream = Stream()
    npu = SimpleNamespace(NPUGraph=Graph, Stream=Stream, stream=lambda _: nullcontext(),
                          graph=lambda *a, **kw: nullcontext())
    run.torch = SimpleNamespace(npu=npu)
    run.states = [SimpleNamespace(lease=SimpleNamespace(capture_scope=nullcontext), forward=lambda: None)] * 10
    run.stream, run.li_symbol, run.tail_symbol = stream, "LI", "tail"
    run.directory, run.config, run.pending = tmp_path, SimpleNamespace(warmup=4), False
    run.journals, run.reference_address_checks = {}, {}
    run.setup = run.configure = run.restore = lambda *args: None
    run.finish = lambda: setattr(run, "pending", False)
    remembered, submissions = [], []

    def report(label, guarded, remember):
        if remember:
            remembered.append(label)
        return {}

    def official(torch, graph, *, calls, folder, **kw):
        assert calls == 10
        graph.replay()
        submissions.append((graph.graph, Path(folder).name))
        graph.completed()
        return {"packed": {"graph_mean_us": 100.0}}

    run.read_arm = report
    monkeypatch.setattr(worker, "profile_graph_batch", official)
    natural = run.blocks([1024, 384], False)
    assert remembered == ["full", "cap"]
    assert [r["order"] for r in natural] == [list(worker.ORDER), list(worker.ORDER[::-1])]
    assert len(set(g for g, _ in submissions)) == 1 and len(submissions) == 8
    controlled = run.blocks([384], True)
    assert [r["order"] for r in controlled] == [["cap", "cap_cq"], ["cap_cq", "cap"]]
    assert remembered == ["full", "cap"] and len(submissions) == 12
    assert not run.blocks([], True)
    run.run_orders([["full"]], False, reference_arms={"full"}, warmup=0, reference_only=True)
    assert remembered == ["full", "cap", "full"] and len(submissions) == 12


def test_drift_or_absent_intervention():
    def arm(work, retired):
        return dict(work=[work]*10, cq=[{"early_cqes_by_window": [0,0,retired,0]}]*10)
    b = dict(arms={"full":arm("old",0), "cap":arm("small",0),
                   "cap_cq":arm("other",1), "cq":arm("new",0)})
    assert worker.required_controls([b,b]) == [384]
    b["arms"]["cq"] = arm("new",3)
    assert worker.required_controls([b,b]) == [1024,384]
    b["arms"]["cap_cq"] = arm("small",1)
    assert worker.required_controls([b,b]) == [1024]


def test_repeat_graph_submission_blocked():
    measured = worker.OfficialGraph(Graph())
    measured.replay()
    with pytest.raises(RuntimeError, match="second"):
        measured.replay()


def test_torch_live_context_keeps_quota_and_private_offsets_in_graph_bound_storage():
    torch = pytest.importorskip("torch")
    import numpy as np

    ctx = torch.zeros(352, dtype=torch.uint8)
    ctx.view(torch.int32)[30:32] = torch.tensor([1024, 256], dtype=torch.int32)
    f = SimpleNamespace(_context=ctx, bindings=torch.zeros(16,dtype=torch.int64),
                        workspace=torch.zeros(16,dtype=torch.int64), terminal=object(),
                        set_diagnostics=lambda value: None)
    f.bindings[14] = f.workspace[0] = ctx.data_ptr()
    s = SimpleNamespace(torch=torch, device="cpu", forward=f, history=131328, batch=32,
                        rotating=SimpleNamespace(runtime_shape=SimpleNamespace(rounds=4)),
                        large_window_launch=SimpleNamespace(matrix_li=True, window_flow=True))
    ids = np.full((32,4,256), -1, dtype=np.int32)
    counts = np.zeros((32,4),dtype=np.int32)
    worker.extend_state(s, ids, counts)
    s._bs20_stage_guard = torch.zeros((32,4,4), dtype=torch.int32)
    ptrs = f._context[352:].view(torch.int64).tolist()
    worker.set_row_budget([s],384)
    ids[0,0,:2] = [23,79]
    counts[0,0] = 2
    q, offsets = np.zeros_like(counts), np.zeros_like(counts)
    q[0] = [1,0,4,2]
    offsets[0] = [6,0,2,0]
    worker.activate_reference(s,(ids,counts,q,offsets))
    worker.set_mode(s,True)
    assert ptrs == f._context[352:].view(torch.int64).tolist()
    assert s.frozen_binding[1][0,0,:2].tolist() == [23,79]
    assert int(s.frozen_binding[3][0,0]) == 2
    assert s._bs20_stage_guard[0,:,1].tolist() == [6,0,2,0]
    assert int(s.frozen_binding[4][0,2,15]) == 1
    assert f._context.view(torch.int32)[30:32].tolist() == [384,256]
