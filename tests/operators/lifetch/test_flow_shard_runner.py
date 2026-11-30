# SPDX-License-Identifier: Apache-2.0
import gzip
import json
from pathlib import Path

import pytest

import flow_shard_runner as runner
from cq_credit_arms import credit_arms, final_shape
from merge_flow_shards import merge
from flow_shard_plan import SHARDS, GROUPS, BATCHES, verify_partition


def test_four_disjoint_families_cover_all_expanded_rules():
    verify_partition()
    arms = [a for weights in SHARDS.values() for a in weights]
    assert len(arms) == len(set(arms)) == 29
    assert len({a[0] for a in SHARDS.values()}) == 4


@pytest.mark.parametrize(("site", "name"),[("B24","small3"),("B20","small2"),("B16","quarter3"),("B12","single")])
def test_deadline_resume_all_cells_and_standalone_confirmation(tmp_path, monkeypatch, site, name):
    rev, boot, card = "c"*40, "test-boot", 3
    target = SHARDS[name][0]
    calls = []
    budget = []
    baseline = dict(root="archive", blocks={"1": {"graph":100.}, "2": {"graph":100.}}, mean_us={"graph":100.})
    spec = credit_arms(full=True, expanded=True)
    monkeypatch.setenv("PEER_EXPANDED_GRID","1")
    def device(argv, *, env, check):
        assert env["PEER_MATRIX_SCORER"] == "current" and env["PEER_CREDIT_SHARD"] == name and check
        lane = env["PEER_CREDIT_PASS"]
        root = tmp_path / "peer-baseline" / f"large-q4-cq-credit-flow-{name}-{lane}-{site}-NPU{card}-{rev}-{boot}"
        root.mkdir(exist_ok=True)
        (root/"physical_npu.txt").write_text(str(card))
        arms = tuple(env["PEER_CREDIT_ARMS"].split())
        assert set(arms) <= {*SHARDS[name], "off"}
        calls.append((lane,arms))
        for bs in map(int, env["PEER_FLOW_BATCHES"].split()):
            for g in map(int, env["PEER_FLOW_GROUPS"].split()):
                if budget and (bs,g) == budget[0]:
                    Path(env["PEER_SHARD_PAUSE_FILE"]).write_text(f"PAUSE BS{bs} G{g}")
                    return
                path = root / f"g{g}-bs{bs}-cq-credit-flow.json"
                data = json.loads(path.read_bytes()) if path.exists() else dict(
                    site=site, card=card, group=g, batch=bs, scorer="current", study="cq-credit-flow",
                    mode="natural", clock_diagnostics={}, aggregate={}, versions={}, blocks=[dict(arms={}),dict(arms={})],
                    same_card_archived_serial=baseline if site=="B24" else None)
                for arm in arms:
                    pool,count = spec[arm]
                    t = 83. if arm==target else 112.
                    shape = final_shape(arm)
                    data["aggregate"][arm] = dict(profiled_graph=t, prefetch_pool_tokens=pool,
                                                    terminal_long_row_batches=count,terminal_final_shape=shape)
                    data["versions"][arm] = dict(li_binary_sha256=f"{pool:064x}",tail_binary_sha256=arm.ljust(64,'c'))
                    if env["PEER_FLOW_CLOCKS"]=="1" and g==7 and bs==32:
                        data["clock_diagnostics"][arm] = {}
                    for i, block in enumerate(data["blocks"], start=1):
                        block["arms"][arm] = dict(profiled_graph=t,graph=t,LI=40.,tail=t-40.,terminal_final_shape=shape)
                        raw = root / arm / f"g{g}/bs{bs}/block{i}/fused"
                        raw.mkdir(parents=True, exist_ok=True)
                        (raw/"packed_result.json").write_text("{}")
                        (raw/"placement_verified").touch()
                path.write_text(json.dumps(data))
    monkeypatch.setattr(runner.subprocess, "run", device)
    args=(tmp_path,rev,site,card,name,6.5,tmp_path,boot)
    budget.append((28,7))
    runner.run(*args)
    export, = (tmp_path/"peer-baseline").glob("flow-shard-*/*.json.gz")
    with gzip.open(export) as f:
        partial=json.load(f)
    assert not merge([partial])["complete"]
    assert not partial["complete"] and partial["state"]=="time_window_ended" and 0<partial["checked_candidate_cells"]<20
    budget.clear()
    runner.run(*args)
    with gzip.open(export) as f:
        done=json.load(f)
    joined = merge([done])
    assert len(joined["missing_shards"]) == 3
    assert done["complete"] and done["checked_candidate_cells"]==len(SHARDS[name])*len(GROUPS)*len(BATCHES)
    assert len(done["cells"])==20 and len(done["per_batch"])==4
    expected = "CONFIRMED_15" if site=="B24" else "HISTORICAL_SCREEN_ONLY"
    assert all(b["status"]==expected for b in done["per_batch"].values())
    prior=len(calls)
    runner.run(*args)
    assert len(calls)==prior
