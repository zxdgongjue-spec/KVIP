# SPDX-License-Identifier: Apache-2.0
import gzip
import json

import credit_strategy_grid as grid
from cq_credit_arms import credit_arms


def test_priority_resume_full_matrix_and_independent_confirmation(tmp_path, monkeypatch):
    rev, boot = "c" * 40, "test-boot"
    invocations = []
    spec = credit_arms(full=True)
    measured = set()

    def device(argv, *, env, check):
        assert check and env["PEER_MATRIX_SCORER"] == "current"
        assert argv[-3:] == ["b24", "3", "cq-credit-flow"]
        lane = env["PEER_CREDIT_PASS"]
        root = tmp_path / "peer-baseline" / f"large-q4-cq-credit-flow-{lane}-B24-NPU3-{rev}-{boot}"
        root.mkdir(parents=True, exist_ok=True)
        (root / "physical_npu.txt").write_text("3")
        arms = tuple(env["PEER_CREDIT_ARMS"].split())
        groups = tuple(map(int, env["PEER_FLOW_GROUPS"].split()))
        sizes = tuple(map(int, env["PEER_FLOW_BATCHES"].split()))
        invocations.append((lane, groups, sizes, arms))
        for g in groups:
            for bs in sizes:
                file = root / f"g{g}-bs{bs}-cq-credit-flow.json"
                data = json.loads(file.read_bytes()) if file.exists() else dict(
                    site="B24", card=3, group=g, batch=bs, scorer="current", study="cq-credit-flow",
                    mode="natural", clock_diagnostics={}, aggregate={}, versions={},
                    blocks=[dict(arms={}),dict(arms={})], same_card_archived_serial=dict(
                        root="local", blocks={"1":dict(graph=100.),"2":dict(graph=100.)}, mean_us=dict(graph=100.)))
                for a in arms:
                    measured.add((lane,g,bs,a))
                    pool, batches = spec[a]
                    t = 80. if a == "both12288" else 90.
                    data["aggregate"][a] = dict(prefetch_pool_tokens=pool, terminal_long_row_batches=batches,
                                                profiled_graph=t)
                    data["versions"][a] = dict(li_binary_sha256=f"{pool:064x}",tail_binary_sha256=f"{batches:064x}")
                    if env["PEER_FLOW_CLOCKS"] == "1" and g == 7 and bs == 32:
                        data["clock_diagnostics"][a] = {"calls":10}
                    for i, block in enumerate(data["blocks"], start=1):
                        block["arms"][a] = dict(profiled_graph=t, LI=50., tail=t-50.)
                        cell = root / a / f"g{g}/bs{bs}/block{i}/fused"
                        cell.mkdir(parents=True, exist_ok=True)
                        (cell / "placement_verified").touch()
                        (cell / "packed_result.json").write_text("{}")
                file.write_text(json.dumps(data))

    monkeypatch.setattr(grid.subprocess, "run", device)
    monkeypatch.setenv("PEER_FINAL_BATCHES", "4")
    args = (tmp_path, rev, "B24", 3)
    grid.execute(*args, "priority", tmp_path, boot)
    assert invocations[0] == ("search", (7,), (32,), grid.FIRST)
    assert len(measured) == 20 * len(grid.PRIORITY)
    grid.execute(*args, "run", tmp_path, boot)
    assert sum(lane == "search" for lane, *_ in measured) == 20 * 16
    assert sum(lane == "confirm-both12288" for lane, *_ in measured) == 20 * 2
    out, = (tmp_path / "peer-baseline").glob("large-q4-credit-grid-*")
    with gzip.open(out/"credit-grid-evidence.json.gz", "rt") as f:
        evidence = json.load(f)
    assert len(evidence["search"]) == len(evidence["confirmation"]) == 20
    assert all(row["status"] == "CONFIRMED_20" for row in evidence["ranking"]["batches"])
    count = len(invocations)
    grid.execute(*args, "run", tmp_path, boot)
    assert len(invocations) == count
