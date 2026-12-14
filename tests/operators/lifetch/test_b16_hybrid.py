# SPDX-License-Identifier: Apache-2.0
"""Independent selection and confirmation of a four-ticket hybrid split."""
import csv
from contextlib import redirect_stdout
from copy import deepcopy
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import b16_hybrid as hybrid
import b16_official as official
from b16_ccu_probe import HYBRID_ORDERS
from b16_stage_diagnostics import striped_worker_reads
from reporting import timing_summary
from test_b16_official import log_for
import v2_bench

RUNNER = Path(__file__).parent / "b16_ccu.sh"


def _headers(tickets, width, sequence):
    groups = []
    for i in range(0, len(tickets), 4):
        total = sum(tickets[i:i+width])
        loads = striped_worker_reads(total, 7)
        groups.append(dict(reads=total, worker_reads=loads, active_workers=sum(v > 0 for v in loads),
                           sequence=sequence, stripe_block=0x731))
    return groups


def _proof(counts, width):
    n = len(counts)
    proof = dict(input_sha256="a"*64, initial_sha256="b"*64, logical_sha256="c"*64, counts=counts,
                 cold_per_query=[[v]*4 for v in counts], actual_miss_pct=100*sum(counts)/(n*2048),
                 checked_replay=20, retained_gets=0, retained_unchanged=True, aiv_posted=sum(counts)*20,
                 post_headers=[], retained_headers=[],
                 captured_launches=dict(mix=[[0, n]], ccu_get=[[i, i+4] for i in range(0, n, 4)] if width else []))
    if width:
        # The last replay reverses the FIFO order. Extrapolating it to
        # every replay would misreport the actual transport split.
        tickets = counts[::-1]
        final = _headers(tickets, width, 24)
        ccu = 19 * sum(h["reads"] for h in _headers(counts, width, 23)) + sum(h["reads"] for h in final)
        proof.update(ticket_counts=tickets, hybrid_tickets=width, ccu_posted=ccu, aiv_posted=sum(counts)*20-ccu,
                     post_headers=final, retained_headers=_headers([0]*n, width, 25))
    return proof


@pytest.mark.parametrize("key,width", HYBRID_ORDERS.items())
def test_hybrid_split_uses_actual_ticket_order_and_both_windows(key, width):
    proof = _proof(list(range(100, 116)), width)
    assert proof["ccu_posted"] != 20 * sum(h["reads"] for h in proof["post_headers"])
    hybrid.check_split(proof, key, 20)
    for field, value in (("ticket_counts", proof["counts"]), ("ticket_counts", [100]*16),
                         ("hybrid_tickets", 0), ("aiv_posted", 0), ("ccu_posted", proof["ccu_posted"]+1)):
        with pytest.raises(ValueError):
            hybrid.check_split(dict(proof, **{field: value}), key, 20)
    with pytest.raises(ValueError):
        hybrid.check_split(dict(proof, aiv_posted=proof["aiv_posted"] + 1000,
                                ccu_posted=proof["ccu_posted"] - 1000), key, 20)
    for name in ("post_headers", "retained_headers"):
        broken = deepcopy(proof)
        broken[name][-1]["sequence"] -= 1
        with pytest.raises(ValueError):
            hybrid.check_split(broken, key, 20)


def _mock_log(batch):
    return ("HYBRID_AIV ready=1 workers=4 jettys=1,2,3,4 tpns=4,3,9,9\n"
            + log_for(batch).replace("READY device=", "READY tpns=[1,2,3,4,5,6,7] device="))


def test_hybrid_checks_distinct_jettys_but_allows_shared_paths(tmp_path):
    path = tmp_path / "sample.log"
    path.write_text(_mock_log(16))
    assert hybrid.read_hybrid_transport(path)["shared_tpns"] == 2
    path.write_text(_mock_log(16).replace("jettys=1,2,3,4", "jettys=1,2,3,1"))
    with pytest.raises(ValueError, match="geometry"):
        hybrid.read_hybrid_transport(path)


@pytest.fixture(scope="module")
def screening(tmp_path_factory):
    root = tmp_path_factory.mktemp("matrix") / "b16-lifetch-ccu-npu1.abcdef"
    root.mkdir()
    (root / "hybrid-ccu").write_text(hybrid.screen_plan())
    (root / "run.log").write_text("test\n")
    library = root / "build-npu/bin/kvaf_execute_batch_get_kernels.o"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"test")

    def measure(cfg, publish, *, stateful):
        p = cfg.ccu_probe
        assert p.official and stateful and not p.official_profile
        assert (cfg.fetch_aiv_count, cfg.post_aiv_count, cfg.warmup, cfg.iterations) == (4, 16, 4, 20)
        if p.uses_ccu:
            assert p.hybrid_tickets == HYBRID_ORDERS[p.arm] and p.stripe_block == 0x731
            assert os.environ["KVAF_CCU_POST_GROUPS"] == str(cfg.batch // 4)
        p.captured_direct_join = p.uses_ccu
        counts = list(range(100, 100 + cfg.batch))
        p.official_evidence = _proof(counts, p.hybrid_tickets)
        if folder == root:
            winner = cfg.batch // 8 - 1
            # The alternative with a smaller mean has a worse P50.
            samples = ([100.]*20 if not p.uses_ccu else [90.]*20 if p.hybrid_tickets == winner
                       else [77.]*9 + [97.]*11)
        else:
            samples = ([105.]*20 if not p.uses_ccu else [95.]*20 if cfg.miss_percent == 5
                       else [104.]*11 + [114.]*9 if cfg.miss_percent == 10 else [110.]*20)
        publish(timing_summary(samples), counts)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(os, "environ", dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="1"))
        patch.setattr(v2_bench, "measure_v2_case", measure)
        for folder in (root, root / "confirm"):
            if folder != root:
                hybrid.select(root)
            for line in (folder / "hybrid-ccu").read_text().splitlines():
                case, *keys = line.split()
                path = folder / case
                path.mkdir()
                batch, _ = official.cases()[case]
                for key in keys:
                    aiv = key == official.AIV
                    args = SimpleNamespace(arm="aiv" if aiv else key, historical=aiv, physical_device=1, device=0,
                                           peer="127.0.0.1:5001", kvaf_root=root,
                                           out=path / f"{key}.json", audit_log=path / f"{key}.log")
                    source = dict(revision=official.MAIN if aiv else "f"*40,
                                  tree=official.MAIN_TREE if aiv else "d"*40,
                                  source_sha256="a"*64, builder_sha256="b"*64)
                    with args.audit_log.open("w") as stream, redirect_stdout(stream):
                        print("control" if aiv else _mock_log(batch))
                        official.run_worker(args, library, source, "f"*40)
    return root


def test_hybrid_selects_before_independent_reverse_confirmation(screening):
    screen = hybrid.screen_plan().splitlines()
    confirm = (screening / "confirm/hybrid-ccu").read_text().splitlines()
    assert len(screen) == len(confirm) == 9
    for line, replay in zip(screen, confirm):
        name, *keys = line.split()
        batch, _ = official.cases()[name]
        chosen = f"ccu-hybrid-t{batch//8-1}"
        assert replay.split() == [name, *(k for k in reversed(keys) if k in (official.AIV, chosen))]
    env = dict(os.environ, PEER_REPLAY_PYTHON=sys.executable)
    for op in ("--compare", "--archive"):
        subprocess.run(["bash", str(RUNNER), op, str(screening)], env=env, check=True, timeout=30)
    result = json.loads((screening / "compare.json").read_text())
    assert result["phase"] == "confirm"
    assert result["summary"] == dict(cases=9, mean_wins=3, p50_wins=6, mean_and_p50_wins=3, correctness="PASS")
    assert all(r["aiv_mean_us"] == 105 for r in result["rows"])
    assert len(list(csv.DictReader((screening / "screening.csv").read_text().splitlines()))) == 27
    assert len(list(csv.DictReader((screening / "results.csv").read_text().splitlines()))) == 9
    with tarfile.open(screening.parent / "ccu-perf-analysis-abcdef.tar.gz") as stream:
        assert len(stream.getnames()) == 115
        assert "confirm/miss5-bs16/ccu-hybrid-t1.json" in stream.getnames()
        assert "confirm/miss5-bs16/ccu-hybrid-t2.json" not in stream.getnames()


@pytest.mark.parametrize("fault", ("selection", "reuse", "same_id", "split", "log", "order"))
def test_hybrid_rejects_reuse_and_tampering(screening, fault):
    folder = screening / "confirm/miss5-bs16"
    key = "ccu-hybrid-t1"
    candidate = folder / f"{key}.json"
    path = candidate
    data = json.loads(path.read_text())
    if fault == "selection":
        path = screening / "selection.json"
        data = json.loads(path.read_text())
        data["selected"][folder.name] = "ccu-hybrid-t2"
    elif fault == "reuse":
        data = json.loads((screening / folder.name / candidate.name).read_text())
    elif fault == "same_id":
        data["trial"]["id"] = json.loads((folder / "historical-aiv.json").read_text())["trial"]["id"]
    elif fault == "split":
        data["evidence"]["ccu_posted"] += 1
    elif fault == "log":
        path = folder / f"{key}.log"
    elif fault == "order":
        path = folder.parent / "hybrid-ccu"
    before = path.read_text()
    try:
        path.write_text("" if fault in ("log", "order") else json.dumps(data))
        with pytest.raises(ValueError):
            official.compare(screening)
    finally:
        path.write_text(before)
