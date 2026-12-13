# SPDX-License-Identifier: Apache-2.0
"""Exercise the complete official matrix without a device or a live DDR service."""
import csv
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from types import SimpleNamespace

import pytest

import b16_official as bench
from b16_ccu_probe import post_partitions
from b16_stage_diagnostics import striped_worker_reads
from reporting import timing_summary
import v2_bench


RUNNER = Path(__file__).parent / "b16_ccu.sh"


def headers(counts, sequence):
    groups = []
    for n in post_partitions(counts, 896)["aligned"]:
        loads = striped_worker_reads(n, 7)
        groups.append(dict(worker_reads=loads, active_workers=sum(k > 0 for k in loads),
                           reads=n, sequence=sequence, stripe_block=0x3B1))
    return groups


def log_for(batch):
    groups = batch // 4
    return ("[KVAF_CCU] READY device=0 physical=1 mode=loop resolver=aiv workers=7 aiv_cores=2 wave_reads=64 "
            "prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 rolling_cke=1 mix_gate=1 "
            "fused_tail=1 post_chain=1 post_rotate=1 post_overlap=1 post_gsa8=0 post_step=3 post_pivot=0 "
            "post_stream=1 post_credit=16 post_ahead=15 post_prefetch=1 ordinary_count=600 mix_start=4200 "
            f"mix_count=998 static_instructions=11186 post_groups={groups}\n"
            "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers=7\n"
            + "[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers=7 wave_reads=64 stripe=1\n" * groups
            + f"[KVAF_CCU] GRAPH_CHAIN leases={groups} missions=7 joins=1 profile=0\n")


def mock_measure(cfg, publish, *, stateful):
    n, p = cfg.batch, cfg.ccu_probe
    assert stateful and p.official and p.official_batch == n and p.seed_cpu_pull
    assert (cfg.history, cfg.resident, cfg.batch_per_round, cfg.post_aiv_count) == (131072, 16384, 2, 16)
    assert cfg.fetch_aiv_count == (0 if p.uses_ccu else 4)
    assert cfg.iterations == 20 and cfg.warmup == 4 and cfg.seed == 43
    if p.uses_ccu:
        assert os.environ["KVAF_CCU_POST_GROUPS"] == str(n // 4)
        assert os.environ["KVAF_CCU_POST_PREFETCH"] == "1"
        assert os.environ["KVAF_CCU_POST_AHEAD"] == "15"
        assert os.environ["KVAF_CCU_POST_CREDIT"] == "16"
        assert os.environ["KVAF_CCU_WORKERS"] == "7"
    else:
        assert "KVAF_CCU_POST_GROUPS" not in os.environ
    p.captured_direct_join = p.uses_ccu
    cold = int(cfg.miss_percent * 20)
    counts = [cold * 3] * n
    p.official_evidence = dict(input_sha256="a"*64, initial_sha256="b"*64, logical_sha256="c"*64, counts=counts,
        cold_per_query=[[cold]*4 for _ in counts], actual_miss_pct=100*cold/2048, checked_replay=20,
        retained_gets=0, retained_unchanged=True, aiv_posted=0 if p.uses_ccu else sum(counts)*20,
        post_headers=headers(counts, 24) if p.uses_ccu else [],
        retained_headers=headers([0]*n, 25) if p.uses_ccu else [],
        captured_launches=dict(mix=[[0, n]], ccu_get=[[i, i+4] for i in range(0, n, 4)] if p.uses_ccu else []))
    publish(timing_summary([100.0 if not p.uses_ccu else 100.0 + n - 24] * 20), counts)


@pytest.fixture()
def matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(os, "environ", dict(os.environ, ASCEND_RT_VISIBLE_DEVICES="1"))
    monkeypatch.setattr(v2_bench, "measure_v2_case", mock_measure)
    folder = tmp_path / "b16-lifetch-ccu-npu1.abc123"
    folder.mkdir()
    (folder / "official-ccu").write_text(bench.plan())
    (folder / "run.log").write_text("test\n")
    library = folder / "build-npu/bin/kvaf_execute_batch_get_kernels.o"
    library.parent.mkdir(parents=True)
    library.write_bytes(b"test")
    for line in bench.plan().splitlines():
        case, *keys = line.split()
        sub = folder / case
        sub.mkdir()
        batch, _ = bench.cases()[case]
        for key in keys:
            aiv = key == bench.AIV
            args = SimpleNamespace(arm="aiv" if aiv else bench.CCU, historical=aiv, physical_device=1, device=0,
                                   peer="127.0.0.1:50001", kvaf_root=folder,
                                   out=sub / f"{key}.json", audit_log=sub / f"{key}.log")
            args.audit_log.write_text("control\n" if aiv else log_for(batch))
            source = dict(revision=bench.MAIN if aiv else "f"*40, tree=bench.MAIN_TREE if aiv else "d"*40,
                          source_sha256="a"*64, builder_sha256="b"*64)
            bench.run_worker(args, library, source, "f"*40)
    return folder


def test_official_plan_reports_and_archives_only_paired_arms(matrix):
    assert list(bench.cases()) == [f"miss{m}-bs{b}" for m in (5, 10, 20) for b in (16, 24, 32)]
    assert [line.split()[1] for line in bench.plan().splitlines()] == [bench.AIV, bench.CCU]*4 + [bench.AIV]
    env = dict(os.environ, PEER_REPLAY_PYTHON=sys.executable)
    for mode in ("--compare", "--archive"):
        subprocess.run(["bash", RUNNER, mode, matrix], env=env, check=True, timeout=30)
    doc = json.loads((matrix / "compare.json").read_text())
    assert doc["summary"] == dict(cases=9, mean_wins=3, p50_wins=3, mean_and_p50_wins=3, correctness="PASS")
    rows = list(csv.DictReader((matrix / "results.csv").read_text().splitlines()))
    assert len(rows) == 9 and float(rows[0]["speedup"]) == 100/92
    assert float(rows[0]["aiv_graph_GBps"]) == 4800*656/100000
    assert float(rows[-1]["ccu_minus_aiv_mean_us"]) == 8
    with tarfile.open(matrix.parent / "ccu-perf-analysis-abc123.tar.gz") as tar:
        assert len(tar.getnames()) == 40
        assert "results.csv" in tar.getnames()
        assert not any("build-npu" in name for name in tar.getnames())


@pytest.mark.parametrize("section,field,value", [
    ("evidence", "logical_sha256", "1"*64), ("evidence", "input_sha256", "1"*64),
    ("evidence", "initial_sha256", "1"*64), ("platform", "physical_npu", 2),
    ("evidence", "retained_gets", 1), ("timing", "samples", 19), ("timing", "mean_us", 3.0),
    ("evidence", "post_headers", []), ("settings", "batch_per_round", 4),
])
def test_official_fail_closed(matrix, section, field, value):
    path = matrix / "miss10-bs24" / (bench.CCU + ".json")
    record = json.loads(path.read_text())
    record[section][field] = value
    path.write_text(json.dumps(record))
    with pytest.raises(ValueError):
        bench.compare(matrix)
    assert not (matrix / "compare.json").exists()


@pytest.mark.parametrize("old,new", [("leases=8", "leases=5"), ("post_groups=8", "post_groups=6"),
                                      ("resolver_blocks=0", "resolver_blocks=2"), ("profile=0", "profile=1"),
                                      ("mix_count=998", "mix_count=987")])
def test_official_rejects_wrong_program(tmp_path, old, new):
    log = tmp_path / "wrong.log"
    log.write_text(log_for(32).replace(old, new))
    with pytest.raises(ValueError):
        bench.read_transport(log, bench.CCU, 32, 1)
