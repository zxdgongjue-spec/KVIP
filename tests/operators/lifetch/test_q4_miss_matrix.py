# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the paired PR55 synthetic benchmark protocol."""
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
import q4_miss_matrix as m
import v2_bench


def choices(batch):
    return np.broadcast_to(np.arange(m.TOPK, dtype=np.int32), (batch, 4, m.TOPK)).copy()


def test_score_check_allows_only_ties_and_never_drops_an_earlier_serial_error():
    ids = choices(1)
    scores = np.zeros((1, 4, m.HISTORY), np.uint16)
    scores[..., :m.TOPK - 1] = 60000
    oracle = m.PairOracle(1, 5)
    oracle.validate_topk(ids)
    oracle.arm = "fused"
    oracle.set_scores(scores)
    tied = ids.copy()
    tied[:, :, -1] = m.HISTORY - 1
    oracle.validate_topk(tied)
    for token in (1, -1, m.HISTORY, m.TOPK + 1):
        bad = ids.copy()
        bad[:, 1, 0] = token
        with pytest.raises((AssertionError, ValueError)):
            oracle.validate_topk(bad)
    late = m.PairOracle(1, 5)
    late.validate_topk(bad)
    late.arm = "fused"
    with pytest.raises(AssertionError):
        late.set_scores(scores)


def test_seed_and_pair_signature():
    oracle = m.PairOracle(1, 10)
    ids = oracle.seed_selection(choices(1))
    hot = np.full((1, m.RESIDENT), -1, np.int32)
    n = round(m.TOPK * 0.9)
    hot[0, :n] = np.arange(n)
    oracle.bind("fused", ids, ids, ids, hot)
    with pytest.raises(ValueError, match="differs"):
        oracle.bind("serial", ids, ids + 1, ids, hot)
    hot[0, n] = n
    with pytest.raises(ValueError, match="prefix"):
        oracle.bind("serial", ids, ids, ids, hot)


def test_matrix_runs_72_checkpoint_resume_and_report(tmp_path, monkeypatch):
    binary = tmp_path / "dummy.so"
    binary.write_bytes(b"test")
    monkeypatch.setattr(m, "runtime_config", lambda args: dict(
        input="real", miss_percent=None, library=binary, pr55_packed=True))
    calls = []

    def fake(config, publish, *, diagnostic_folder):
        b, p, arm = config.batch, config.miss_percent, config.pr55_arm
        assert config.input == "synthetic" and config.seed == 43
        calls.append((config.history, b, p, arm))
        oracle = config.miss_oracle
        assert np.all(oracle.query_ends == config.history)
        proposed = choices(b)
        proposed[:, :, -1] = config.history - 1
        ids = oracle.seed_selection(proposed)
        assert np.all(ids[:, :, -1] == config.history - 1)
        hot = np.full((b, m.RESIDENT), -1, np.int32)
        size = round(m.TOPK * (1 - p / 100))
        hot[:, :size] = np.arange(size)
        oracle.bind(arm, ids, ids, ids, hot)
        if arm == "fused":
            scores = np.zeros((b, 4, config.history), np.uint16)
            scores[:, :, -1] = 1
            oracle.set_scores(scores)
        oracle.validate_topk(ids)
        for _ in range(10):
            oracle.record_call(ids)
        t = 100 if arm == "serial" else 80
        return dict(correctness="PASS", checked_calls=10, checked_rows=b*10, graph_calls=10,
                    measured_replays=1, graph_mean_us=t, graph_event_us=[t*10], graph_samples_us=[t],
                    LI_mean_us=50, LI_samples_us=[50]*10, tail_mean_us=t-50, tail_samples_us=[t-50]*10,
                    phase_diagnostic_calls=10, serial_li_version="QuantLightningIndexerV2",
                    metadata_policy="fixed_cohort", li_v2_provider=str(binary),
                    li_v2_provider_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                    actual_key=[config.history]*b, li_v2_mask=0, serial_get_workers=2, li_v2_launches=10,
                    misses_per_call=[[m.TOPK-size]*b]*10)

    monkeypatch.setattr(v2_bench, "measure_v2_case", fake)
    original = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: "test-boot" if self.name == "boot_id"
                        else original(self, *a, **kw))
    for h in (65536, 262144):
        folder = tmp_path / f"{h // 1024}K"
        for batch in m.BATCHES:
            args = SimpleNamespace(output=folder, batch=batch, card=7, history=h)
            m.run(args)
        m.report(folder, h)
        assert (folder / "summary.md").read_text().count(f"| {h // 1024}K |") == 36
    m.combine(tmp_path)
    combined = (tmp_path / "summary.md").read_text()
    assert "72/72" in combined and "| 128K |" not in combined
    assert len(calls) == 288
    assert [a for _, _, _, a in calls] == ["serial", "fused", "fused", "serial"] * 72
    case = tmp_path / "256K/bs32/miss15"
    item = json.loads((case / "summary.json").read_text())
    assert item["arms"]["fused"]["actual_miss_pct"] == pytest.approx(100*307/2048)
    (case / "block2/pair.json").unlink()
    m.run(args)
    assert calls[288:] == [(262144, 32, 15, "fused"), (262144, 32, 15, "serial")]
    args.card = 0
    with pytest.raises(ValueError, match="checkpoint"):
        m.run(args)
    args.card, args.history = 7, 65536
    with pytest.raises(ValueError, match="checkpoint"):
        m.run(args)
    with pytest.raises(ValueError, match="Foreign summary"):
        m.report(folder, 65536)
    item["physical_npu"] = 0
    (case / "summary.json").write_text(json.dumps(item))
    with pytest.raises(ValueError, match="Mixed"):
        m.combine(tmp_path)
    (case / "summary.json").unlink()
    with pytest.raises(ValueError, match="Incomplete"):
        m.combine(tmp_path)
