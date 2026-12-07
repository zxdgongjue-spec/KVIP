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


def test_matrix_runs_all_36_checkpoint_resume_and_report(tmp_path, monkeypatch):
    # Shrink just the local score table. Keep real 2048-wide selections, Q4,
    # all batch sizes and graph/phase sample counts.
    monkeypatch.setattr(m, "HISTORY", 4096)
    monkeypatch.setattr(m, "RESIDENT", 4096)
    binary = tmp_path / "dummy.so"
    binary.write_bytes(b"test")
    monkeypatch.setattr(m, "runtime_config", lambda args: dict(
        input="real", miss_percent=None, library=binary, pr55_packed=True))
    calls = []

    def fake(config, publish, *, diagnostic_folder):
        b, p, arm = config.batch, config.miss_percent, config.pr55_arm
        assert config.input == "synthetic" and config.seed == 43
        calls.append((b, p, arm))
        oracle = config.miss_oracle
        ids = oracle.seed_selection(choices(b))
        hot = np.full((b, m.RESIDENT), -1, np.int32)
        size = round(m.TOPK * (1 - p / 100))
        hot[:, :size] = np.arange(size)
        oracle.bind(arm, ids, ids, ids, hot)
        if arm == "fused":
            oracle.set_scores(np.ones((b, 4, m.HISTORY), np.uint16))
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
                    actual_key=[m.HISTORY]*b, li_v2_mask=0, serial_get_workers=2, li_v2_launches=10,
                    misses_per_call=[[m.TOPK-size]*b]*10)

    monkeypatch.setattr(v2_bench, "measure_v2_case", fake)
    original = Path.read_text
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **kw: "test-boot" if self.name == "boot_id"
                        else original(self, *a, **kw))
    for batch in m.BATCHES:
        args = SimpleNamespace(output=tmp_path, batch=batch, card=7)
        m.run(args)
    m.report(tmp_path)
    assert len(calls) == 144
    assert [a for _, _, a in calls] == ["serial", "fused", "fused", "serial"] * 36
    assert (tmp_path / "summary.md").read_text().count("+20.00%") == 36
    case = tmp_path / "bs32/miss15"
    item = json.loads((case / "summary.json").read_text())
    assert item["arms"]["fused"]["actual_miss_pct"] == pytest.approx(100*307/2048)
    (case / "block2/pair.json").unlink()
    m.run(args)
    assert calls[144:] == [(32, 15, "fused"), (32, 15, "serial")]
    args.card = 0
    with pytest.raises(ValueError, match="checkpoint"):
        m.run(args)
