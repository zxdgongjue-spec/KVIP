# SPDX-License-Identifier: Apache-2.0
from decimal import Decimal
import json
from pathlib import Path

import pytest

import qli_v2_profile as profile


def _trace(li="QuantLightningIndexerV2"):
    origin = Decimal("1790654912754701.303")
    events = [
        dict(ph="X", name="lifetch_measured_graph", ts=str(origin), dur=200),
        dict(ph="M", name="process_name", pid=9, args={"name": "Ascend Hardware"}),
        dict(ph="X", name="QuantLightningIndexer", ts=str(origin), dur=10, cat="cpu_op"),
        dict(ph="X", name="QuantLightningIndexerV2Metadata", ts=str(origin - 5), dur=2,
             pid=9, args={"Task Type": "AICPU"}),
        dict(ph="X", name="notify", ts=str(origin), dur=1, pid=9, args={"Task Type": "NOTIFY_WAIT"}),
    ]
    for i in range(10):
        for name, task, offset, duration in (
            (li, "MIX_AIC", 2, 6),
            ("A5LiduFusedBatchGetPrepareMtp", "AI_VECTOR_CORE", 9, 2),
            ("KvafExecuteBatchGetAivKernelV3", "AI_VECTOR_CORE", 12, 3),
        ):
            events.append(dict(ph="X", ts=str(origin + i * 20 + offset), dur=duration, name=name, pid=9,
                               args={"Task Type": task, "Task Id": i, "Physic Stream Id": 7}))
    return events


@pytest.mark.parametrize("symbol", ["QuantLightningIndexerV2", "VllmAscendQuantLightningIndexerV2",
                                    "quant_lightning_indexer_v2_fdc74cd4e721a142_mix_aic"])
def test_native_v2_exact_ten_calls(symbol):
    result = profile.decode_serial(_trace(symbol), 200)
    assert result["metadata_in_graph"] is False
    assert len(result["samples"]) == 10
    timing = result["timing"]
    assert timing["mean_us"] == 20
    assert timing["profiler_mean_us"] == 13
    assert timing["stage_mean_us"] == {"li": 6, "lidu_prepare": 2, "fetch": 3}
    assert timing["inter_kernel_gap_mean_us"] == 2


def test_mixed_records_are_one_launch_only_with_same_identity_and_opposite_engine():
    events = _trace()
    first = events[5]
    partner = dict(first, ts=str(Decimal(first["ts"]) + 1), args={**first["args"], "Task Type": "MIX_AIV"})
    events.append(partner)
    result = profile.decode_serial(events, 200)
    assert result["timing"]["stage_samples_us"]["li"] == [7] + [6] * 9
    for key, bad in [("Task Id", 92), ("Physic Stream Id", 8), ("Task Type", "MIX_AIC")]:
        changed = dict(partner, args={**partner["args"], key: bad})
        with pytest.raises(ValueError, match="Ambiguous"):
            profile.decode_serial(events[:-1] + [changed], 200)


@pytest.mark.parametrize("symbol", ["QuantLightningIndexer", "QuantLightningIndexerV3",
                                    "A5P10QuantLightningIndexerV2", "VllmAscendQuantLightningIndexerV2Metadata",
                                    "QuantLightningIndexerV2_V3"])
def test_reject_non_native_v2_even_when_op_type_claims_v2(symbol):
    events = _trace()
    events[5]["name"] = symbol
    events[5]["args"]["Op Type"] = "QuantLightningIndexerV2"
    with pytest.raises(ValueError, match="Expected a QuantLightningIndexerV2"):
        profile.decode_serial(events, 200)


@pytest.mark.parametrize("index", [5, 6, 7])
def test_missing_stage(index):
    events = _trace()
    del events[index]
    with pytest.raises(ValueError, match="Expected 10 serial"):
        profile.decode_serial(events, 200)


def test_metadata_or_extra_compute_in_graph_is_fatal():
    events = _trace()
    for name in ["QuantLightningIndexerV2Metadata", "RunCpuKernel", "unexpected"]:
        extra = dict(events[3], name=name, ts=events[0]["ts"], cat="AI_CPU")
        with pytest.raises(ValueError):
            profile.decode_serial(events + [extra], 200)


def test_order_and_graph_span_are_checked():
    events = _trace()
    with pytest.raises(ValueError, match="exceeds"):
        profile.decode_serial(events, 180)
    events[6]["ts"] = events[5]["ts"]
    with pytest.raises(ValueError, match="Out-of-order"):
        profile.decode_serial(events, 200)


def test_single_separate_replay_in_fresh_folder(monkeypatch, tmp_path):
    captures = []
    (tmp_path / "trace.json").write_text("stale")

    def capture(torch, graph, *, calls, folder, stream):
        captures.append((torch, graph, calls, stream))
        assert folder.parent == tmp_path and not (folder / "trace.json").exists()
        return _trace(), "lifetch_measured_graph", 200, folder / "trace.json"

    monkeypatch.setattr(profile, "capture_graph_events", capture)
    result = profile.profile_serial("torch", "graph", "stream", tmp_path)
    assert captures == [("torch", "graph", 10, "stream")]
    output = json.loads(Path(result["trace"]).with_name("graph_profile.json").read_text())
    assert output["timing"]["graph_calls"] == 10
