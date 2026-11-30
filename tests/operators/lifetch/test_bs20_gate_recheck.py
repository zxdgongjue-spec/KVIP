# SPDX-License-Identifier: Apache-2.0
import hashlib
import json

import pytest

import bs20_gate_recheck as review


def dump(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value))


@pytest.fixture
def completed(tmp_path, monkeypatch):
    # A single G7 cell in the original NPU7 two-phase layout and NPU0 live-pair layout.
    group = 7
    monkeypatch.setattr(review, "GROUPS", (group,))
    monkeypatch.setattr(review, "device_image", lambda path: path.read_bytes())
    protocol = dict(calls_per_graph=10, captured_graphs=1, independent_states=10, warmup_graph_submissions=4,
                    official_graph_submissions=1, official_calls=10, device_event_pairs=1)
    signature, cold, tail = "native-cache", "a" * 64, "b" * 64
    summaries, paths = {}, {}
    for card in (7, 0):
        rev = review.SUMMARIES[card][0]
        root = tmp_path / "peer-baseline" / f"run-{card}"
        root.mkdir(parents=True)
        (root / "physical_npu.txt").write_text(str(card))
        identity = dict(physical_npu=card, group=group, host="B20", batch=20, native="native",
                        donor_rows=[*range(16),2,6,10,14], sequence_sha256="trace-G7", physical_history=131328,
                        query_end_minmax=[130044,130047])
        def arm(graph, li, tail_us):
            return dict(mean_us=dict(graph=graph, LI=li, tail=tail_us), graph_protocol=protocol,
                        p50_us=dict(LI=li, tail=tail_us), traffic=dict(prefetch=123, final=456))
        natural_gate = dict(totals=dict(ineligible=600, ready=0, cleared=0, expired=200))
        frozen_gate = dict(totals=dict(ineligible=600, ready=2, cleared=14, expired=184))
        off_gate = dict(totals=dict(disabled=800))
        natural = dict(correctness="PASS", identity=identity, group=group, controller=rev,
                       combined_pair=True, stage_arm="fine_order", scope="natural", graph_protocol=protocol,
                       flow_off=arm(567.,307.,240.), flow_on=arm(550.,306.,226.), flow_order=["on","off"],
                       flow_diagnostics=dict(off=off_gate,on=natural_gate), flow_same_work_calls=0,
                       li_build_fingerprint=f"{signature}/{cold}", tail_build_fingerprint=tail)
        frozen = dict(correctness="PASS", graph_protocol=protocol, flow_same_work_calls=10,
                      flow_off=arm(547.,337.,191.), flow_on=arm(546.,337.,194.))
        if card == 0:
            frozen["flow_on"]["gate_receipt"] = frozen_gate
            frozen["flow_off"]["gate_receipt"] = off_gate
            natural["live_guarded"] = frozen
        else:
            frozen["flow_diagnostics"] = dict(off=off_gate,on=frozen_gate)
            dump(root/f"g{group}/rolling/candidate.json", frozen)
        dump(root / f"g{group}/natural/rolling/candidate.json", natural)
        case = {k:natural[k] for k in ("identity", "group", "graph_protocol", "flow_on", "flow_off", "flow_diagnostics")}
        case.update(natural_same_work_calls=0, guarded_same_work_calls=10)
        summary = tmp_path/f"B20-NPU{card}-BS20-tail-combined-{rev[:8]}.json"
        dump(summary, dict(controller=rev, result_root=str(root), site="B20", cases=[case]))
        summaries[card] = (rev, hashlib.sha256(summary.read_bytes()).hexdigest())
        sdk = (root / "kvaf-runtime-ncj2jyfy" if card == 0 else
               tmp_path / "fused-scan-sources/unified-sdk-813f1750-d6cfd392")
        cache = sdk / "build-npu/lifetch" / signature
        li = cache / f"four-ranks-{cold[:16]}/libtwo_cold_bridge.so"
        tail_so = cache / f"bs20-stage-{tail[:20]}/libbs20_stages.so"
        for path in (li, tail_so):
            path.parent.mkdir(parents=True)
            path.write_bytes(path.name.encode())
        paths[card] = (li, summary)
    monkeypatch.setattr(review, "SUMMARIES", summaries)
    return tmp_path, paths


def test_distinct_guard_schemas_and_card_specific_binaries(completed, capsys):
    work, files = completed
    review.main(work)
    report = capsys.readouterr().out
    assert "natural_LI_device_payload=MATCH natural_tail_device_payload=MATCH" in report
    for card in (0, 7):
        assert f"NPU{card} natural same_work=0/10 graph/LI/tail_saved_us=+17.00/+1.00/+14.00" in report
        line = next(line for line in report.splitlines() if f"NPU{card} fixed_GET " in line)
        assert "same_work=10/10 graph/LI/tail_saved_us=+1.00/+0.00/-3.00" in line
        assert "'expired': 184" in line
    files[0][0].unlink()
    review.main(work)
    assert "natural_LI_device_payload=UNKNOWN natural_tail_device_payload=MATCH" in capsys.readouterr().out


def test_modified_summary_refused(completed):
    work, files = completed
    files[7][1].write_bytes(files[7][1].read_bytes()+b"\n")
    with pytest.raises(ValueError, match="Different summary"):
        review.main(work)
