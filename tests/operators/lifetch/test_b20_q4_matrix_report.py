# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import large_q4_combined_report as report
from large_batch_input import donor_rows
from test_large_q4_combined_report import result


def write(file, record):
    file.write_text(json.dumps(record))


def meta(root, native, card=7, machine="B20"):
    root.mkdir()
    for k, v in dict(native=native, physical_npu=str(card), host="localhost", machine_id=machine,
                     kvaf="sdk", kvaf_tree="tree").items():
        (root / (k + ".txt")).write_text(v)
    return root


def packed(root, g, b, n, arm, cost, *, candidate=False, node="2", sha="a" * 64):
    file = result(root, g, b, n, arm, cost, candidate)
    record = json.loads(file.read_bytes())
    card = int((root / "physical_npu.txt").read_text())
    record["identity"].update(host="localhost", physical_npu=card, sequence_sha256=sha)
    write(file, record)
    thp = file.with_name("thp.json")
    geo = json.loads(thp.read_bytes())
    geo["numa_pages_overlapping_vmas"] = {node: 500}
    write(thp, geo)
    if candidate:
        file.with_name("hbm.txt").write_text(f"HBM_CHECK physical_NPU={card} test batch={b}")
    return file


@pytest.fixture(params=[("B20", 0), ("B20", 7), ("B24", 2)])
def matrix(tmp_path, request):
    site, card = request.param
    out = meta(tmp_path / "candidate", "new", card=card)
    (out / "site.txt").write_text(site)
    old = meta(tmp_path / "fixed-q4-packed.same", report.REFERENCE, card=card)
    portable = tmp_path / "b24_npu3_ten_call_reference.json"
    rows = []
    for g in report.GROUPS:
        for b in report.BATCHES:
            rows.append(dict(group=g, batch=b, sequence_sha256="a" * 64, donor_rows=donor_rows(b),
                             mean_us={arm: dict(graph=cost, LI=50., tail=40.)
                                      for arm, cost in (("serial", 110.), ("fused", 98.))}))
    write(portable, dict(site="B24", physical_npu=3, archive=report.ARCHIVE, native=report.REFERENCE,
                         blocks=2, calls_per_graph=10, protocol="ten_independent_calls_one_device_event", cells=rows))
    return out, old, portable


def command(monkeypatch, *args):
    monkeypatch.setattr("sys.argv", ["report", *map(str, args)])
    report.main()


def test_portable_matrix_keeps_same_card_targets_independent(matrix, monkeypatch, capsys):
    out, old, portable = matrix
    card = int((out / "physical_npu.txt").read_text())
    site = (out / "site.txt").read_text()
    other = meta(out.parent / "fixed-q4-packed.other-machine", report.REFERENCE, card=card, machine="elsewhere")
    other_card = meta(out.parent / "fixed-q4-packed.other-card", report.REFERENCE, card=7 - card)
    for n in report.BLOCKS:
        packed(other, 2, 28, n, "serial", 1000)
        packed(other_card, 7, 32, n, "serial", 1000)
        packed(old, 2, 28, n, "serial", 100)
        packed(old, 7, 32, n, "serial", 150, node="5")
        packed(old, 7, 32, n, "fused", 160, sha="e" * 64)
    packed(old, 2, 28, 1, "fused", 95)
    for g in report.GROUPS:
        for b in report.BATCHES:
            for n in report.BLOCKS:
                packed(out, g, b, n, "fused", 84, candidate=True)
    command(monkeypatch, "preflight", out, portable)
    command(monkeypatch, "placement", out, portable, 2, 28, 2)
    assert str(old / "g2/bs28/block2/serial/thp.json") in capsys.readouterr().out
    command(monkeypatch, "check-block", out, portable, 7, 32, 2)
    command(monkeypatch, "cell", out, portable, 7, 32)
    assert f"vs_{site}_NPU{card}_same_card_serial=UNAVAILABLE" in capsys.readouterr().out
    command(monkeypatch, "summary", out, portable)
    summary = json.loads((out / "large_q4_combined_summary.json").read_bytes())
    assert summary["physical_npu"] == card and summary["site"] == site
    assert summary["historical_counts"] == dict(historical_B24_NPU3_15pct=20, historical_B24_NPU3_20pct=20,
                                               historical_B24_NPU3_faster_than_old_fusion=20)
    counts = summary["counts"]
    assert counts["same_card_15pct"] == dict(passed=1, verified=1)
    assert counts["same_card_20pct"] == dict(passed=0, verified=1)
    assert counts["same_card_faster_than_old_fusion"] == dict(passed=0, verified=0)
    rows = {(r["group"], r["batch"]): r for r in summary["cells"]}
    row = rows[2, 28]
    assert row[f"same_card_{site}_NPU{card}"]["serial"]["root"] == str(old)
    assert row[f"same_card_{site}_NPU{card}"]["fused"]["blocks"].keys() == {"1"}
    assert rows[7, 32]["historical_B24_NPU3"]["serial"]["graph_gain_pct"] == pytest.approx(100*(1-84/110))
    assert rows[7, 32][f"same_card_{site}_NPU{card}"] == {"serial": None, "fused": None}


@pytest.mark.parametrize("change", ["donor", "sha", "hbm", "revision"])
def test_b20_rejects_wrong_input_card_and_reference(matrix, monkeypatch, change):
    out, _, portable = matrix
    file = packed(out, 2, 28, 1, "fused", 84, candidate=True)
    command(monkeypatch, "preflight", out, portable)
    if change == "revision":
        ref = json.loads(portable.read_bytes())
        ref["native"] = "other"
        write(portable, ref)
    elif change == "hbm":
        file.with_name("hbm.txt").write_text("HBM_CHECK physical_NPU=3 test batch=28")
    else:
        record = json.loads(file.read_bytes())
        if change == "donor":
            record["identity"]["donor_rows"][-1] += 1
        else:
            record["identity"]["sequence_sha256"] = "e" * 64
        write(file, record)
    with pytest.raises(ValueError):
        command(monkeypatch, "check-block", out, portable, 2, 28, 1)
