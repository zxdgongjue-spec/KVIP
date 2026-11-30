# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import window_w2_natural_report as report
from test_b20_q4_matrix_report import meta, packed, write


def make_pair(tmp_path, groups=(7,)):
    area = tmp_path / "peer-baseline"
    area.mkdir()
    out = meta(area / "run", "new", card=0)
    (out / "site.txt").write_text("B20")
    reference = report.portable_summary(out, report.REFERENCE_FILE)
    for arm in report.ARMS:
        target = meta(out / arm, "new", card=0)
        for group in groups:
            for n in report.BLOCKS:
                path = packed(target, group, 32, n, "fused", 200 if arm == "off" else 180 + 25*(n-1),
                              candidate=True, sha=reference[group, 32]["sequence_sha256"])
                data = json.loads(path.read_bytes())
                data.update(natural_phase_arm=arm, natural_phase_step_ticks=0 if arm == "off" else 1999,
                            natural_phase_counter_mhz=999.6, li_binary_sha256=("a" if arm == "off" else "c")*64,
                            committed_work=[dict(windows="a"*64, tail="b"*64, tail_by_q="c"*64,
                                                 ambiguous_rows=[]) for _ in range(10)],
                            traffic=[dict(prefetch=32, final=0, row_window_prefetch=[[1,0,0,0]]*32,
                                          row_query_final=[[0,0,0,0]]*32) for _ in range(10)])
                write(path, data)
    return out


def test_natural_aba_preserves_signed_savings_and_flags_order_dependence(tmp_path, capsys):
    out = make_pair(tmp_path)
    reference = report.portable_summary(out, report.REFERENCE_FILE)[7,32]
    path = out / "w2/g7/bs32/block1/fused/packed_result.json"
    data = json.loads(path.read_bytes())
    data["committed_work"][5].update(windows="e"*64, tail_by_q=None, ambiguous_rows=[1])
    write(path, data)
    row = report.paired_cell(out, 7, reference, [])
    assert row["w2_vs_off"]["saved_us"]["graph"] == 7.5
    assert row["direction"] == "ORDER_DEPENDENT_OR_TIED"
    assert row["same_card_serial"] is None
    assert [b["matched_calls"]["windows"] for b in row["blocks"]] == [9,10]
    report.print_cell(row)
    assert "graph_saved_by_block_us=+20.00/-5.00" in capsys.readouterr().out


@pytest.mark.parametrize("arm,key,value", [
    ("w2","natural_phase_step_ticks",7), ("off","natural_phase_arm","w2"),
    ("w2","tail_binary_sha256","f"*64), ("w2","li_binary_sha256","a"*64),
])
def test_rejects_wrong_phase_and_binaries(tmp_path, arm, key, value):
    out = make_pair(tmp_path)
    path = out / arm / "g7/bs32/block1/fused/packed_result.json"
    data = json.loads(path.read_bytes())
    data[key] = value
    write(path, data)
    with pytest.raises(ValueError):
        report.report(out, 7)


@pytest.mark.parametrize("site", ("B16", "B20"))
def test_all_requires_uniform_w2_and_exports_with_original_card(tmp_path, site):
    out = make_pair(tmp_path, report.GROUPS)
    (out / "site.txt").write_text(site)
    report.report(out)
    data = json.loads((tmp_path / f"{site}-NPU0-BS32-W2-natural.json").read_bytes())
    assert data["site"] == site and data["physical_npu"] == 0 and len(data["cells"]) == 5
    for n in report.BLOCKS:
        path = out / f"w2/g10/bs32/block{n}/fused/packed_result.json"
        data = json.loads(path.read_bytes())
        data["li_binary_sha256"] = "f"*64
        write(path, data)
    with pytest.raises(ValueError, match="across traces"):
        report.report(out)
