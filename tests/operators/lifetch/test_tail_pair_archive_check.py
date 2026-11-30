# SPDX-License-Identifier: Apache-2.0
import gzip
import json
from pathlib import Path

import pytest

import tail_pair_archive_check as check
from test_matrix_stage_evidence import write_block


def test_permuted_calls_and_dynamic_routes(tmp_path, capsys):
    native = check.MEASURED_REVISION
    root = tmp_path / "peer-baseline" / f"large-q4-tail-pair-B20-NPU0-{native}-old-boot"
    root.mkdir(parents=True)
    for key, value in dict(site="B20", physical_npu="0", native=native).items():
        (root / (key + ".txt")).write_text(value)
    for bs in (20, 32):
        summary = []
        for n in (1, 2):
            arms = {}
            for policy in check.ARMS:
                path = write_block(root / policy, bs, n)
                row = json.loads(path.read_bytes())
                row["identity"]["native"] = native
                row.update(tail_policy=policy, li_build_fingerprint="test", committed_work=[])
                for i, sched in enumerate(row["schedules"]):
                    if policy == "dynamic":
                        sched["team_rows"] = [[j] for j in range(15)] + [list(range(15, bs))]
                    digest = f"{(i + int(policy == 'dynamic')) % 10:064x}"
                    row["committed_work"].append(dict(windows=digest, tail=digest, tail_by_q=digest,
                                                      ambiguous_rows=[]))
                path.write_text(json.dumps(row))
                arms[policy] = dict(graph=67, LI=30, tail=30)
            summary.append(dict(arms=arms))
        (root / f"g7-bs{bs}-tail-pair.json").write_text(json.dumps(dict(
            site="B20", physical_npu=0, blocks=summary)))
    assert list(check.completed_archives(tmp_path, "B20", 0)) == [root]
    assert list(check.completed_archives(tmp_path, "B20", 7)) == []
    check.report(root, export=True)
    evidence = json.loads(gzip.decompress((root / "G7-tail-pair-evidence.json.gz").read_bytes()))
    assert len(evidence["cases"]["32"]["blocks"][1]["dynamic"]["committed_work"]) == 10
    output = capsys.readouterr().out
    assert output.count("joint=0/20") == 2
    assert "per_call_max_team_rows=17/17" in output
    assert check.matches([None, "a", "a", "b"], ["a", None, "b", "b"]) == (1, 2)



def test_read_reports_created_by_measured_writer(tmp_path):
    import large_matrix_tail_report as writer
    from test_b20_q4_matrix_report import meta, packed
    root = meta(tmp_path / "tail-pair", check.MEASURED_REVISION, card=0)
    (root / "site.txt").write_text("B20")
    published = writer.portable_summary(root, Path(writer.__file__).with_name("b24_npu3_ten_call_reference.json"))
    for arm in check.ARMS:
        base = meta(root / arm, check.MEASURED_REVISION, card=0)
        for bs in (20, 32):
            for n in (1, 2):
                cell = packed(base, 7, bs, n, "fused", 200, candidate=True,
                              sha=published[7,bs]["sequence_sha256"])
                d = json.loads(cell.read_bytes())
                teams = [[r] for r in range(32-bs)] + [[r, 16+i] for i,r in enumerate(range(32-bs,16))]
                schedule = (dict(team_rows=teams) if arm == "dynamic" else
                            dict(singles=[t[0] for t in teams if len(t)==1], pairs=[t for t in teams if len(t)==2]))
                if arm == "dynamic":
                    d["measured_tail_symbol"] = "v9_parallel_terminal_large"
                d.update(tail_policy=arm, schedules=[schedule]*10,
                         samples=[dict(LI1=21., LI23=42., tail=22.)]*10,
                         traffic=[dict(row_query_final=[[0]*4]*bs, row_window_prefetch=[[0]*4]*bs)]*10,
                         committed_work=[dict(windows="c"*64, tail="d"*64, tail_by_q="e"*64, ambiguous_rows=[])]*10)
                cell.write_text(json.dumps(d))
    for bs in (20, 32):
        writer.report(root, bs, 2)
        summary = json.loads((root / f"g7-bs{bs}-tail-pair.json").read_bytes())
        assert summary["physical_npu"] == "0"
    check.report(root, export=True)
    bundle = json.loads(gzip.decompress((root/"G7-tail-pair-evidence.json.gz").read_bytes()))
    assert bundle["physical_npu"] == 0 and set(bundle["cases"]) == {"20", "32"}
    path = root / "g7-bs20-tail-pair.json"
    data = json.loads(path.read_bytes())
    for card in ("7", 7, None, False, 0.0):
        data["physical_npu"] = card
        path.write_text(json.dumps(data))
        with pytest.raises(ValueError, match="expected B20 NPU 0"):
            check.report(root)
