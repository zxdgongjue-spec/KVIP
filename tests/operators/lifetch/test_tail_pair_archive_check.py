# SPDX-License-Identifier: Apache-2.0
import gzip
import json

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
