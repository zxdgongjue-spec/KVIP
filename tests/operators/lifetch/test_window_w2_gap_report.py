# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import window_w2_gap_report as reader


def test_partial_reversed_block_and_accounting(tmp_path, capsys):
    root = tmp_path / "large-q4-window-w2-natural-B16-NPU0-abc-boot"
    root.mkdir()
    for key, value in dict(site="B16", physical_npu="0", native="abc", boot_id="boot").items():
        (root / (key + ".txt")).write_text(value)
    proto = dict(official_graph_submissions=1, device_event_pairs=1, calls_per_graph=10,
                 independent_states=10, profiled_official_submission=True, separate_profiler_submissions=0)
    for arm, n, event_edges in (("off", 1, 30), ("w2", 1, 3), ("w2", 2, 6), ("off", 2, 1)):
        folder = root / arm / f"g2/bs32/block{n}/fused"
        folder.mkdir(parents=True)
        row = dict(identity=dict(group=2, batch=32, physical_npu=0, native="abc"), measurement_block=n,
                   natural_phase_arm=arm, correctness="PASS", calls=10, graph_protocol=proto,
                   samples=[dict(LI=100, tail=10, inter_kernel_gap=2)]*10,
                   mean_us=dict(graph=115+event_edges, LI=100, tail=10, inter_kernel_gap=2,
                                between_calls=3, event_edges=event_edges), graph_event_us=10*(115+event_edges))
        (folder / "packed_result.json").write_text(json.dumps(row))
        if (arm, n) != ("off", 2):
            (folder / "placement_verified").touch()
    reader.report(root)
    first = capsys.readouterr().out
    assert "COMPLETED_ARMS=3/20" in first and "both_blocks" not in first
    assert "block=1 off_minus_w2 +27.00/+0.00/+0.00/+0.00/+0.00/+27.00" in first
    (folder / "placement_verified").touch()
    reader.report(root)
    assert "both_blocks off_minus_w2 +11.00/+0.00/+0.00/+0.00/+0.00/+11.00" in capsys.readouterr().out
    row["mean_us"]["between_calls"] += 1
    (folder / "packed_result.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="accounting"):
        reader.report(root)
