# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from serial_bandwidth_archive import serial_cell


def test_10442f1_archive_counts_and_stage_rates(tmp_path):
    for name, value in (("physical_npu", "3"), ("host", "b24"), ("native", "rev")):
        (tmp_path / f"{name}.txt").write_text(value)
    ident = dict(group=7, batch=32, physical_npu=3, host="b24", native="rev",
                 sequence_sha256="a"*64, token_bytes=656, protocol="ten_independent_states_one_graph_one_event_v1")
    for n in (1, 2):
        folder = tmp_path / f"g7/bs32/block{n}/serial"
        folder.mkdir(parents=True)
        (folder / "placement_verified").touch()
        row = dict(identity=ident, correctness="PASS", arm="serial", get_workers=2, checked_queries=1280,
                   checked_rows=320, full_KV_Index_checked_calls=10, calls=10, graph_event_us=4000,
                   mean_us=dict(graph=400, fetch=20*n, lidu_prepare=10, tail=20*n+10),
                   samples=[dict(fetch=20*n, lidu_prepare=10, tail=20*n+10)]*10, traffic=[dict(fetch=100)]*10)
        (folder / "packed_result.json").write_text(json.dumps(row))
    result = serial_cell(tmp_path, 7, 32)
    assert result["calls"] == 20 and result["tokens"] == 100
    assert result["fetch_rate"] == pytest.approx(65.6/30)
    assert result["tail_rate"] == pytest.approx(65.6/40)
    row["identity"]["sequence_sha256"] = "b"*64
    (folder / "packed_result.json").write_text(json.dumps(row))
    with pytest.raises(ValueError, match="identity"):
        serial_cell(tmp_path, 7, 32)
