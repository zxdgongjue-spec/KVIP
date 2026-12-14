# SPDX-License-Identifier: Apache-2.0
"""Regression checks for separate CCU post-processing controls and profile captures."""
import json

import pytest

from b16_ccu_probe import PIPELINE_ORDERS, Probe, check_post_headers, post_partitions
from b16_official import AIV, cases, plan, read_transport
from b16_pipeline import render_html, stages
from b16_stage_diagnostics import striped_worker_reads
from test_b16_official import log_for
from test_b16_pipeline_trace import profile


def test_full_matrix_balances_arm_order_and_excludes_legacy():
    order = [line.split() for line in plan(True).splitlines()]
    assert [row[0] for row in order] == list(cases())
    for first in range(0, 9, 3):
        for col in (1, 2, 3):
            assert {row[col] for row in order[first:first+3]} == {AIV, *PIPELINE_ORDERS}


@pytest.mark.parametrize("batch", (16, 24, 32))
@pytest.mark.parametrize("key,order", PIPELINE_ORDERS.items())
def test_official_headers_and_two_separate_captures(tmp_path, key, order, batch):
    p = Probe(key).enable_fast_suite()
    assert p.fetch_aiv_count == 0 and p.post_prefetch and p.stripe_block == order
    counts = [133] * batch
    expected = post_partitions(counts, 448)["rows" if order == 0x731 else "aligned"]
    assert expected[0] == (532 if order == 0x731 else 448)
    assert sum(expected) == sum(counts)
    headers = []
    for reads in expected:
        loads = striped_worker_reads(reads, 7)
        headers.append(dict(sequence=20, reads=reads, active_workers=sum(n > 0 for n in loads),
                            stripe_block=order, worker_reads=loads))
    check_post_headers(headers, None, counts, p.post_aligned, 7, p.stripe_block)
    headers[0]["reads"] += 1
    with pytest.raises(ValueError):
        check_post_headers(headers, None, counts, p.post_aligned, 7, p.stripe_block)
    path = tmp_path / "ccu.log"
    first = log_for(batch)
    path.write_text(first + first.replace("profile=0", "profile=1"))
    evidence = read_transport(path, key, batch, 1, True)
    assert evidence["graph"]["chain_captures"] == 2 and evidence["graph"]["resolver_blocks"] == 0
    path.write_text(first)
    with pytest.raises(ValueError):
        read_transport(path, key, batch, 1, True)


def test_profile_uses_only_nonempty_header_and_does_not_add_overlapping_stages(tmp_path):
    key = next(k for k, v in PIPELINE_ORDERS.items() if v == 0x371)
    record = dict(evidence=dict(counts=[56]*8, post_headers=[dict(reads=0), dict(reads=448)]),
                  diagnostic_samples=[profile(True, t) for t in (20, 12, 30)])
    for sample in record["diagnostic_samples"]:
        sample["device_events"] = [
            dict(row=r, q=q, start_tick=0, end_tick=width, stage=name)
            for name, width in (("plan_install", 300), ("topk", 50), ("lidu", 60), ("post_descriptor", 220))
            for r in range(8) for q in range(4)]
    result = stages("example", key, record)
    assert result["first_nonempty_header_ticks"] == 1850
    assert result["last_group_carry_in"] == 224 and result["empty_groups"] == 1
    assert result["first_half_desc_q50_ticks"] == 220 and result["plan_install_q50_ticks"] == 300
    path = tmp_path / "report.html"
    render_html(path, [], "test", {"example": {key: record}})
    data = json.loads(path.read_text().split("const data=", 1)[1].split(";\n", 1)[0])
    assert data["profiles"]["example"][key]["number"] == 1
    record["diagnostic_samples"][2]["get_nodes"][0]["reads"] = 1
    with pytest.raises(ValueError):
        stages("example", key, record)
