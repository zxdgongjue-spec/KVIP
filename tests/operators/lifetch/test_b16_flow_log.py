# SPDX-License-Identifier: Apache-2.0
"""Verify observed SDK program settings and capture evidence for the Flow controls."""
import pytest

from b16_ccu_probe import Probe, read_ccu_ready, read_graph_order


@pytest.mark.parametrize("key,overlap,gsa8,rolling,count", [
    ("ccu-post6-fastchain", 0, 0, 0, 970),
    ("ccu-post6-overlap", 1, 0, 0, 1005),
    ("ccu-post6-gsa8", 0, 1, 0, 970),
    ("ccu-post6-flow", 1, 1, 0, 1005),
    ("ccu-post6-credit16", 1, 1, 1, 1017),
])
def test_flow_ready_requires_all_flags_and_correct_entry(tmp_path, key, overlap, gsa8, rolling, count):
    flags = Probe(key).enable_flow_suite().microcode_flags(False, True)
    assert flags == dict(rolling_cke=bool(rolling), mix_gate=True, fused_tail=True, post_chain=True,
                         post_rotate=False, post_overlap=bool(overlap), post_gsa8=bool(gsa8))
    log = tmp_path / "flow.log"
    ready = ("[KVAF_CCU] READY mode=loop resolver=aiv workers=6 device=0 physical=1 aiv_cores=2 "
             "wave_reads=64 prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 "
             f"mix_gate=1 fused_tail=1 rolling_cke={rolling} ordinary_count=600 mix_start=3600 "
             f"mix_count={count} post_chain=1 post_rotate=0 post_overlap={overlap} post_gsa8={gsa8}\n")

    def parse(text):
        log.write_text(text)
        return read_ccu_ready(log, key, uses_ccu=True, physical_device=1, **flags)

    observed = parse(ready)
    for field, value in (("post_overlap", overlap), ("post_gsa8", gsa8), ("rolling_cke", rolling), ("mix_count", count)):
        assert observed[field] == value
        original = f"{field}={value}"
        for new in ("", f"{field}={int(not value)}"):
            with pytest.raises(ValueError, match=f"READY.{field}"):
                parse(ready + ready.replace(original, new))


@pytest.mark.parametrize("key,captures", [
    ("ccu-post6-fastchain", 3), ("ccu-post6-flow", 3), ("ccu-post6-credit16", 3),
    ("ccu-post6-overlap", 2), ("ccu-post6-gsa8", 2),
])
def test_flow_clean_prefill_profile_capture_sequence(tmp_path, key, captures):
    probe = Probe(key).enable_flow_suite()
    log = tmp_path / "flow.log"
    order = "[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers=6\n"
    lease = "[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers=6 wave_reads=64 stripe=1\n"
    chain = "[KVAF_CCU] GRAPH_CHAIN leases=5 missions=6 joins=1 profile=0\n"
    clean = (order + lease) * 5 + chain
    profile = clean.replace("profile=0", "profile=1")
    expected = clean * (captures - 1) + profile
    log.write_text(expected)
    assert read_graph_order(log, key, probe) == dict(
        disjoint_worker_lookahead=1, workers=6, ready_wait=False, mix_leases=5 * captures,
        resolver_blocks=0, post_stripe=1, missions_per_graph=6, joins_per_graph=1, chain_captures=captures)
    for broken in (expected.replace(lease, "", 1), clean + expected, expected[len(clean):],
                   expected.replace(chain, "", 1), profile + clean * (captures - 1),
                   expected.replace("joins=1", "joins=5", 1), expected.replace("missions=6", "missions=30", 1)):
        log.write_text(broken)
        with pytest.raises(ValueError, match="GRAPH_MIX|GRAPH_CHAIN"):
            read_graph_order(log, key, probe)
