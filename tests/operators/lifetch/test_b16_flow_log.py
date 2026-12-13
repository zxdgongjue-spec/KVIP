# SPDX-License-Identifier: Apache-2.0
"""Verify observed SDK program settings and capture evidence for the gated controls."""
import pytest

from b16_ccu_probe import Probe, read_ccu_ready, read_graph_order


PIVOT_INSTRUCTIONS = 1030
STREAM_INSTRUCTIONS = 966
STREAM_GRID = {f"ccu-post7-c{c}-a{a}": (c, a)
               for c in (8, 16, 32) for a in (0, 4, 8, 15) if a <= c and (c, a) != (16, 0)}


def _suite_probe(suite, key):
    probe = Probe(key)
    if suite == "stream":
        return probe.enable_stream_suite()
    return probe.enable_scale_suite() if suite == "scale" else probe.enable_flow_suite()


@pytest.mark.parametrize("suite,key,workers,rotate,overlap,gsa8,rolling,count", [
    ("flow", "ccu-post6-fastchain", 6, 0, 0, 0, 0, 970),
    ("flow", "ccu-post6-overlap", 6, 0, 1, 0, 0, 1005),
    ("flow", "ccu-post6-gsa8", 6, 0, 0, 1, 0, 970),
    ("flow", "ccu-post6-flow", 6, 0, 1, 1, 0, 1005),
    ("flow", "ccu-post6-credit16", 6, 0, 1, 1, 1, 1017),
    ("scale", "ccu-post6-overlap", 6, 0, 1, 0, 0, 1005),
    ("scale", "ccu-post6-balance", 6, 1, 1, 0, 0, 1015),
    ("scale", "ccu-post7-overlap", 7, 0, 1, 0, 0, 1005),
    ("scale", "ccu-post7-balance", 7, 1, 1, 0, 0, 1015),
    ("scale", "ccu-post7-pivot", 7, 1, 1, 0, 0, PIVOT_INSTRUCTIONS),
    ("stream", "ccu-post7-balance", 7, 1, 1, 0, 0, 1015),
    ("stream", "ccu-post7-stripe1", 7, 1, 1, 0, 0, 1015),
    ("stream", "ccu-post7-stripe8", 7, 1, 1, 0, 0, 1015),
    ("stream", "ccu-post7-rolling", 7, 1, 1, 0, 1, 1027),
    ("stream", "ccu-post7-stream", 7, 1, 1, 0, 1, STREAM_INSTRUCTIONS),
    ("stream", "ccu-post7-stream1", 7, 1, 1, 0, 1, STREAM_INSTRUCTIONS),
    ("stream", "ccu-post7-stream8", 7, 1, 1, 0, 1, STREAM_INSTRUCTIONS),
    *(("stream", key, 7, 1, 1, 0, 1, 974 if c == 8 else STREAM_INSTRUCTIONS) for key, (c, _) in STREAM_GRID.items()),
])
def test_flow_ready_requires_all_flags_and_correct_entry(tmp_path, suite, key, workers, rotate, overlap, gsa8,
                                                        rolling, count):
    probe = _suite_probe(suite, key)
    assert probe.ccu_workers == workers
    flags = probe.microcode_flags(False, True)
    scale = {}
    if suite in ("scale", "stream"):
        scale.update(post_step=rotate * (3 if workers == 7 else 1), post_pivot=key == "ccu-post7-pivot")
    if suite == "stream":
        credit, ahead = STREAM_GRID.get(key, (16, 0))
        scale.update(post_stream=key.startswith("ccu-post7-stream") or key in STREAM_GRID,
                     post_credit=credit, post_ahead=ahead)
    assert flags == dict(rolling_cke=bool(rolling), mix_gate=True, fused_tail=True, post_chain=True,
                         post_rotate=bool(rotate), post_overlap=bool(overlap), post_gsa8=bool(gsa8), **scale)
    log = tmp_path / "flow.log"
    ready = (f"[KVAF_CCU] READY mode=loop resolver=aiv workers={workers} device=0 physical=1 aiv_cores=2 "
             "wave_reads=64 prime_waves=8 pipeline=1 sq_wqe_blocks=512 sq_depth=128 cq_depth=256 "
             f"mix_gate=1 fused_tail=1 rolling_cke={rolling} ordinary_count=600 mix_start={600 * workers} "
             f"mix_count={count} post_chain=1 post_rotate={rotate} post_overlap={overlap} post_gsa8={gsa8}"
             + "".join(f" {name}={int(value)}" for name, value in scale.items()) + "\n")

    def parse(text):
        log.write_text(text)
        return read_ccu_ready(log, key, uses_ccu=True, physical_device=1, **flags)

    observed = parse(ready)
    for field, value in (("post_overlap", overlap), ("post_gsa8", gsa8), ("rolling_cke", rolling),
                         ("post_rotate", rotate), ("mix_start", 600 * workers), ("mix_count", count), *scale.items()):
        assert observed[field] == value
        original = f"{field}={int(value)}"
        for new in ("", f"{field}={1 if value != 1 else 0}"):
            with pytest.raises(ValueError, match=f"READY.{field}"):
                parse(ready + ready.replace(original, new))


@pytest.mark.parametrize("suite,key,workers,captures", [
    ("flow", "ccu-post6-fastchain", 6, 3), ("flow", "ccu-post6-flow", 6, 3), ("flow", "ccu-post6-credit16", 6, 3),
    ("flow", "ccu-post6-overlap", 6, 2), ("flow", "ccu-post6-gsa8", 6, 2),
    ("scale", "ccu-post6-overlap", 6, 3), ("scale", "ccu-post6-balance", 6, 3),
    ("scale", "ccu-post7-overlap", 7, 3), ("scale", "ccu-post7-balance", 7, 3), ("scale", "ccu-post7-pivot", 7, 3),
    ("stream", "ccu-post7-balance", 7, 3), ("stream", "ccu-post7-stripe1", 7, 3), ("stream", "ccu-post7-stripe8", 7, 3),
    ("stream", "ccu-post7-rolling", 7, 3), ("stream", "ccu-post7-stream", 7, 3),
    ("stream", "ccu-post7-stream1", 7, 3), ("stream", "ccu-post7-stream8", 7, 3),
    *(("stream", key, 7, 3) for key in STREAM_GRID),
])
def test_flow_clean_prefill_profile_capture_sequence(tmp_path, suite, key, workers, captures):
    probe = _suite_probe(suite, key)
    assert probe.scale_suite == (suite in ("scale", "stream")) and probe.flow_suite == (suite == "flow")
    assert probe.stream_suite == (suite == "stream")
    log = tmp_path / "flow.log"
    order = f"[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers={workers}\n"
    lease = f"[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers={workers} wave_reads=64 stripe=1\n"
    chain = f"[KVAF_CCU] GRAPH_CHAIN leases=5 missions={workers} joins=1 profile=0\n"
    clean = (order + lease) * 5 + chain
    profile = clean.replace("profile=0", "profile=1")
    expected = clean * (captures - 1) + profile
    log.write_text(expected)
    assert read_graph_order(log, key, probe) == dict(
        disjoint_worker_lookahead=1, workers=workers, ready_wait=False, mix_leases=5 * captures,
        resolver_blocks=0, post_stripe=1, missions_per_graph=workers, joins_per_graph=1, chain_captures=captures)
    for broken in (expected.replace(lease, "", 1), clean + expected, expected[len(clean):],
                   expected.replace(chain, "", 1), profile + clean * (captures - 1),
                   expected.replace("joins=1", "joins=5", 1),
                   expected.replace(f"missions={workers}", "missions=30", 1),
                   expected.replace(f"missions={workers}", f"missions={13 - workers}", 1)):
        log.write_text(broken)
        with pytest.raises(ValueError, match="GRAPH_MIX|GRAPH_CHAIN"):
            read_graph_order(log, key, probe)
