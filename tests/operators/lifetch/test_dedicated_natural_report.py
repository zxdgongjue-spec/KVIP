# SPDX-License-Identifier: Apache-2.0
import pytest

import dedicated_natural_report as natural
import dedicated_post_report as study
from test_b20_q4_matrix_report import write
from test_dedicated_post_report import setup


def natural_fixture(tmp_path):
    out = setup(tmp_path)
    for p in study.CORES:
        for g in study.GROUPS:
            for b in study.BLOCKS:
                path = out / f"p{p}/g{g}/bs32/block{b}/fused/packed_result.json"
                rec = study.load(path)
                rec.update(guarded_li=False, li_hot_binary_sha256="a"*64, measured_scorer="current",
                           natural_phase_arm="off", natural_phase_step_ticks=0, prefetch_pool_tokens=0,
                           terminal_long_row_batches=4, terminal_final_shape="original",
                           fixed_get_checked_calls=10, dedicated_clock_match_calls=10,
                           dedicated_clock_work_matches=0,
                           fixed_work=[row.copy() for row in rec["committed_work"]])
                rec["committed_work"][0]["windows"] = str(p//4)*64
                if g == 7:
                    rec["dedicated_first_last"] = [dict.fromkeys(study.CLOCKS, 15 if b == 1 else 125)]*10
                write(path,rec)
    original = study.original(out,7,1) / "packed_result.json"
    rec = study.load(original)
    rec["flow_bandwidth_diagnostic"] = dict(same_timed_row_counts_of_10=10, final=dict(
        total_tokens=81920, covered_tokens=81920, first_post_to_first_seen_mean_us=39,
        post_to_cq_mean_us=58))
    write(original, rec)
    (out / "dedicated-originals.json").unlink()
    study.select(out)
    return out


def test_natural_report_keeps_diagnostics_and_common_blocks_separate(tmp_path):
    out = natural_fixture(tmp_path)
    for group in study.GROUPS:
        natural.report(out, group)
        row = study.load(out/f"g{group}-bs32-dedicated-post-natural.json")["candidates"]["8"]
        assert row["matched_vs_archive"]["1"]["all_fields"] == 9
        assert row["matched_vs_archive"]["1"]["row_counts"] == 10
        assert row["li_proof"]["2"]["LI23"] == "RECORDED_ELF_MATCH"
        assert row["li_proof"]["2"]["LI1"] == "UNVERIFIED"
        assert row["profiled_serial_gain_pct"] is None
        assert row["paired"]["graph"]["saved_us"] == pytest.approx(8.)
        cq = row["paired"][study.CLOCKS[0]]
        if group == 7:
            assert cq == dict(blocks=[1], original_us=39, candidate_us=15, saved_us=24, by_block_us=[24])
        else:
            assert cq["blocks"] == [] and cq["saved_us"] is None


@pytest.mark.parametrize("change", ("guarded", "clock_mismatch", "changed_fixed_work", "cold_image"))
def test_natural_checks_and_unverified_evidence(tmp_path, change):
    out = natural_fixture(tmp_path)
    cell = out / "p4/g7/bs32/block2/fused/packed_result.json"
    rec = study.load(cell)
    if change == "guarded":
        rec["guarded_li"] = True
    elif change == "clock_mismatch":
        rec["dedicated_clock_match_calls"] = 9
    elif change == "changed_fixed_work":
        rec["fixed_work"][0]["tail_by_q"] = "f"*64
    else:
        rec["li_binary_sha256"] = "e"*64
    write(cell, rec)
    if change == "clock_mismatch":
        result = natural.candidate(out, 7, 2, 4)
        assert all(v is None for v in result["cq"].values())
    else:
        with pytest.raises(ValueError):
            natural.report(out, 7)


def test_legacy_hot_image_requires_authenticated_neighboring_cold_library(tmp_path):
    out = setup(tmp_path)
    cell = study.original(out, 7, 1)
    root = cell.parents[4]
    fp = "a"*20 + "/" + "b"*64
    cache = root / "sdk-npu7/build-npu/lifetch" / ("a"*20)
    cold = cache / ("four-ranks-" + "b"*16) / "libtwo_cold_bridge.so"
    cold.parent.mkdir(parents=True)
    cold.write_bytes(b"ELF recorded in the packed archive")
    hot = cache / "libv9_bridge.so"
    hot.write_bytes(b"LI1 retained under the build id")
    path = cell / "packed_result.json"
    rec = study.load(path)
    rec.update(li_build_fingerprint=fp, li_binary_sha256=study.sha(cold))
    write(path, rec)
    row = dict(version=dict(li_build_fingerprint=fp, li_binary_sha256=study.sha(cold),
                            li_hot_binary_sha256=study.sha(hot)))
    assert natural.li_proof(out,row,cell)["LI1"] == "CACHED_ELF_MATCH"
    # A new process looking at a replaced cache cannot use it as historical evidence.
    natural.cached_images.cache_clear()
    cold.write_bytes(b"other build")
    assert natural.li_proof(out,row,cell)["LI1"] == "UNVERIFIED"
