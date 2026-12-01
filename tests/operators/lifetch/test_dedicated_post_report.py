# SPDX-License-Identifier: Apache-2.0
import json

import pytest

import dedicated_post_report as study
from test_b20_q4_matrix_report import meta, packed, write


def setup(tmp_path, *, foreign=False, with_control=True):
    out = meta(tmp_path / "candidate", "candidate")
    (out/"site.txt").write_text("B20")
    old = meta(tmp_path/"large-q4-cq-credit-flow-search-B20", "original",
               machine="other" if foreign else "B20")
    (old/"site.txt").write_text("B20")
    pub = study.portable_summary(out, study.REFERENCE_FILE)
    base = meta(old/"off", "original")
    for group in (7, 2):
        plan = out/f"g{group}/frozen-plan.npz"
        plan.parent.mkdir()
        plan.write_bytes(b"sample plan")
        rows = [[256,0,0,0]]*32 if group == 7 else [[0,0,0,0]]*32
        cq = [[4,0,0,0]]*32 if group == 7 else [[0,0,0,0]]*32
        seq = pub[group,32]["sequence_sha256"]
        for post in (0,16,8,4):
            if not post and not with_control:
                continue
            folder = base if not post else out/f"p{post}"
            if not folder.exists():
                meta(folder, "candidate")
            for block in (1,2):
                cost = 200 + block - post
                path = packed(folder, group,32,block,"fused",cost,candidate=True,sha=seq)
                data = json.loads(path.read_bytes())
                data["committed_work"] = [dict(windows="a"*64, tail="b"*64,tail_by_q="c"*64,
                                               ambiguous_rows=[]) for _ in range(10)]
                data["traffic"] = [dict(prefetch=0,final=sum(map(sum,rows)),final_cqes=sum(map(sum,cq)),
                                        row_query_final_cqes=cq,row_query_final=rows,
                                        row_window_prefetch=[[0]*4]*32) for _ in range(10)]
                data["unprofiled_graph_us"] = [cost*10-100,cost*10-99,cost*10-101]
                if post:
                    data.update(fixed_plan_sha256=study.sha(plan), dedicated_post_cores=post,
                                four_batch_boundaries_checked_calls=10, guarded_li=True,
                                dedicated_first_last=[dict.fromkeys(study.CLOCKS, 20 if group==7 else None)]*10)
                write(path,data)
    study.select(out)
    return out


@pytest.mark.parametrize("group", [2,7])
def test_all_post_counts_use_one_plan_and_archived_event_protocol(tmp_path, group):
    out = setup(tmp_path)
    study.report(out, group)
    result = study.load(out/f"g{group}-bs32-dedicated-post.json")
    assert result["graph_method"] == "event_only"
    sample = result["candidates"]["16"]
    assert sample["archive_minus_candidate_observed_us"]["graph"] == pytest.approx(16)
    assert sample["archived_work_eq_calls"]["1"]["all_fields"] == 10
    assert sample["verified_tail_only_gain"] is None
    assert sample["archive_minus_candidate_observed_us"][study.CLOCKS[0]] is None
    assert (sample["means_us"][study.CLOCKS[0]] is None) == (group == 2)


def test_reject_cross_card_control_and_mismatched_order(tmp_path):
    out = setup(tmp_path, foreign=True)
    assert study.original(out,7,1) is None
    file = out/"p8/g7/bs32/block2/fused/packed_result.json"
    rec = study.load(file)
    rec["committed_work"][4]["windows"] = "d"*64
    write(file, rec)
    with pytest.raises(ValueError, match="frozen work"):
        study.report(out,7)


def test_private_cq_count_cannot_move_between_qs(tmp_path):
    out = setup(tmp_path)
    file = out/"p8/g7/bs32/block2/fused/packed_result.json"
    rec = study.load(file)
    rec["traffic"][0]["row_query_final_cqes"][0] = [2,2,0,0]
    write(file, rec)
    with pytest.raises(ValueError, match="particular row"):
        study.candidate(out, 7, 2, 8)


@pytest.mark.parametrize("change", ["none", "other_boot", "other_machine", "other_card", "other_sdk",
                                     "wrong_input", "wrong_donors", "unfinished", "truncated", "missing_call"])
def test_resume_interrupted_seed_requires_hardware_input_and_all_ten_calls(tmp_path, change, capsys):
    import numpy as np

    rev = study.INITIAL_SEED_REVISION
    old = meta(tmp_path / f"large-q4-dedicated-post-B20-NPU7-{rev}-sameboot", rev)
    out = meta(tmp_path / "candidate", "new")
    for root, site in ((old, "B20"), (out, "B16")):
        (root / "site.txt").write_text(site)
        (root / "boot_id.txt").write_text("sameboot")
    if change in ("other_boot", "other_machine", "other_card", "other_sdk"):
        key = {"other_boot":"boot_id", "other_machine":"machine_id", "other_card":"physical_npu",
               "other_sdk":"kvaf_tree"}[change]
        (old / f"{key}.txt").write_text("different")

    plan = old / "g7/frozen-plan.npz"
    plan.parent.mkdir()
    calls = 9 if change == "missing_call" else 10
    sizes = np.zeros((calls, 256), dtype="<i4")
    sizes[:, 0] = 1
    np.savez_compressed(plan, sizes=sizes, rows=np.zeros((calls, 5), dtype="<i4"),
                        offsets=np.zeros((calls, 32, 4), dtype="<i4"))
    if change == "truncated":
        plan.write_bytes(plan.read_bytes()[:-25])
    pub = study.portable_summary(out, study.REFERENCE_FILE)[7, 32]
    fingerprint = "0"*64 if change == "wrong_input" else pub["sequence_sha256"]
    donors = [] if change == "wrong_donors" else pub["donor_rows"]
    log = old / "p16/g7/bs32/block1/fused/worker.log"
    log.parent.mkdir(parents=True)
    receipt = f"FROZEN_PLAN_SOURCE=untimed_candidate calls=10 file={plan}\n" if change != "unfinished" else ""
    log.write_text(f"INPUT G7 BS32 sha256={fingerprint} donor_rows={donors} pages=32\n" + receipt)
    study.reuse_plan(out, 7)
    dest = out / "g7/frozen-plan.npz"
    if change == "none":
        assert dest.read_bytes() == plan.read_bytes()
        assert "source=archived_untimed_candidate calls=10" in capsys.readouterr().out
    else:
        assert not dest.exists()
        assert "source=prepare_once_on_candidate" in capsys.readouterr().out


@pytest.mark.parametrize("mode,suffix", [("dedicated-post",""), ("dedicated-post-natural","-natural"),
                                          ("dedicated-post-row-cq","-row-cq"),
                                          ("dedicated-post-progress","-progress"), ("dedicated-post-credit","-credit"), ("dedicated-post-pipeline","-pipeline")])
def test_runner_only_executes_candidates_and_resumes(tmp_path, mode, suffix):
    import subprocess
    from pathlib import Path

    support = Path(study.__file__).parent
    shell = r'''
set -euo pipefail
out=$1 workers=$2 PEER_MATRIX_STUDY=$3 peer_physical_npu=6 PYTHON=mock
exec 3>/dev/null
source "$workers/dedicated_post_loop.sh"
matrix_prepare_group() { trace=trace; prepared_bank=bank; }
matrix_local_placement() { :; }
mock() {
    if [[ $2 == "$workers/dedicated_post_previous.py" ]]; then
        [[ $PEER_MATRIX_STUDY != dedicated-post && $3 == "$out" && $# == 7 ]]
        echo "$4 $6" >>"$out/previous_checks"
        if [[ $4 == 7 ]]; then echo "$out/previous/g$4/block$5/p$6"; fi
        return
    fi
    case $3 in
        select|reuse-plan|reuse-row-plan|reuse-progress-plan|reuse-credit-plan|reuse-pipeline-plan) : ;;
        check|report|check-natural|report-natural|check-row-cq|report-row-cq|check-progress|report-progress|check-credit|report-credit|check-pipeline|report-pipeline) echo "$3" >>"$out/actions" ;;
        original) if [[ $5 == 7 ]]; then echo "$out/original"; fi ;;
        get) echo '3 test' ;;
        compare) [[ $4 == "$out/original/thp.json" || -f $4 ]] ;;
        *) return 2 ;;
    esac
}
set_cpu_placement() { :; }
run_arm() {
    [[ $1 == 7 || $1 == 2 ]]
    [[ $2 == 32 && $3 == trace && $4 == fused && $prepared_bank == bank ]]
    [[ $PEER_MATRIX_TAIL == fine_order && $KVIP_LARGE_MATRIX_FINAL_BATCHES == 4 ]]
    [[ $PEER_DEDICATED_JOURNAL == "$out/g$1/frozen-plan.npz" ]]
    if [[ $PEER_MATRIX_STUDY != dedicated-post && $1 == 7 ]]; then
        [[ $PEER_DEDICATED_PREVIOUS_CELL == "$out/previous/g7/"*"/p$PEER_DEDICATED_POST" ]]
    else
        [[ -z ${PEER_DEDICATED_PREVIOUS_CELL:-} ]]
    fi
    echo "$1 $PEER_DEDICATED_POST" >>"$out/seen"
    mkdir -p "$5/fused"
    echo '{}' >"$5/fused/packed_result.json"
    echo '{}' >"$5/fused/thp.json"
}
run_dedicated_post
run_dedicated_post
'''
    subprocess.run(["bash","-c",shell,"dedicated",str(tmp_path),str(support),mode],check=True)
    order = (8,8) if suffix in ("-row-cq", "-progress", "-credit", "-pipeline") else (16,8,4,4,8,16)
    assert (tmp_path/"seen").read_text().splitlines() == [
        f"{g} {p}" for g in (7,2) for p in order]
    assert (tmp_path/"actions").read_text().splitlines() == (
        [f"check{suffix}"]*len(order) + [f"report{suffix}"]
    ) * 4
    found = tmp_path/"previous_checks"
    if suffix:
        assert found.read_text() == (tmp_path/"seen").read_text()
    else:
        assert not found.exists()
