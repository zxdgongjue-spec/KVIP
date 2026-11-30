# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path

import pytest

from cq_credit_arms import credit_arms, final_shape
from credit_grid_rank import GROUPS, rank_grid

REFERENCE = Path(__file__).with_name('support') / 'b24_npu3_ten_call_reference.json'


def fixture(root, values, scorer="current", missing=None, card=0, image="a", full=True):
    root.mkdir()
    (root/"physical_npu.txt").write_text(str(card))
    rules = credit_arms(full=True)
    if full:
        values = {arm: values.get(arm, (120,120)) for arm in rules}
    for g in GROUPS:
        ref = dict(root="archive", blocks={"1": {"graph": 100.}, "2": {"graph": 100.}}, mean_us={"graph": 100.})
        blocks = [dict(arms={}) for _ in range(2)]
        aggregate, versions = {}, {}
        for arm, counts in values.items():
            v = counts[g] if isinstance(counts, dict) else counts
            for i in range(2):
                blocks[i]["arms"][arm] = dict(profiled_graph=v[i], LI=40., tail=35., graph=9999,
                                               terminal_final_shape=final_shape(arm))
            aggregate[arm] = dict(profiled_graph=sum(v)/2, prefetch_pool_tokens=rules[arm][0],
                                  terminal_long_row_batches=rules[arm][1], terminal_final_shape=final_shape(arm))
            versions[arm] = dict(li_binary_sha256=image*64, tail_binary_sha256=arm.ljust(64, 'b'))
        row = dict(site="B20",card=card,group=g,batch=28,scorer=scorer,study="cq-credit-flow",mode="natural",
                   versions=versions, blocks=blocks,aggregate=aggregate,
                   same_card_archived_serial=None if g == missing else ref)
        (root / f"g{g}-bs28-cq-credit-flow.json").write_text(json.dumps(row))
    return root


def run(tmp, search, confirm=None):
    found = rank_grid(search, confirm or {}, REFERENCE, "b20", 0, (28,), tmp/"output")
    doc = json.loads((tmp/"output/credit-grid-rank.json").read_text())
    return found, doc["batches"][0]


def test_select_worst_block_and_trace_lock_then_confirm(tmp_path):
    # The very fast mean loses when one block of one trace goes over budget.
    fast = {g: (64,64) for g in GROUPS}
    fast[10] = (64,86)
    a = fixture(tmp_path/"a", {"off": fast, "final": (83,85)})
    roots = {"current": a}
    best, row = run(tmp_path, roots)
    assert best == [(28,"current","final")] and row["status"]=="AWAITING_CONFIRMATION"
    assert row["ranking"][0]["min_gain_pct"] == 15
    assert len(row["ranking"][0]["cells"]) == 5
    confirm = fixture(tmp_path/"confirm", {"final": (84,86)}, full=False)
    _, row = run(tmp_path, roots, {(28,"current"):confirm})
    assert row["status"] == "CONFIRMATION_BELOW_15"


def test_confirmation_success_and_no_search_reuse(tmp_path):
    search = fixture(tmp_path/"search", {"off": (80,78)})
    confirm = fixture(tmp_path/"confirm", {"off": (79,80)})
    _, row = run(tmp_path, {"current":search}, {"current":confirm})
    assert row["status"] == "CONFIRMED_20"
    with pytest.raises(ValueError, match="reused"):
        run(tmp_path, {"current":search}, {"current":search})


def test_historical_used_for_whole_batch_and_never_promoted(tmp_path):
    a = fixture(tmp_path/"a", {"off": (30,30)}, missing=17)
    picked, row = run(tmp_path, {"current":a})
    assert not picked and row["status"]=="HISTORICAL_SCREEN_ONLY"
    assert all(c["serial"]["root"] == str(REFERENCE) for c in row["ranking"][0]["cells"])


def test_foreign_device_or_changed_confirmation_code_rejected(tmp_path):
    a = fixture(tmp_path/"a", {"off": (80,80)})
    foreign = fixture(tmp_path/"f", {"off": (80,80)}, card=1)
    with pytest.raises(ValueError, match="Foreign"):
        run(tmp_path, {"current":a}, {"current":foreign})
    altered = fixture(tmp_path/"altered", {"off": (80,80)}, image="b")
    with pytest.raises(ValueError, match="changed"):
        run(tmp_path, {"current":a}, {"current":altered})


def test_incomplete_candidate_grid_cannot_be_ranked(tmp_path):
    search = fixture(tmp_path/"search", {"off": (75,75)}, full=False)
    with pytest.raises(ValueError, match="Incomplete five-trace arm matrix"):
        run(tmp_path, {"current": search})


def test_explicit_subset_can_resume_and_ignore_extra_arms(tmp_path):
    search = fixture(tmp_path/"s", {"off": (75,75), "final": (70,70)})
    extra = search / "g10-bs28-cq-credit-flow.json"
    data = json.loads(extra.read_bytes())
    del data["aggregate"]["final"]
    for block in data["blocks"]:
        del block["arms"]["final"]
    extra.write_text(json.dumps(data))
    args = ({"current": search}, {}, REFERENCE, "b20", 0, (28,), tmp_path/"out")
    assert rank_grid(*args, arms=("off",)) == [(28, "current", "off")]
    with pytest.raises(ValueError, match="Incomplete five-trace"):
        rank_grid(*args, arms=("off", "final"))


def test_reversed_confirmation_falls_back_until_one_rule_repeats(tmp_path):
    search = fixture(tmp_path/"s", {"off": (70,71), "final": (80,80)})
    failed = fixture(tmp_path/"c1", {"off": (71,88)}, full=False)
    passed = fixture(tmp_path/"c2", {"final": (80,80)}, full=False)
    roots = {}
    def rank():
        selected = rank_grid({"current": search}, roots, REFERENCE, "b20", 0, (28,),
                             tmp_path/"out", retry_failed=True, arms=tuple(credit_arms(full=True)))
        row = json.loads((tmp_path/"out/credit-grid-rank.json").read_text())["batches"][0]
        return selected, row
    selected, _ = rank()
    assert selected == [(28, "current", "off")]
    roots[28,"current","off"] = failed
    selected, row = rank()
    assert selected == [(28,"current","final")]
    assert row["search_winner"]["arm"]=="off" and row["confirmed_winner"] is None
    assert row["confirmation_attempts"][0]["status"]=="CONFIRMATION_BELOW_15"
    roots[28,"current","final"] = passed
    selected, row = rank()
    assert not selected and row["status"]=="CONFIRMED_20"
    assert row["search_winner"]["arm"]=="off" and row["confirmed_winner"]["arm"]=="final"
    assert [item["arm"] for item in row["confirmation_attempts"]] == ["off","final"]
    assert row["next_confirmation"] is None


def test_failed_confirmation_never_progresses_to_failing_search_rules(tmp_path):
    search = fixture(tmp_path/"s", {"off": (70,71), "final": (80,86)})
    failed = fixture(tmp_path/"c1", {"off": (71,88)}, full=False)
    selected = rank_grid({"current": search}, {(28,"current","off"): failed}, REFERENCE, "b20", 0,
                         (28,), tmp_path/"out", retry_failed=True)
    row = json.loads((tmp_path/"out/credit-grid-rank.json").read_text())["batches"][0]
    assert not selected and row["status"] == "CONFIRMATIONS_EXHAUSTED"
    assert row["next_confirmation"] is None and row["confirmed_winner"] is None


def test_quarter_schedule_uses_own_receipt_and_is_distinguished_in_report(tmp_path, monkeypatch):
    monkeypatch.setenv("PEER_EXPANDED_GRID", "1")
    source = fixture(tmp_path/"source", {"quarter14336": (76, 78), "both14336": (85, 86)})
    selected, best = run(tmp_path, {"current": source})
    assert selected == [(28, "current", "quarter14336")]
    winner = best["ranking"][0]
    assert (winner["prefetch_pool_tokens"], winner["terminal_long_row_batches"],
            winner["terminal_final_shape"]) == (14336, 3, "quarter")
    assert "首批下发约四分之一" in (tmp_path/"output/credit-grid-rank.md").read_text()
    path = source/"g7-bs28-cq-credit-flow.json"
    data = json.loads(path.read_bytes())
    data["blocks"][1]["arms"]["quarter14336"]["terminal_final_shape"] = "original"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="Incorrect final GET shape"):
        run(tmp_path, {"current": source})
