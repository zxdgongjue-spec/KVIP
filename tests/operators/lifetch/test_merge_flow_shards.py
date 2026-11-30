# SPDX-License-Identifier: Apache-2.0
from copy import deepcopy

import pytest

from cq_credit_arms import credit_arms, final_shape
from flow_shard_plan import BATCHES, GROUPS, SHARDS
from merge_flow_shards import merge


def package(shard="small3", site="B20", *, full=False):
    spec = credit_arms(full=True, expanded=True)
    revision, boot, card = "c"*40, "same-device-boot", 0
    arms = ["off", *SHARDS[shard]]
    measured = arms if full else arms[:2]
    root = f"/archives/large-q4-cq-credit-flow-{shard}-search-{site}-NPU{card}-{revision}-{boot}"
    cells, choices = [], {}
    for bs in BATCHES if full else (32,):
        for group in GROUPS:
            reference = dict(root=f"/local/{site}/serial", blocks={"1": {"graph": 100}, "2": {"graph": 100}},
                             mean_us={"graph": 100})
            blocks = [dict(arms={}) for _ in (0,1)]
            aggregate, images = {}, {}
            for ordinal, arm in enumerate(measured):
                time = 90 if arm == "off" else 75 + ordinal
                block = dict(profiled_graph=time, terminal_final_shape=final_shape(arm))
                for b in blocks:
                    b["arms"][arm] = block.copy()
                aggregate[arm] = dict(**block, prefetch_pool_tokens=spec[arm][0], terminal_long_row_batches=spec[arm][1])
                images[arm] = dict(li_binary_sha256="l"*64, tail_binary_sha256="t"*64)
            cells.append(dict(site=site,card=card,scorer="current",mode="natural",study="cq-credit-flow",
                              group=group,batch=bs,versions=images,blocks=blocks,
                              aggregate=aggregate,same_card_archived_serial=reference))
        choices[str(bs)] = dict(batch=bs, scorer="current", arm=measured[1], status="HISTORICAL_SCREEN_ONLY",
                                confirmed_winner=None, confirmation_attempts=[])
    return dict(format="kvip-flow-shard-v1", scope="large-q4-cq-credit-flow", revision=revision, boot=boot, shard=shard,
                site=site, card=card, assigned=arms, search_root=root, groups=GROUPS, batches=BATCHES,
                cells=cells, confirmation_cells={}, confirm_roots={}, per_batch=choices, complete=full,
                checked_candidate_cells=len(cells)*(len(measured)-1),
                planned_candidate_cells=len(BATCHES)*len(GROUPS)*(len(arms)-1))


def verify(data, *, serial=100, claimed=20):
    arm=data["assigned"][1]
    root=data["search_root"].replace("-search-",f"-confirm-{arm}-")
    samples=deepcopy(data["cells"])
    for r in [*samples, *data["cells"]]:
        r["same_card_archived_serial"].update(blocks={"1":{"graph":serial},"2":{"graph":serial}}, mean_us={"graph":serial})
    key=f"BS32:{arm}"
    data["confirmation_cells"][key]=samples
    data["confirm_roots"][key]=root
    data["per_batch"]["32"].update(status=f"CONFIRMED_{claimed}", confirmed_winner=dict(scorer="current", arm=arm),
                                   confirmation_attempts=[dict(arm=arm, root=root, status=f"CONFIRMED_{claimed}")])
    return data


def test_incomplete_packages_never_fill_each_others_gaps():
    first=package()
    second=package("single","B12")
    first["cells"].pop()
    second["cells"].pop(0)
    for data in (first, second): data["checked_candidate_cells"] -= 1
    report=merge([first,second])
    assert set(report["missing_shards"]) == {"quarter3","small2"} and not report["complete"]
    assert all(v["batches"][32]["best_vs_off"] is None for v in report["shards"])


def test_complete_shards_per_machine_summary():
    packages=[package(shard,site,full=True) for shard,site in zip(SHARDS,("B12","B16","B20","B24"))]
    report=merge(packages)
    assert report["complete"] and not report["missing_shards"]
    row=report["shards"][0]["batches"][24]
    assert "off" not in row["rules_vs_off"] and row["confirmed"] is None
    assert row["rules_vs_off"][row["best_vs_off"]]["worst"]["gain_pct"] == pytest.approx(100*(90-76)/90)
    with pytest.raises(ValueError, match="Duplicate shard"): merge([packages[0]]*2)
    packages[1]["revision"]="e"*40
    with pytest.raises(ValueError, match="Mixed controller"): merge(packages)


def test_cross_check_confirmation_and_reject_mismatched_scope():
    data=verify(package())
    row=merge([data])["shards"][0]["batches"][32]
    assert row["confirmed"]["tier"] == 20 and row["confirmed"]["fresh_worst"]["gain_pct"] == 24
    entry=next(iter(data["confirmation_cells"].values()))[0]
    arm=data["assigned"][1]
    entry["blocks"][0]["arms"][arm]["profiled_graph"]=96
    entry["aggregate"][arm]["profiled_graph"]=86
    with pytest.raises(ValueError, match="contradicts raw"): merge([data])
    data=verify(package())
    data["search_root"]+="-wrong"
    with pytest.raises(ValueError, match="Foreign search scope"): merge([data])
    data=verify(package())
    data["confirmation_cells"][next(iter(data["confirm_roots"]))][0]["same_card_archived_serial"]=None
    with pytest.raises(ValueError, match="Missing or changed same-card"): merge([data])
