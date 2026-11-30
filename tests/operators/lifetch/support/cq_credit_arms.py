# SPDX-License-Identifier: Apache-2.0
"""Stable names for no-stagger natural graphs, including when expanding a resumed job."""
import os


def selections(name, choices):
    raw = os.environ.get(name)
    if raw is None:
        return choices
    selected = raw.split()
    if not selected or len(set(selected)) != len(selected) or not set(selected) <= {str(x) for x in choices}:
        raise ValueError(f"{name}: select distinct values from {choices}, got {raw!r}")
    return tuple(x for x in choices if str(x) in selected)


def final_shape(arm):
    """Stable tail schedule names shared by the runner and its receipts."""
    return "quarter" if arm.startswith("quarter") else "original"


def credit_arms(*, full=False, expanded=None):
    if expanded is None:
        flag = os.environ.get("PEER_EXPANDED_GRID", "0")
        if flag not in ("0", "1"):
            raise ValueError("PEER_EXPANDED_GRID must be 0 or 1")
        expanded = flag == "1"
    pools = (8192, 10240, 12288, 14336, 16384) if expanded else (8192, 12288, 16384)
    policies = (4, 3, 2, 1)
    if not full:
        pools = selections("PEER_CREDIT_POOLS", pools)
        policies = selections("PEER_FINAL_BATCHES", policies)
    if 4 not in policies:
        raise ValueError("PEER_FINAL_BATCHES must include the original four-batch control")
    controls = {4: "off", 3: "final", 2: "two", 1: "one"}
    limited = {4: "pre", 3: "both", 2: "two", 1: "one"}
    arms = {controls[count]: (0, count) for count in policies}
    if expanded and 3 in policies:
        arms["quarter"] = (0, 3)
    for pool in pools:
        for count in policies:
            arms[f"{limited[count]}{pool}"] = (pool, count)
        if expanded and 3 in policies:
            arms[f"quarter{pool}"] = (pool, 3)
    chosen = os.environ.get("PEER_CREDIT_ARMS", "").split()
    if full or not chosen:
        return arms
    if not set(chosen) <= arms.keys() or len(set(chosen)) != len(chosen):
        raise ValueError(f"PEER_CREDIT_ARMS must select distinct known arms from {list(arms)}, got {chosen}")
    return {arm: arms[arm] for arm in dict.fromkeys(["off", *chosen])}


if __name__ == "__main__":
    for name, (pool, batches) in credit_arms().items():
        print(name, pool, batches, final_shape(name))
