# SPDX-License-Identifier: Apache-2.0
"""Restrict the local DDR service's CPUs before exec, leaving memory policy unchanged."""
import os
import re
import sys
from pathlib import Path


def _allowed_cpus(text, allowed):
    selected = set()
    for entry in text.strip().split(","):
        if not re.fullmatch(r"[0-9]+(?:-[0-9]+)?", entry):
            raise ValueError("Malformed node cpulist")
        lo, _, hi = entry.partition("-")
        first, last = int(lo), int(hi or lo)
        if first > last:
            raise ValueError("Reversed CPU range")
        selected.update(cpu for cpu in allowed if first <= cpu <= last)
    return selected


def apply_affinity(card, policy, root=Path("/sys/devices/system/node")):
    # The card-1 default is an empirical control for server 16. Other
    # cards retain the inherited mask unless a node was explicitly given.
    if policy == "off" or (policy == "auto" and card != "1"):
        return f"action=inherit reason={'off' if policy == 'off' else 'no_default'}"
    if policy == "auto":
        policy = "2"
    if not re.fullmatch("[0-9]{1,9}", policy):
        return "action=inherit reason=invalid_node"
    node = int(policy)
    try:
        text = (root / f"node{node}" / "cpulist").read_text()
        cpus = _allowed_cpus(text, os.sched_getaffinity(0))
        if not cpus:
            return f"node=N{node} action=inherit reason=no_allowed_cpu"
        os.sched_setaffinity(0, cpus)
    except (OSError, AttributeError, ValueError) as exc:
        return f"node=N{node} action=inherit reason=unavailable errno={getattr(exc, 'errno', None)}"
    try:
        actual = ",".join(map(str, sorted(os.sched_getaffinity(0))))
    except OSError:
        actual = "unknown"
    return f"node=N{node} action=bind cpus={actual}"


if __name__ == "__main__":
    arm, card, policy, *service = sys.argv[1:]
    decision = apply_affinity(card, policy)
    print(f"PEER_AFFINITY arm={arm} pid={os.getpid()} card={card} {decision} memory_policy=inherited", flush=True)
    os.execvp(service[0], service)
