# SPDX-License-Identifier: Apache-2.0
"""Host microbatch ordering for Q4. The inputs are request-level scheduling hints."""
from fractions import Fraction

POLICIES = ("native", "short", "miss", "joint", "ratio")


def order(rows, policy):
    """Return whole requests in launch order; keep arrival order for equal priorities."""
    if policy not in (*POLICIES, "long"):
        raise ValueError(f"unknown scheduling policy {policy!r}")
    active = [r for r in rows if not r["fully_resident"]]
    resident = [r for r in rows if r["fully_resident"]]
    if policy in ("short", "long"):
        active.sort(key=lambda r: r["length"], reverse=(policy == "long"))
    elif policy == "miss":
        active.sort(key=lambda r: -r["estimated_get"])
    elif policy == "joint":
        active.sort(key=lambda r: (r["length"], -r["estimated_get"]))
    elif policy == "ratio":
        # Q4 is fixed. ceil(length/128) approximates the score tiles per request.
        # Keep this an explicit alternate policy when length and GET count conflict.
        active.sort(key=lambda r: (-Fraction(r["estimated_get"], (r["length"] + 127) // 128),
                                   r["length"]))
    return active + resident
