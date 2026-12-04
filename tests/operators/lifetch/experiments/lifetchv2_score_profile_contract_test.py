#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""CPU-only contract tests for the LIFetchV2 AIC/AIV profiling fixture."""

import sys
from pathlib import Path

import numpy as np

SUPPORT = Path(__file__).resolve().parents[1] / "support"
sys.path.insert(0, str(SUPPORT))

from v2_bench import resolve_active_q_counts, score_profile_summary, v2_timeline  # noqa: E402


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def main():
    require(
        np.array_equal(resolve_active_q_counts(4, (2,)), np.array([2, 2, 2, 2], np.int32)),
        "single active-Q value must broadcast",
    )
    require(
        np.array_equal(resolve_active_q_counts(4, (1, 2, 3, 4)), np.array([1, 2, 3, 4], np.int32)),
        "per-request active-Q vector mismatch",
    )

    try:
        resolve_active_q_counts(4, (1, 2))
    except ValueError:
        pass
    else:
        raise AssertionError("short active-Q vector must be rejected")

    trace = []
    for _ in range(2):
        phase = [0] * 16
        phase[0:9] = [110, 120, 130, 140, 150, 160, 170, 100, 110]
        trace.append([phase[:] for _ in range(4)])

    detail = v2_timeline(
        trace,
        [[256, 0, 0, 0], [256, 256, 256, 0]],
        [0, 0],
        batch_per_round=2,
        groups=2,
        aic_trace=[
            [[102, 108, 0, 1], [103, 109, 1, 2]],
            [[104, 111, 0, 1], [105, 112, 1, 2]],
        ],
        active_q=[1, 3],
        key_lengths=[128, 256],
        history=256,
        total_aics=2,
        post_aiv_count=0,
    )

    first, second = detail["rows"]
    require(first["aic_mmad_m"] == 64, "Q1 Cube M must be padded to 64")
    require(first["aiv_query_rows"] == [1, 0], "Q1 AIV split mismatch")
    require(first["s2_tiles"] == 1, "Q1 S2 tile count mismatch")
    require(second["aic_mmad_m"] == 128, "Q3 Cube M must be padded to 128")
    require(second["aiv_query_rows"] == [2, 1], "Q3 AIV split mismatch")
    require(second["s2_tiles"] == 2, "Q3 S2 tile count mismatch")
    require(len(detail["score_aic_intervals"]) == 4, "AIC intervals missing")
    require(detail["score_aic_intervals"][0]["tile_count"] == 1, "AIC tile range missing")

    detail["score_producers"] = [
        dict(request=1, aiv=0, start_at=0, published_at=10, tile_count=1),
        dict(request=1, aiv=1, start_at=0, published_at=8, tile_count=1),
        dict(request=2, aiv=2, start_at=0, published_at=12, tile_count=1),
        dict(request=2, aiv=3, start_at=0, published_at=6, tile_count=1),
    ]
    summary = score_profile_summary(detail)
    require(len(summary) == 2, "Q/S2 profile groups mismatch")
    require(summary[0]["aic_score_range"]["samples"] == 2, "Q1 AIC samples missing")
    require(summary[0]["aic_ticks_per_tile"]["samples"] == 2, "AIC per-tile samples missing")
    require(summary[1]["aiv_score_range"]["samples"] == 2, "Q3 AIV samples missing")
    require(summary[1]["aiv_ticks_per_tile"]["samples"] == 2, "AIV per-tile samples missing")
    require(summary[0]["aiv_lane0_score_range"]["samples"] == 1, "AIV lane0 samples missing")
    require(summary[0]["aiv_lane1_score_range"]["samples"] == 1, "AIV lane1 samples missing")
    require(summary[1]["aiv_lane0_ticks_per_tile"]["samples"] == 1, "Q3 AIV lane0 tile samples missing")
    require(summary[1]["aiv_lane1_ticks_per_tile"]["samples"] == 1, "Q3 AIV lane1 tile samples missing")

    print("LIFETCHV2_SCORE_PROFILE_CONTRACT_PASS")
    print("PASS active_q_broadcast=1 active_q_vector=1 aic_geometry=2 aiv_geometry=2")


if __name__ == "__main__":
    main()
