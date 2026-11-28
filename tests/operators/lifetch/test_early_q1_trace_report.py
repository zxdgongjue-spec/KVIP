# SPDX-License-Identifier: Apache-2.0
"""Verify marked AIC and Service records and handle a window without admissions."""
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
from early_q1_trace_report import summarize, trace_metrics


def test_trace_metrics_uses_same_lane_and_original_score_groups():
    batch, epoch, lanes = 2, 2, 2
    events = [[0] * 16 for _ in range(8)]
    for window in range(4):
        for lane in range(lanes):
            stamp = 100 + window * 100 + lane * 5
            row = events[window * lanes + lane]
            row[:5] = [stamp + 10, stamp + 20, (window << 32) | 16, 1, stamp]
            row[13:15] = [stamp + 3, stamp + 8]
    events[5][10:13] = [3, 316, 318]
    score = [[[0] * 16 for _ in range(4)] for _ in range(32)]
    score[0][0][0] = 100
    for group in range(16):
        score[group][3][:3] = [400, 400 + group, 500 + group]
    metrics = trace_metrics(batch, epoch, lanes, events, score)
    assert metrics["original_score_owner_groups"] == [1]
    report = summarize(metrics)
    assert report["first_doorbell_from_anchor_ticks"] == 216
    assert report["last_doorbell_from_anchor_ticks"] == 218
    assert report["max_original_owner_first_credit_ticks"] == 1
    assert report["total_posted"] == 3
    assert report["last_next_score_from_anchor_ticks"] == 415

    events[5][10:13] = [0, 0, 0]
    assert summarize(trace_metrics(batch, epoch, lanes, events, score))["first_doorbell_from_anchor_ticks"] is None
    events[5][3] = 0
    with pytest.raises(ValueError, match="W2 lane 1"):
        trace_metrics(batch, epoch, lanes, events, score)
