# SPDX-License-Identifier: Apache-2.0
"""BS20 LI guards independently verify window work and record natural tail variation."""
import json
from types import SimpleNamespace

import numpy as np
import pytest

from support import bs20_roster_replay as replay
from four_rank_controlled import evidence, window_inputs


def sample():
    ref = {f"r0_{tag}{k}": np.empty((0, 5), dtype="<i4") for tag in ("w", "q") for k in range(4)}
    ref["r0_w1"] = np.array([[0, 10, 2, 6560, 8]], dtype="<i4")
    ref["r0_q0"] = np.array([[1, 11, 2, 7216, 9]], dtype="<i4")
    ref["r0_q3"] = np.array([[2, 20, 3, 13120, 18]], dtype="<i4")
    seen, counts = window_inputs(ref, 1, 4)
    return ref, seen, counts, (counts != 0).astype("i4")


@pytest.mark.parametrize("column,key,field", [(2, "source", "source_page"), (4, "destination", "destination_slot")])
def test_changed_tail_preserves_window_receipt_and_locates_which_operand_changed(column, key, field):
    ref, seen, counts, status = sample()
    actual = {k: v.copy() for k, v in ref.items()}
    actual["r0_q0"][0, column], actual["r0_q3"][0, column] = ref["r0_q3"][0, column], ref["r0_q0"][0, column]
    proof = evidence(ref, actual, counts, seen, status)
    before = evidence(ref, ref, counts, seen, status)
    other = "source" if key == "destination" else "destination"
    assert proof["ordered_prefetch_match"] and not proof["ordered_match"]
    assert proof["ordered_tail_mismatches"] == 2 and proof[f"ordered_tail_{key}_mismatches"] == 2
    assert proof[f"ordered_tail_{other}_match"] and not proof[f"ordered_tail_{key}_match"]
    assert proof[f"actual_final_{key}s_sha256"] != before[f"actual_final_{key}s_sha256"]
    assert proof[f"actual_final_{other}s_sha256"] == before[f"actual_final_{other}s_sha256"]
    assert proof["first_mismatch"]["columns"] == [field]


def test_scorer_relaxes_only_tail_and_logs_true_window_failure(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    ref, seen, counts, status = sample()
    actual = {k: v.copy() for k, v in ref.items()}
    actual["r0_q0"][0, 4] += 1
    state = SimpleNamespace(bs20_reference=ref, frozen_binding=(None, None, torch.tensor(seen), None,
                           torch.tensor(status[:, :, None])))
    counts = {"row_window_prefetch": counts.tolist()}
    monkeypatch.setenv("BS20_SCORE_HELPERS", "1")
    assert not replay.guard_receipt(state, actual, counts)["ordered_match"]
    monkeypatch.setenv("BS20_SCORE_HELPERS", "0")
    with pytest.raises(ValueError, match="ordered_match=False"):
        replay.guard_receipt(state, actual, counts)
    monkeypatch.setenv("BS20_SCORE_HELPERS", "1")
    state.frozen_binding[4].zero_()
    path = tmp_path / "guard-failed.json"
    with pytest.raises(ValueError, match="ordered_prefetch_match=False"):
        replay.guard_receipt(state, actual, counts, failure_path=path)
    assert json.loads(path.read_text())["guard_failures"] == 1


def test_resumed_guard_accepts_only_approved_revision_and_identical_other_operands(monkeypatch):
    args = SimpleNamespace(group=2, batch=20, window_density=True, captured_score_oracle=True,
                           large_window_policy="four-ranks")
    inputs = SimpleNamespace(query_ends=np.full((20, 4), 128_000),
                             geometry={"resident": 16_384, "history": 131328, "token_bytes": 656})
    old = dict(native="archived", host="b24", sdk="same")
    monkeypatch.setattr(replay, "reference", lambda *_: ({"identity": old}, {}))
    for k, value in dict(BS20_ROSTER_ARM="fixed", BS20_SCORE_HELPERS="1", BS20_ROSTER_GROUP="2",
                         BS20_ROSTER_FIXED_ROOT="archive", BS20_RESUMED_NATIVE="archived").items():
        monkeypatch.setenv(k, value)
    replay.preflight(args, dict(old, native="new"), inputs, None)
    for k in ("host", "sdk"):
        with pytest.raises(ValueError, match="Pinned journal"):
            replay.preflight(args, dict(old, **{k: "wrong"}), inputs, None)
    monkeypatch.setenv("BS20_RESUMED_NATIVE", "unrelated")
    with pytest.raises(ValueError, match="Pinned journal"):
        replay.preflight(args, old, inputs, None)
