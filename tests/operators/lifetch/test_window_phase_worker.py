# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace

import numpy as np
import pytest

from support import window_phase_worker as worker


def test_natural_reference_then_reversed_controlled_graphs(monkeypatch, tmp_path):
    states = [SimpleNamespace(lease=7, batch=32) for _ in range(10)]
    calls = []

    class Replay:
        captured = {"1024": [object() for _ in states]}
        images = {"natural": {}, "guarded": {}}
        reference_address_checks = {}
        mhz = 1000.0

        def run_orders(self, orders, guarded, *, reference_arms, warmup, reference_only=False):
            calls.append((orders, guarded, reference_arms, warmup, reference_only))
            if not guarded:
                self.reference_address_checks = {1024: len(states)}
            return orders

    monkeypatch.setattr(worker, "WindowPhaseReplay", lambda *args: Replay())
    proof = {}
    assert worker.measure(None, proof, None, None, states, None, SimpleNamespace(warmup=4), tmp_path,
                          timed=tmp_path)["correctness"] == "PASS"
    assert calls == [([["off"]], False, {"off"}, 0, True),
                     ([["off", "w3", "w2"], ["w2", "w3", "off"]], True, set(), 4, False)]
    assert len(proof["captured_work"]) == 10 and proof["restored_address_checks"] == {1024: 10}


def test_tail_clock_uses_last_private_receipt_including_second_row():
    stamps = np.zeros((32, 4, 32), dtype=np.int64)
    stamps[:, :, 0] = 10
    private = np.zeros((32, 4), dtype=np.int64)
    first = private.copy()
    for r, q, first_seen, last_seen in ((0, 2, 60, 70), (31, 3, 50, 150)):
        private[r, q] = 4
        first[r, q] = first_seen
        stamps[r, q, 23] = last_seen
        stamps[r, q, 10] = 170
    assert worker.completion_clocks(stamps, private, first) == dict(
        tail_enter_tick=10, first_private_cq_tick=50, last_private_cq_tick=150)
    stamps[31, 3, 23] = 0
    with pytest.raises(ValueError, match="last private CQ"):
        worker.completion_clocks(stamps, private, first)


def test_each_nonempty_prefetch_post_must_retire_on_its_row():
    counts = np.broadcast_to([0, 1, 2, 3], (32, 4))
    status = np.zeros((64, 8), dtype=np.uint64)
    status[::2, 0] = worker.FINAL_MAGIC
    status[::2, 1] = 6
    status[::2, 3] = 3
    worker.check_prefetch_retirement(status, counts)
    status[-2, 3] = 2
    with pytest.raises(ValueError, match="Unequal posted and retired"):
        worker.check_prefetch_retirement(status, counts)
