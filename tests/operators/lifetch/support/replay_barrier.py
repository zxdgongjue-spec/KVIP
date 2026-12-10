# SPDX-License-Identifier: Apache-2.0
"""Same-host replay rendezvous, outside the device event interval."""

import os
import time
from pathlib import Path

POLL_SECONDS = 0.002
RELEASE_LEAD_NS = 15_000_000


def replay_barrier(case, phase):
    root = os.environ.get("KVIP_BENCH_REPLAY_SYNC")
    if root is None:
        return None
    root = Path(root)
    rank = int(os.environ["KVIP_BENCH_REPLAY_RANK"])
    size = int(os.environ["KVIP_BENCH_REPLAY_SIZE"])
    timeout = float(os.environ["KVIP_BENCH_REPLAY_TIMEOUT"])

    def rendezvous(step, warmup):
        folder = root / case / phase / ("warmup" if warmup else "measured") / str(step)
        folder.mkdir(parents=True, exist_ok=True)
        ready = folder / f"{rank}.ready"
        temp = ready.with_suffix(".tmp")
        temp.write_text(str(time.monotonic_ns()))
        temp.replace(ready)
        peers = [folder / f"{index}.ready" for index in range(size)]
        deadline = time.monotonic() + timeout
        while True:
            if (root / "abort").exists():
                raise RuntimeError("Parallel LIFetch benchmark aborted")
            if all(peer.exists() for peer in peers):
                break
            if time.monotonic() >= deadline:
                missing = [peer.stem for peer in peers if not peer.exists()]
                raise TimeoutError(f"Replay barrier timed out at {case}/{phase}/{step}, missing ranks {missing}")
            time.sleep(POLL_SECONDS)
        release = max(int(peer.read_text()) for peer in peers) + RELEASE_LEAD_NS
        delay = (release - time.monotonic_ns()) / 1e9 - 0.005
        if delay > 0:
            time.sleep(delay)
        while time.monotonic_ns() < release:
            pass

        def record(begin, submitted):
            (folder / f"{rank}.launch").write_text(f"{begin} {submitted}\n")

        return record

    return rendezvous
