# SPDX-License-Identifier: Apache-2.0
"""Use the native large-batch tail and verify its actual per-team row handoffs."""
from pathlib import Path

from bs20_stage_candidate import BATCHES

SYMBOL = "v9_parallel_terminal_large"


def bind_dynamic(states, launch):
    from large_two_cold import attach

    libraries = {Path(s.rotating.library._name).resolve(strict=True) for s in states}
    if len(libraries) != 1 or any(getattr(s, "_bs20_stage_libraries", None) for s in states):
        raise ValueError("Expected clean packed states sharing one native tail library")
    library, = libraries
    for state in states:
        attach(state, launch)
    return SYMBOL, library.parent.name, library


def decode_schedule(raw, batch):
    if batch not in BATCHES or len(raw) != 128:
        raise ValueError("Malformed native terminal schedule")
    # TerminalRowSchedule: ready, next rank, finishedTeams; order; arrivals; successor.
    order, arrivals, successor = raw[32:64], raw[64:96], raw[96:]
    if raw[:3] != [0, 16 + batch, 16] or sorted(order[:batch]) != list(range(batch)):
        raise ValueError("Native tail did not retire all teams or assigned an invalid order")
    if arrivals != [4] * batch + [0] * (32 - batch) or any(successor[batch:]):
        raise ValueError("Incomplete four-Q retirement in native tail")
    routes, seen = [], set()
    for first in order[:16]:
        row, route = first, []
        while row != batch:
            if not 0 <= row < batch or row in seen:
                raise ValueError("Invalid or repeated row in a device-recorded handoff")
            route.append(row)
            seen.add(row)
            row = successor[row] - 1
        routes.append(route)
    if len(seen) != batch:
        raise ValueError("A native tail row is missing from the team routes")
    return dict(team_rows=routes, retired_queries=sum(arrivals))


def read_dynamic_schedule(state):
    return decode_schedule(state.forward.terminal.row_schedule.cpu().reshape(-1).tolist(), state.batch)
