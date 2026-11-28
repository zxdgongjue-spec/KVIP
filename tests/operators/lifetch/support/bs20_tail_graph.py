# SPDX-License-Identifier: Apache-2.0
"""Run the archived ten-state execution order with the existing terminal probe."""
from contextlib import ExitStack

CALLS = 10
WARMUPS = 4
ORIGIN = "one_diagnostic_graph_ten_independent_states"


def check_state_order(states, phases, source_fingerprint, arm, *, guarded=True):
    if len(states) != CALLS or len({id(state) for state in states}) != CALLS or len(phases) != CALLS:
        raise ValueError("Expected ten distinct states and ten archived duty receipts")
    for ordinal, (state, phase) in enumerate(zip(states, phases, strict=True)):
        launch = state.large_window_launch
        if (state.roster_index != ordinal or state.bs20_phase != phase
                or launch.source_fingerprint != source_fingerprint
                or launch.bs20_arm != arm or hasattr(state, "bs20_reference") != guarded):
            raise ValueError(f"State {ordinal}: duty phase, original LI image or four-window control differs")
    if len({id(state.lease) for state in states}) != 1:
        raise ValueError("Packed replay must use one shared stream-ordered lease")


def replay(torch, states, reset, probe, repo, quarantine):
    stream = torch.npu.current_stream(states[0].device)
    graph = torch.npu.NPUGraph()
    capture = torch.npu.Stream()
    pending = False
    attached = []
    try:
        # Match the timed path's pre-capture registration and queue history.
        for state in states:
            reset(state)
            state.forward.set_diagnostics(False)
        for state in states:
            pending = True
            state.forward()
            stream.synchronize()
            state.check_completion()
            pending = False
            reset(state)
        stream.synchronize()

        mhz = states[0].forward.calibrate_counter_mhz()
        library = None
        for state in states:
            library = probe.attach_probe(state, repo, library)
            attached.append(state)
        stream.synchronize()
        if len({state._terminal_probe[0].data_ptr() for state in states}) != CALLS:
            raise ValueError("Two ordinals share the same diagnostic mailbox")
        with ExitStack() as scopes:
            scopes.enter_context(states[0].lease.capture_scope())
            scopes.enter_context(torch.npu.stream(capture))
            pending = True
            with torch.npu.graph(graph, stream=capture):
                for state in states:
                    state.forward()
            capture.synchronize()
            pending = False
        if hasattr(states[0].lease, "retain_graph"):
            states[0].lease.retain_graph(graph)

        for _ in range(WARMUPS + 1):
            for state in states:
                reset(state)
                state._terminal_probe[0].zero_()
            stream.synchronize()
            pending = True
            graph.replay()
            stream.synchronize()
            for state in states:
                state.check_completion()
            pending = False
        return mhz
    except BaseException as error:
        if pending:
            quarantine("terminal_clock_graph_completion_uncertain", error)
        raise
    finally:
        if not pending:
            graph.reset()
            for state in attached:
                probe.restore_probe(state)
            stream.synchronize()
