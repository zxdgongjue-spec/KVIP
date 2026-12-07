# SPDX-License-Identifier: Apache-2.0
"""Ten independent LIFetchV2 calls in a single graph, using the mainline 32-word ABI."""
import ctypes
import struct
from types import SimpleNamespace

import numpy as np

from performance import replay_graph_samples
from reporting import atomic_json


def destination_templates(template, call_index, slice_bytes, registered_bytes):
    """Each Jetty keeps its token and SQ, but writes into this call's suballocation."""
    if len(template) == 0 or len(template) % 128 or call_index < 0 or slice_bytes <= 0:
        raise ValueError("Invalid V2 Jetty template or KV output slice")
    offset = call_index * slice_bytes
    if offset + slice_bytes > registered_bytes:
        raise ValueError("Packed KV slice exceeds the registered allocation")
    result = bytearray(template)
    for pos in range(56, len(result), 128):
        base, = struct.unpack_from("<Q", template, pos)
        struct.pack_into("<Q", result, pos, base + offset)
    return result


def stage_durations(trace, mhz):
    stamps = np.asarray(trace, dtype=np.int64)
    if stamps.ndim != 3 or stamps.shape[1:] != (4, 16) or not np.isfinite(mhz) or mhz <= 0:
        raise ValueError("Invalid V2 phase trace or counter calibration")
    score_start = stamps[:, :, 7].min()
    all_scores_ready = stamps[:, :, 8].max()
    first_service = stamps[:, :, 1].min()
    last_commit = stamps[:, :, 6].max()
    if not 0 < score_start <= all_scores_ready <= last_commit or not score_start <= first_service <= last_commit:
        raise ValueError("V2 score or post timestamps are out of order")
    return dict(
        LI_mean_us=float(all_scores_ready - score_start) / mhz,
        tail_mean_us=float(last_commit - all_scores_ready) / mhz,
        service_span_us=float(last_commit - first_service) / mhz,
        service_span_before_all_scores_ready_us=float(max(0, all_scores_ready - first_service)) / mhz,
        diagnostic_span_us=float(last_commit - score_start) / mhz,
        diagnostic_definition="LI=first score start to last score ready; exposed tail=last score ready to last commit",
    )


def calibrate(config, torch, device):
    import acl
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from workloads import ROOT

    # Use the existing long-running GetSystemCycle kernel on the same physical device.
    cann, headers = kvaf_build_paths(config.kvaf_root / "build-npu")
    library, = build_libraries(cache_dir=getattr(config, "pr55_calibration_cache", ROOT / "build/lifetch"),
                               cann=cann, soc=acl.get_soc_name(), headers=headers)
    function = ctypes.CDLL(str(library)).kvip_counter_calibration
    function.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    function.restype = ctypes.c_uint32
    values = torch.empty(4, device=device, dtype=torch.int64)
    capture = torch.npu.Stream(device=device)
    graph = torch.npu.NPUGraph()
    stream = torch.npu.current_stream(device)
    try:
        with torch.npu.graph(graph, stream=capture):
            if function(values.data_ptr(), capture.npu_stream):
                raise RuntimeError("Device counter calibration launch failed")
        capture.synchronize()
        ratios = []
        for _ in range(3):
            first, last = (torch.npu.Event(enable_timing=True) for _ in range(2))
            first.record(stream)
            graph.replay()
            last.record(stream)
            last.synchronize()
            start, end = values[:2].cpu().tolist()
            elapsed = first.elapsed_time(last) * 1000
            if elapsed <= 0 or end - start < 20_000_000:
                raise RuntimeError("Invalid calibration kernel timestamps")
            ratios.append((end - start) / elapsed)
        return float(np.median(ratios))
    finally:
        graph.reset()


def check_state(state, torch, replay, payload, initial_map, initial_inverse, *, measured=False):
    """Check every affected KV, complete forward/inverse maps, and real captured TopK scores."""
    statuses = state.status[:, 0].cpu().tolist()
    if any(statuses):
        raise RuntimeError(f"V2 device errors per row: {statuses}, post state={state.post_state[:, :4, 1:4].cpu().tolist()}")
    counts = state.misses[:, 0].cpu().tolist()
    selected = state.selected.cpu()
    replay.validate_topk(selected.numpy())
    if measured and hasattr(replay, "record_call"):
        replay.record_call(selected.numpy())
    slots = state.slots.cpu().long()
    batch, resident = initial_inverse.shape
    for row in range(batch):
        ids = selected[row].long().reshape(-1)
        returned = slots[row].reshape(-1)
        if not torch.all((returned >= 0) & (returned < resident)):
            raise AssertionError(f"V2 row {row} returned an invalid slot")
        forward = state.mapping[row].cpu()
        inverse = state.inverse[row].cpu()
        unique = ids.unique()
        assigned = forward[unique].long()
        prior = initial_map[row, unique]
        hit = prior >= 0
        if (not torch.equal(forward[ids].long(), returned) or assigned.unique().numel() != unique.numel()
                or not torch.equal(assigned[hit], prior[hit].long()) or counts[row] != int((~hit).sum())):
            raise AssertionError(f"V2 row {row} dedup, hit or output-slot mismatch")
        expected_forward = initial_map[row].clone()
        expected_inverse = initial_inverse[row].clone()
        victims = expected_inverse[assigned[~hit]]
        expected_forward[victims[victims >= 0].long()] = -1
        expected_forward[unique] = assigned.to(torch.int32)
        expected_inverse[assigned] = unique.to(torch.int32)
        if not torch.equal(forward, expected_forward) or not torch.equal(inverse, expected_inverse):
            raise AssertionError(f"V2 row {row} committed inconsistent forward or inverse Index")
        actual = state.output[row].cpu()[assigned]
        if not torch.equal(actual, payload[row, unique]):
            raise AssertionError(f"V2 row {row} received incorrect KV bytes")
    return counts


def run_packed_v2(config, torch, device, stream, launch, replay, payload, native_inputs,
                  query_ends, addresses, jettys, template_bytes, output, lru, initial_map,
                  initial_inverse, initial_map_device, initial_inverse_device, size, lanes, folder):
    from v2_bench import POST_TRACE_WORD, score_binding_words, v2_timeline
    from workloads import QUERIES, TOKEN_BYTES, TOPK
    calls = 10
    batch, history = initial_map.shape
    resident = initial_inverse.shape[1]
    per_call = batch * resident * TOKEN_BYTES
    arena = output.view(calls, batch, resident, TOKEN_BYTES)
    pristine = arena[0].clone()
    states = []

    def empty(shape, dtype=torch.int32):
        return torch.empty(shape, device=device, dtype=dtype)

    for call_index in range(calls):
        state = SimpleNamespace(
            output=arena[call_index], scores=empty((batch, QUERIES, history), torch.int16),
            ready=empty((batch, 2 * config.aic_count, 16), torch.int64),
            post_state=empty((batch, 29, 32)), selected=empty((batch, QUERIES, TOPK)),
            mapping=empty((batch, history)), inverse=empty((batch, resident)),
            pending=empty((batch, history)), tokens=empty((batch, QUERIES, TOPK)),
            destinations=empty((batch, QUERIES, TOPK)), slots=empty((batch, QUERIES, TOPK)),
            status=empty((batch, 32)), misses=empty((batch, 32)),
        )
        template = destination_templates(template_bytes, call_index, per_call, output.numel())
        state.templates = torch.frombuffer(template, dtype=torch.int32).to(device)
        inputs = (*native_inputs, state.scores, state.ready, state.selected)
        work = (state.mapping, lru, state.pending, state.tokens, state.destinations, state.slots,
                state.status, state.misses, addresses, state.inverse, jettys)
        state.binding = torch.tensor(
            score_binding_words(inputs, query_ends, work, state.post_state, state.templates,
                                resident, resident, lru.shape[1]),
            dtype=torch.int64, device=device)
        states.append(state)

    def reset_one(state):
        state.mapping.copy_(initial_map_device)
        state.inverse.copy_(initial_inverse_device)
        state.output.copy_(pristine)
        state.status.fill_(-1)
        state.misses.fill_(-1)
        state.selected.fill_(-1)
        state.slots.fill_(-1)

    def reset_all():
        for state in states:
            reset_one(state)

    def submit(on_stream, state):
        code = launch(on_stream.npu_stream, state.binding.data_ptr(), batch, size,
                      history, config.aic_count, lanes)
        if code:
            raise RuntimeError(f"LIFetchV2 packed call launch failed ({code})")

    graph = torch.npu.NPUGraph()
    capture = torch.npu.Stream(device=device)
    try:
        # Initialize libraries and queues outside capture, like the default LIFetchV2 benchmark.
        reset_one(states[0])
        submit(stream, states[0])
        stream.synchronize()
        if getattr(config, "miss_oracle", None) is not None:
            # Synthetic scores are sortable unsigned 16-bit keys. Identical inputs
            # across all ten calls and both arms, so one full score read suffices.
            replay.set_scores(states[0].scores.cpu().numpy().view(np.uint16))
        check_state(states[0], torch, replay, payload, initial_map, initial_inverse)
        reset_all()
        stream.synchronize()
        with torch.npu.graph(graph, stream=capture):
            for state in states:
                submit(capture, state)
        capture.synchronize()
        for _ in range(config.warmup):
            reset_all()
            stream.synchronize()
            graph.replay()
            stream.synchronize()
        counts = []
        def verify_graph(_step):
            counts.append([check_state(state, torch, replay, payload, initial_map, initial_inverse, measured=True)
                           for state in states])
        times = replay_graph_samples(torch, graph, stream, reset_all, config.measured_replays,
                                     validate_step=verify_graph)

        # Keep the timing graph intact. All ten calls read their own binding
        # at execution time, so changing only the trace pointers instruments
        # a separate replay of precisely the same ten-call graph.
        clock_mhz = calibrate(config, torch, device)
        traces = [torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device)
                  for state in states]
        for state, trace in zip(states, traces):
            state.binding[POST_TRACE_WORD] = trace.data_ptr()
        reset_all()
        stream.synchronize()
        graph.replay()
        stream.synchronize()
        timeline_rows, diagnostics = [], []
        for state, trace in zip(states, traces):
            diagnostic_counts = check_state(state, torch, replay, payload, initial_map, initial_inverse)
            timeline = v2_timeline(trace.cpu().tolist(), replay.query_ends.tolist(), diagnostic_counts,
                                   min(batch, size), lanes // QUERIES)
            diagnostics.append(stage_durations(timeline["raw"], clock_mhz))
            timeline_rows.append(timeline)
        atomic_json(folder / "pr55_v2_timeline.json",
                    dict(clock_mhz=clock_mhz, graph_calls=calls, invocations=timeline_rows,
                         phase_samples=diagnostics))
    finally:
        graph.reset()

    phases = {key: float(np.mean([p[key] for p in diagnostics]))
              for key in diagnostics[0] if key.endswith("_us")}
    normalized = np.asarray(times) / calls
    return dict(graph_mean_us=float(normalized.mean()), graph_p50_us=float(np.median(normalized)),
                graph_event_us=times, graph_samples_us=normalized.tolist(), graph_calls=calls,
                measured_replays=len(times), correctness="PASS", checked_calls=calls * len(times),
                checked_queries=calls * len(times) * batch * QUERIES, checked_rows=calls * len(times) * batch,
                misses_per_call=[rows for block in counts for rows in block],
                LI_samples_us=[p["LI_mean_us"] for p in diagnostics],
                tail_samples_us=[p["tail_mean_us"] for p in diagnostics],
                LI_p50_us=float(np.median([p["LI_mean_us"] for p in diagnostics])),
                tail_p50_us=float(np.median([p["tail_mean_us"] for p in diagnostics])),
                phase_diagnostic_calls=calls, counter_clock_mhz=clock_mhz,
                diagnostic_definition=diagnostics[0]["diagnostic_definition"], **phases)
