# SPDX-License-Identifier: Apache-2.0
"""Same-input strong serial for the mainline ten-call graph benchmark."""
from copy import copy
from types import SimpleNamespace

import numpy as np

from reporting import timing_summary

CALLS = 10

# NativeMtp.prepare writes every descriptor, counter and exported slot. Only
# its input tensors (including the initial maps/payload) may alias another call.
MUTABLE_FIELDS = (
    "forward", "reverse", "cursors", "destinations", "counts", "indices",
    "offsets", "outputs", "resident_lengths", "profiling", "output",
)


def _zero_empty_slots(torch, payload, inverse):
    # Ascend's in-place masked fill accepts int8. The signed view aliases the
    # original byte storage, so zeroing vacancies preserves every occupied KV.
    slots = payload.view(torch.int8).view(*inverse.shape, -1)
    slots.masked_fill_((inverse < 0).unsqueeze(-1), 0)


def _replica(torch, template):
    state = copy(template)
    for name in MUTABLE_FIELDS:
        setattr(state, name, torch.empty_like(getattr(template, name)))
    state.total = state.counts[state.batch:]
    return state


def _verify_maps(forward, inverse):
    """Both directions must describe exactly the same set of occupied slots."""
    if forward.ndim != 2 or inverse.ndim != 2 or forward.shape[0] != inverse.shape[0]:
        raise ValueError("serial Index batch shapes differ")
    for row, (mapping, owners) in enumerate(zip(forward, inverse)):
        slots = np.flatnonzero(owners >= 0)
        tokens = owners[slots]
        if (np.any(tokens >= mapping.size) or np.any(mapping < -1) or np.any(owners < -1)
                or np.count_nonzero(mapping >= 0) != slots.size
                or not np.array_equal(mapping[tokens], slots)):
            raise AssertionError(f"serial forward/reverse Index disagree on row {row}")


def _check_workers(runtime, resources):
    leases = tuple(resources.leases)
    if len(leases) != CALLS or len(set(leases)) != CALLS:
        raise RuntimeError("expected one captured GET lease for each of the ten outputs")
    for lease in leases:
        queue = runtime.get_graph_urma_resources(lease)
        if queue["worker_count"] != 2 or queue["jettys_per_core"] != 1:
            raise RuntimeError("strong serial needs two GET workers with one Jetty each")


def _report(graph_times, profile, counts, batch):
    graph = timing_summary([elapsed / CALLS for elapsed in graph_times])
    stages = profile["timing"]["stage_samples_us"]
    for key in ("li", "lidu_prepare", "fetch"):
        if len(stages[key]) != CALLS:
            raise ValueError(f"serial profile missing calls for {key}")
    li = timing_summary(stages["li"])
    tail = timing_summary(np.add(stages["lidu_prepare"], stages["fetch"]))
    return dict(
        graph_calls=CALLS, measured_replays=len(graph_times), serial_get_workers=2,
        graph_mean_us=graph["mean_us"], graph_p50_us=graph["p50_us"],
        graph_samples_us=graph["samples_us"], graph_event_us=graph_times,
        LI_mean_us=li["mean_us"], LI_p50_us=li["p50_us"],
        tail_mean_us=tail["mean_us"], tail_p50_us=tail["p50_us"],
        LI_samples_us=li["samples_us"], tail_samples_us=tail["samples_us"],
        lidu_prepare_mean_us=float(np.mean(stages["lidu_prepare"])),
        fetch_mean_us=float(np.mean(stages["fetch"])),
        profile_span_p50_us=profile["timing"]["p50_us"],
        profile_trace=profile["trace"], misses_per_call=counts,
        checked_queries=CALLS * batch * 4 * len(graph_times),
        checked_calls=CALLS * len(graph_times), checked_rows=CALLS * batch * len(graph_times),
        correctness="PASS",
    )


def _submit_ten(indexer, states, selected):
    # The output consumed by LIDU must be the one written in this invocation.
    if len(states) != CALLS or len(selected) != CALLS:
        raise ValueError("Expected ten independent serial states")
    for i, replica in enumerate(states):
        selected[i] = indexer.launch(i)
        replica.launch(selected[i])


def run_packed_serial(config, torch, runtime, expanded, device, payload, inputs,
                      initial_map, initial_inverse, seeded, resident, sparse_mode, *,
                      diagnostic_folder, replay):
    """Run ten independent native LI → LIDU → two-worker BatchGet calls per graph."""
    from execution import (
        NativeFetchSession, NativeMtp, Registration,
        native_mtp_fixture, prepare_native_bitmap, seed_native_bitmap,
    )
    from kvip.cache.lru import SlotLRU
    from native_li_v2 import PackedLI, provider_for_run
    from qli_v2_profile import profile_serial

    if config.measured_replays < 1 or config.warmup < 0:
        raise ValueError("invalid serial graph replay counts")
    Registration.require_a5_dsa_registration(("lidu_fused_batch_get_prepare_mtp_out",))
    fixture = native_mtp_fixture(torch, device, inputs, sparse_mode)
    synthetic = getattr(config, "miss_oracle", None) is not None
    indexer = PackedLI(torch, fixture, replay.query_ends, config.history, CALLS, provider_for_run(torch),
                       shared_pages=synthetic)
    # Fail before preparing the first real GET if these source tensors or their
    # causal mask disagree with the captured score oracle.
    eager = indexer.launch(0).cpu().numpy().reshape(config.batch, 4, 2048)
    replay.validate_topk(eager)
    session = SimpleNamespace(runtime=runtime, device_table=expanded, cpu_payload=payload,
                              batch_get_attempted=False)
    owner = SimpleNamespace(batch=config.batch, resident_budget=resident,
                            cache_map=initial_map, lease=None, session=session)
    state = NativeMtp(torch, device, owner, fixture,
                      source_tokens=config.history, padded_tokens=config.history)
    state.reverse_initial.copy_(initial_inverse)
    # NativeMtp fills empty slots with token 0. Mainline starts those physical
    # bytes at zero; keep both arms' starting buffers byte-identical.
    _zero_empty_slots(torch, state.initial_payload, initial_inverse)
    prepare_native_bitmap(torch, state)
    lru = SlotLRU()
    lru.resize(resident, resident)
    lru.commit(np.arange(seeded, dtype=np.int32))
    state.preferred.copy_(torch.from_numpy(lru.slots).to(device).expand(config.batch, -1))
    for row in range(config.batch):
        seed_native_bitmap(torch, state, row, lru.bitmap[0])

    states = [state] + [_replica(torch, state) for _ in range(CALLS - 1)]
    selected = [None] * CALLS
    stream = torch.npu.current_stream(device)
    capture = torch.npu.Stream()
    graph = torch.npu.NPUGraph()
    completed = False
    initial_cpu = initial_map.cpu().numpy()
    _verify_maps(initial_cpu, initial_inverse.cpu().numpy())

    def reset():
        indexer.indices.fill_(-1)
        for replica in states:
            replica.reset()

    def submit():
        _submit_ten(indexer, states, selected)

    # Cutoff verification is O(history). Reuse it only when all token IDs of
    # this invocation are identical to an already verified selection. KV,
    # both map directions, exported slots and row counts are checked anew.
    last_selection = eager.copy()
    def validate(*, measured=False):
        nonlocal last_selection
        counts = []
        for replica, tensor in zip(states, selected):
            ids = tensor.detach().cpu().numpy().reshape(config.batch, 4, -1)
            if last_selection is None or not np.array_equal(last_selection, ids):
                replay.validate_topk(ids)
                last_selection = ids.copy()
            if measured and synthetic:
                replay.record_call(ids)
            actual = replica.verify(tensor)[:-1]
            for row, count in enumerate(actual):
                unique = np.unique(ids[row])
                if count != np.count_nonzero(initial_cpu[row, unique] < 0):
                    raise AssertionError(f"serial LIDU miss count disagrees on row {row}")
            _verify_maps(replica.forward.cpu().numpy(), replica.reverse.cpu().numpy())
            counts.append(actual)
        return counts

    # Resource preparation performs real GETs for each caller-owned buffer.
    # Reset on the capture stream before recording any LI.
    resources = runtime.graph_resources()
    try:
        reset()
        stream.synchronize()
        with torch.npu.stream(capture):
            with resources.prepare(capture):
                submit()
            capture.synchronize()
            reset()
            with resources.capture(capture), torch.npu.graph(graph, stream=capture):
                submit()
        capture.synchronize()
        _check_workers(runtime, resources)
        for _ in range(config.warmup):
            reset()
            stream.synchronize()
            graph.replay()
            stream.synchronize()
        events, counts = [], []
        for _ in range(config.measured_replays):
            reset()
            stream.synchronize()
            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            events.append(begin.elapsed_time(end) * 1000)
            counts.extend(validate(measured=True))
        reset()
        stream.synchronize()
        profile = profile_serial(torch, graph, stream, diagnostic_folder)
        validate()
        if profile["li_source"] != "QuantLightningIndexerV2" or profile["metadata_in_graph"]:
            raise RuntimeError("Unexpected LI-v2 serial graph")
        report = _report(events, profile, counts, config.batch)
        report.update(indexer.receipt(), li_v2_launches=len(profile["timing"]["stage_samples_us"]["li"]))
        completed = True
        return report
    finally:
        try:
            capture.synchronize()
            stream.synchronize()
        except BaseException as exc:
            NativeFetchSession.quarantine("Strong serial GET completion uncertain", exc)
        graph.reset()
        resources.close(discard_result=not completed)
