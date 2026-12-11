# SPDX-License-Identifier: Apache-2.0
"""Frozen native QuantLightningIndexerV2 → LIDU → two-worker KVAF graph."""
import os
from copy import copy
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reporting import timing_summary

CALLS = 10
PAGE = 128
TOPK = 2048
WIDTH = 656
MUTABLE = ("forward", "reverse", "cursors", "destinations", "counts", "indices",
           "offsets", "outputs", "resident_lengths", "profiling", "output")


def _cache_layout(rows, history, resident):
    batch = len(rows)
    stride = resident + PAGE
    if sorted(r["owner"] for r in rows) != list(range(1, batch + 1)):
        raise ValueError("The fixture requires one unique owner 1..B per row")
    # Owner-major history maps and KV. LIDU's LRU arguments are request-major.
    forward = np.full((batch, history), -1, np.int16)
    inverse = np.full((batch, stride), -1, np.int32)
    preferred = np.zeros((batch, TOPK), np.int32)
    bitmap = np.zeros((batch, (stride + 31) // 32), np.uint32)
    for row, r in enumerate(rows):
        owner = r["owner"] - 1
        hot = r["hot_slot_to_token"]
        if r["fully_resident"]:
            if not np.array_equal(hot, np.arange(r["length"])) or len(r["expected_unique_get"]):
                raise ValueError("Invalid resident row")
        else:
            a, b = r["abc"]
            if (a, b) != (r["length"] - PAGE, r["length"]) or len(hot) != resident:
                raise ValueError("Invalid ABC or hot cache geometry")
            # Native LIDU accepts a single slot budget. The protected ABC ring
            # occupies the trailing page and is excluded from every LRU list.
            tail = np.arange(a, b, dtype=np.int32)
            inverse[owner, resident + tail % PAGE] = tail
            slots = np.asarray(r["lru_candidate_slots"])
            if (slots.shape != (TOPK,) or np.unique(slots).size != TOPK or slots.min() < 0
                    or slots.max() >= resident or len(r["expected_unique_get"]) > TOPK):
                raise ValueError("The fixture GETs must fit the supplied distinct hot candidates")
            preferred[row] = slots
            np.bitwise_or.at(bitmap[row], slots // 32, np.uint32(1) << (slots % 32).astype(np.uint32))
        inverse[owner, :len(hot)] = hot
        occupied = np.flatnonzero(inverse[owner] >= 0)
        tokens = inverse[owner, occupied]
        if len(np.unique(tokens)) != len(tokens) or tokens.max() >= r["length"]:
            raise ValueError("Invalid hot/ABC token ownership")
        forward[owner, tokens] = occupied
    return forward, inverse, preferred, bitmap.view(np.int32)


def _check_topk(rows, selected):
    for row, r in zip(selected, rows):
        for q, expected in enumerate(r["expected_topk"]):
            ids = row[q]
            if (np.any(ids < -1) or not np.array_equal(np.sort(ids[ids >= 0]), expected)
                    or len(expected) != min(TOPK, r["query_ends"][q])):
                raise AssertionError(f"LI-v2 TopK mismatch for owner {r['owner']} Q{q + 1}")


def _replica(torch, source):
    replica = copy(source)
    for name in MUTABLE:
        setattr(replica, name, torch.empty_like(getattr(source, name)))
    replica.total = replica.counts[replica.batch:]
    return replica


def _states(torch, device, config, rows, view, fixture, runtime, layout):
    from execution import NativeMtp, gather_access_table, prepare_native_bitmap, seed_native_bitmap
    from ragged_common import kv_payload

    initial, inverse, preferred, bitmap = layout
    owners = np.array([r["owner"] - 1 for r in rows], dtype=np.int32)
    by_owner = sorted(rows, key=lambda r: r["owner"])
    batch, stride = inverse.shape
    pages = config.history // PAGE
    # Descriptor indices are owner*qcap+logical_page. Keep the page table in
    # that order even when the request order differs between D and E.
    ids = np.zeros((batch, pages), np.int64)
    active = np.zeros((batch, pages), np.uint8)
    for pool, r in enumerate(by_owner):
        count = len(r["page_table"])
        ids[pool, :count] = r["page_table"]
        if not r["fully_resident"]:
            active[pool, :count] = 1
    page_ids = torch.from_numpy(ids).to(device)
    table = gather_access_table(view, page_ids)
    table.valid = table.valid * torch.from_numpy(active.reshape(-1)).to(device=device, dtype=table.valid.dtype)

    class Payload:
        def __getitem__(self, key):
            pool, tokens = key
            return torch.from_numpy(kv_payload(by_owner[pool]["source_id"], tokens.numpy()))

    session = SimpleNamespace(runtime=runtime, device_table=table, cpu_payload=Payload(),
                              batch_get_attempted=False)
    source = SimpleNamespace(batch=batch, resident_budget=stride, lease=None, session=session,
                             cache_map=torch.from_numpy(initial).to(device))
    state = NativeMtp(torch, device, source, fixture, source_tokens=config.history, padded_tokens=config.history)
    state.reverse_initial.copy_(torch.from_numpy(inverse).to(device))
    state.initial_payload.view(torch.int8).reshape(batch, stride, WIDTH).masked_fill_(
        (state.reverse_initial < 0).unsqueeze(-1), 0)
    resident_rows = np.array([r["fully_resident"] for r in rows], dtype=bool)
    def i32(values):
        return torch.from_numpy(np.asarray(values, dtype=np.int32)).to(device)
    # Resident-row native mode preserves original logical slots (including -1
    # padding for Q prefixes below TopK), emits zero descriptors, and skips maps.
    state.entries = i32(np.where(resident_rows, -1, owners))
    state.budgets = i32(np.where(resident_rows, 0, stride))
    state.fixture = dict(fixture, logical_key=fixture["actual_key"],
                         actual_key=i32([0 if r["fully_resident"] else r["length"] for r in rows]))
    state.block_table = i32(owners[:, None] * (stride // PAGE) + np.arange(stride // PAGE))
    state.preferred = i32(preferred)
    prepare_native_bitmap(torch, state)
    for index, bits in enumerate(bitmap):
        seed_native_bitmap(torch, state, index, bits)
    return [state] + [_replica(torch, state) for _ in range(CALLS - 1)]


class _Oracle:
    def __init__(self, rows, layout):
        from ragged_common import kv_payload
        self.rows = rows
        self.initial, self.inverse = layout[:2]
        self.unions = [np.unique(np.concatenate(r["expected_topk"])) for r in rows]
        self.bytes = np.concatenate([kv_payload(r["source_id"], tokens)
                                     for r, tokens in zip(rows, self.unions)])
        self.expected_counts = [len(r["expected_unique_get"]) for r in rows]

    def verify(self, torch, state, selected):
        batch = len(self.rows)
        ids = selected.cpu().numpy().reshape(batch, 4, TOPK)
        _check_topk(self.rows, ids)
        counts = state.counts.cpu().tolist()
        if counts[:-1] != self.expected_counts or counts[-1] != sum(counts[:-1]):
            raise AssertionError(f"LIDU row/total misses {counts}, expected {self.expected_counts}")
        forward = state.forward.cpu().numpy()
        inverse = state.reverse.cpu().numpy()
        exported = state.destinations.cpu().numpy().reshape(batch, 4, TOPK)
        total, stride = counts[-1], inverse.shape[1]
        pages = self.initial.shape[1] // PAGE
        indices = state.indices[:total].cpu().numpy()
        offsets = state.offsets[:total].cpu().numpy()
        outputs = state.outputs[:total].cpu().numpy()
        start = 0
        physical = []
        for row, (r, tokens, count) in enumerate(zip(self.rows, self.unions, counts)):
            owner = r["owner"] - 1
            span = slice(start, start + count)
            start += count
            # Recover the actual DMA source token and check every destination.
            idx, off = indices[span], offsets[span]
            get = (idx % pages) * PAGE + off // WIDTH
            if (np.any(idx // pages != owner) or np.any(off < 0) or np.any(off >= WIDTH * PAGE)
                    or np.any(off % WIDTH) or not np.array_equal(np.sort(get), r["expected_unique_get"])):
                raise AssertionError(f"Serial GET descriptor mismatch for owner {r['owner']}")
            slots = outputs[span] - owner * stride
            if not np.array_equal(slots, r["lru_candidate_slots"][:count]):
                raise AssertionError(f"Serial GET did not use the LRU order for owner {r['owner']}")
            expected_inverse = self.inverse[owner].copy()
            expected_inverse[slots] = get
            occupied = np.flatnonzero(expected_inverse >= 0)
            if (not np.array_equal(inverse[owner], expected_inverse) or
                    not np.array_equal(forward[owner, expected_inverse[occupied]], occupied)
                    or np.count_nonzero(forward[owner] != -1) != occupied.size):
                raise AssertionError(f"Serial Index mismatch for owner {r['owner']}")
            for q, top in enumerate(ids[row]):
                dest = np.full(TOPK, -1, dtype=np.int32)
                valid = top >= 0
                dest[valid] = forward[owner, top[valid]]
                if not np.array_equal(np.sort(dest), np.sort(exported[row, q])):
                    raise AssertionError(f"Serial LIDU slots mismatch for owner {r['owner']} Q{q + 1}")
            physical.append(owner * stride + forward[owner, tokens].astype(np.int64))
        device_slots = torch.from_numpy(np.concatenate(physical)).to(state.output.device)
        actual = state.output.view(torch.int8).index_select(0, device_slots).cpu().numpy().view(np.uint8)
        if not np.array_equal(actual, self.bytes):
            raise AssertionError("Serial KV payload mismatch after GET")
        return counts[:-1]


def _runtime(kvaf, config):
    get = kvaf.GetExecutionConfig("urma", "aiv", "direct")
    put = kvaf.PutExecutionConfig("urma", "aiv")
    binary = Path(config.kvaf_root) / "build-npu" / "bin"
    def resources(op):
        return kvaf.ExecutionResources(cores=2, jettys=1,
                                       kernel_path=str(binary / f"kvaf_execute_batch_{op}_kernels.o"))
    return kvaf.NpuRuntime(batch_get_token_bytes=WIDTH, batch_get_tokens_per_block=PAGE,
                           device_id=config.device, transport_mode="urma", default_get=get, default_put=put,
                           get_resources=[(get, resources("get"))], put_resources=[(put, resources("put"))])


def run(config, rows, folder):
    import kvaf
    import torch
    import torch_npu  # noqa: F401
    from execution import NativeFetchSession, Registration, native_mtp_fixture
    from native_li_v2 import PackedLI, provider_for_run
    from qli_v2_profile import profile_serial
    from ragged_common import register_pages, score_inputs

    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Native ACLNN and PyTorch stream order requires TASK_QUEUE_ENABLE=0")
    if len(rows) != config.batch or config.measured_replays < 1 or config.warmup < 0:
        raise ValueError("Invalid serial ragged replay configuration")
    torch.npu.set_device(config.device)
    device = torch.device(f"npu:{config.device}")
    stream, capture = torch.npu.current_stream(device), torch.npu.Stream(device=device)
    Registration.require_a5_dsa_registration(("lidu_fused_batch_get_prepare_mtp_out",))
    fixture = native_mtp_fixture(torch, device, score_inputs(torch, device, rows, config.history), 3)
    indexer = PackedLI(torch, fixture, np.asarray([r["query_ends"] for r in rows]), config.history,
                       CALLS, provider_for_run(torch), ragged=True)
    _check_topk(rows, indexer.launch(0).cpu().numpy().reshape(config.batch, 4, TOPK))
    layout = _cache_layout(rows, config.history, config.resident)
    oracle = _Oracle(rows, layout)
    runtime = _runtime(kvaf, config)
    table = resources = graph = None
    complete = False
    try:
        table, view = register_pages(torch, runtime, stream, device, rows, config.kvaf_server)
        states = _states(torch, device, config, rows, view, fixture, runtime, layout)
        def reset():
            # Restore short-query padding and invalidate previous receipts so
            # an unwritten live entry cannot pass validation from a prior replay.
            indexer.indices.fill_(-1)
            for state in states:
                state.reset()
                for tensor in (state.destinations, state.counts, state.indices, state.offsets, state.outputs):
                    tensor.fill_(-2)

        def submit():
            for i, state in enumerate(states):
                state.launch(indexer.launch(i))

        def verify():
            return [oracle.verify(torch, state, selected) for state, (_, selected) in zip(states, indexer.outputs)]

        resources = runtime.graph_resources()
        graph = torch.npu.NPUGraph()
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
        leases = tuple(resources.leases)
        if len(leases) != CALLS or len(set(leases)) != CALLS:
            raise RuntimeError("Expected ten independent GET leases")
        for lease in leases:
            queues = runtime.get_graph_urma_resources(lease)
            if queues["worker_count"] != 2 or queues["jettys_per_core"] != 1:
                raise RuntimeError("Strong serial requires two GET workers with one Jetty each")
        for _ in range(config.warmup):
            reset()
            stream.synchronize()
            graph.replay()
            stream.synchronize()
        elapsed, counts = [], []
        for _ in range(config.measured_replays):
            reset()
            stream.synchronize()
            begin, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            begin.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            elapsed.append(begin.elapsed_time(end) * 1000)
            counts.extend(verify())
        reset()
        stream.synchronize()
        profile = profile_serial(torch, graph, stream, folder)
        verify()
        stages = profile["timing"]["stage_samples_us"]
        graph_time = timing_summary(np.asarray(elapsed) / CALLS)
        li = timing_summary(stages["li"])
        tail = timing_summary(np.add(stages["lidu_prepare"], stages["fetch"]))
        complete = True
        return dict(**indexer.receipt(), graph_calls=CALLS, checked_calls=len(counts),
                    checked_rows=config.batch * len(counts), checked_queries=config.batch * 4 * len(counts),
                    measured_replays=len(elapsed), graph_event_us=elapsed, graph_samples_us=graph_time["samples_us"],
                    graph_mean_us=graph_time["mean_us"], graph_p50_us=graph_time["p50_us"],
                    LI_mean_us=li["mean_us"], LI_samples_us=li["samples_us"], LI_p50_us=li["p50_us"],
                    tail_mean_us=tail["mean_us"], tail_samples_us=tail["samples_us"], tail_p50_us=tail["p50_us"],
                    lidu_prepare_mean_us=float(np.mean(stages["lidu_prepare"])),
                    fetch_mean_us=float(np.mean(stages["fetch"])), profile_trace=profile["trace"],
                    li_v2_launches=len(stages["li"]), serial_get_workers=2,
                    misses_per_call=counts, correctness="PASS")
    finally:
        try:
            capture.synchronize()
            stream.synchronize()
        except BaseException as error:
            NativeFetchSession.quarantine("Serial GET completion uncertain", error)
        if graph is not None:
            graph.reset()
        if resources is not None:
            resources.close(discard_result=not complete)
        if table is not None:
            runtime.release_access_table(table)
        runtime.shutdown()
