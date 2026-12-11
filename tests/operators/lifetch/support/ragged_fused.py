# SPDX-License-Identifier: Apache-2.0
"""Run ten independent ragged Q4 service launches in one NPU graph."""
import ctypes
import struct
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reporting import atomic_json
from workloads import BLOCK as PAGE, QUERIES, TOKEN_BYTES, TOPK

CALLS = 10
STATUS_WORDS = 32


def _produces_scores(length):
    # Match the *row* tile count in lifetchv2::OrderScoreRows. Select uses
    # each query's visible length later, after the row has been scheduled.
    return length > TOPK


def _upload(torch, device, array):
    return torch.from_numpy(np.ascontiguousarray(array)).to(device)


def _runtime(config, kvaf):
    get = kvaf.GetExecutionConfig('urma', 'aiv', 'direct')
    put = kvaf.PutExecutionConfig('urma', 'aiv')
    root = config.kvaf_root / 'build-npu/bin'
    runtime = kvaf.NpuRuntime(
        batch_get_token_bytes=TOKEN_BYTES, batch_get_tokens_per_block=PAGE,
        device_id=config.device, transport_mode='urma', default_get=get, default_put=put,
        get_resources=[(get, kvaf.ExecutionResources(
            cores=config.fetch_aiv_count, jettys=config.fetch_jettys_per_core,
            kernel_path=str(root / 'kvaf_execute_batch_get_kernels.o')))],
        put_resources=[(put, kvaf.ExecutionResources(
            cores=config.post_aiv_count, jettys=1,
            kernel_path=str(root / 'kvaf_execute_batch_put_kernels.o')))],
    )
    return runtime, get


def _launcher(library):
    bridge = ctypes.CDLL(str(Path(library).resolve()))
    if bridge.lifetch_v2_binding_words() != 32:
        raise ValueError('Ragged Q4 requires mainline 32-word LIFetchV2 bindings')
    launch = bridge.lifetch_v2_launch_model_fetch
    launch.argtypes = ([ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 8 +
                       [ctypes.c_void_p, ctypes.c_uint32])
    launch.restype = ctypes.c_int
    return launch


def _queue_heads(resources):
    workers = resources['worker_count'] * resources['jettys_per_core']
    # KVAF_AIV_BATCH_GET_QUEUE_STATE_BYTES and the leading fields in KvafBatchGetQueueState.
    snapshot = ctypes.create_string_buffer(workers * 64)
    copy = ctypes.CDLL('libascendcl.so').aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    code = copy(snapshot, len(snapshot), resources['device_queue_state'], len(snapshot), 2)
    if code:
        raise RuntimeError(f'Failed to read URMA SQ/CQ cursors ({code})')
    heads = [struct.unpack_from('<IIQQ', snapshot, lane * 64) for lane in range(workers)]
    if any(magic != 0x4B564151 or initialized != 1 for magic, initialized, _, _ in heads):
        raise AssertionError(f'Uninitialized URMA queue after warmup: {heads}')
    return [(sq, cq) for _, _, sq, cq in heads]


def _calibrate(config, torch, device):
    library = getattr(config, 'calibration_library', None)
    if library is None:
        import acl
        from kvip.runtime.build import build_libraries, kvaf_build_paths
        from workloads import ROOT
        cann, headers = kvaf_build_paths(config.kvaf_root / 'build-npu')
        library, = build_libraries(cache_dir=ROOT / 'build/lifetch', cann=cann,
                                   soc=acl.get_soc_name(), headers=headers)
    counter = ctypes.CDLL(str(Path(library).resolve())).kvip_counter_calibration
    counter.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    counter.restype = ctypes.c_uint32
    result = torch.empty(4, dtype=torch.int64, device=device)
    graph = torch.npu.NPUGraph()
    capture = torch.npu.Stream(device=device)
    stream = torch.npu.current_stream(device)
    try:
        with torch.npu.graph(graph, stream=capture):
            if counter(result.data_ptr(), capture.npu_stream):
                raise RuntimeError('System-counter calibration failed to launch')
        capture.synchronize()
        ratios = []
        for _ in range(3):
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record(stream)
            graph.replay()
            end.record(stream)
            end.synchronize()
            begin_tick, finish_tick = result[:2].cpu().tolist()
            elapsed = start.elapsed_time(end) * 1000
            if elapsed <= 0 or finish_tick - begin_tick < 20_000_000:
                raise RuntimeError('Invalid system-counter calibration result')
            ratios.append((finish_tick - begin_tick) / elapsed)
        return float(np.median(ratios))
    finally:
        graph.reset()


def _schedule_indices(rows, scheduled_owners):
    """Default to mainline packing; explicit schedules name owners in graph order."""
    if scheduled_owners is None:
        return sorted(range(len(rows)), key=lambda i: rows[i]['fully_resident'])
    indices = {r['owner']: i for i, r in enumerate(rows)}
    if (len(indices) != len(rows) or len(scheduled_owners) != len(rows)
            or set(indices) != set(scheduled_owners)):
        raise ValueError('Expected a permutation of all fixture owners')
    # Post looks up residency by original row, so resident and offloaded rows
    # may share a round when replaying the unmodified arrival order.
    return [indices[owner] for owner in scheduled_owners]


def _prepare(config, torch, device, rows, view):
    from ragged_common import kv_payload, score_inputs

    batch, history, resident = len(rows), config.history, config.resident
    # The graph row order only changes score/Post scheduling. Pages,
    # ABC, LRU, compact outputs and KV data remain in their original namespaces.
    order = _schedule_indices(rows, getattr(config, 'scheduled_owners', None))
    owners = np.asarray([r['owner'] for r in rows], dtype=np.int32)
    if sorted(owners.tolist()) != list(range(1, batch + 1)):
        raise ValueError('Expected one distinct fixture owner per cache partition')
    output_stride = resident + PAGE
    owner_count = int(owners.max()) + 1
    dq = lambda a: _upload(torch, device, a)
    s = SimpleNamespace(rows=rows, batch=batch, order=order, history=history, resident=resident,
                        output_stride=output_stride, owners=owners)
    s.query, s.key, s.weights, s.qscale, s.kscale, _, _, s.pages = score_inputs(torch, device, rows, history)
    s.qlength = dq(np.full(batch, QUERIES, dtype=np.int32))
    s.klength = dq(np.asarray([rows[i]['length'] for i in order], dtype=np.int32))
    s.visible = np.stack([rows[i]['query_ends'] for i in order]).astype(np.int32)
    s.query_ends = dq(s.visible)
    s.row_owners = dq(owners[order])
    sources = np.array(order, dtype=np.int32)
    s.sources = dq(np.r_[sources * QUERIES, sources | ((sources + 1) << 16)])
    s.model_rows = dq((sources[:, None] * QUERIES + np.arange(QUERIES, dtype=np.int32)).reshape(-1))
    s.entries = dq(np.array([-1 if r['fully_resident'] else 0 for r in rows], dtype=np.int32))
    s.bounds = dq(np.array([r['abc'] for r in rows], dtype=np.int32))
    pages_per_owner = output_stride // PAGE
    s.target_pages = (owners[:, None] - 1) * pages_per_owner + np.arange(pages_per_owner, dtype=np.int32)
    physical = view.addresses.cpu().numpy().reshape(-1).view(np.int64)
    valid = view.valid.cpu().numpy().reshape(-1)
    address = np.zeros((owner_count, history // PAGE), dtype=np.int64)
    s.forward = np.full((owner_count, history), -1, dtype=np.int16)
    s.inverse = np.full((owner_count, resident), -1, dtype=np.int32)
    width = max(len(r['lru_candidate_slots']) for r in rows)
    lru = np.zeros((batch, width), dtype=np.int32)
    bitmap = np.zeros((batch, (resident + 31) // 32), dtype=np.uint32)
    pristine = np.zeros((batch, output_stride, TOKEN_BYTES), dtype=np.uint8)
    s.refs = []
    # All weights are exactly 1/32. Summing 32 identical nonnegative dots yields
    # key4[token,q]. Mainline stores their sign-biased BF16 order keys in HBM.
    lookup = ((np.arange(128, dtype=np.float32).view(np.uint32) >> 16).astype(np.uint16) ^ np.uint16(0x8000))
    for i, r in enumerate(rows):
        owner, src = int(owners[i]), r['source_id']
        hot, cand, pids = r['hot_slot_to_token'], r['lru_candidate_slots'], r['page_table']
        if len(hot) != min(resident, r['length']) or not np.all(valid[pids]):
            raise ValueError(f'Invalid cache occupancy or DDR registration for owner {owner}')
        # Resident rows bypass the DDR path entirely, including address lookup.
        if not r['fully_resident']:
            if len(cand) != width:
                raise ValueError('Offloaded fixture has inconsistent LRU width')
            address[owner, :len(pids)] = physical[pids]
            lru[i] = cand
            np.bitwise_or.at(bitmap[i], cand // 32, np.left_shift(np.uint32(1), (cand % 32).astype(np.uint32)))
        s.forward[owner, hot] = np.arange(len(hot), dtype=np.int16)
        s.inverse[owner, :len(hot)] = hot
        initial = pristine[owner - 1]
        initial[:len(hot)] = kv_payload(src, hot)
        begin, end = r['abc']
        tail_ids = np.arange(begin, end, dtype=np.int32)
        initial[resident + tail_ids % PAGE] = kv_payload(src, tail_ids)
        union = np.unique(np.concatenate(r['expected_topk']))
        expected_scores = np.ascontiguousarray(lookup[r['key4']].T) if _produces_scores(r['length']) else None
        s.refs.append(SimpleNamespace(union=union, payload=kv_payload(src, union), scores=expected_scores))
    s.address = address
    s.address_dev, s.lru, s.bitmap = dq(address), dq(lru), dq(bitmap.view(np.int32))
    s.forward_dev, s.inverse_dev, s.pristine = dq(s.forward), dq(s.inverse), dq(pristine)
    return s


def _state(config, torch, device, s, arena, resources, index):
    from kvip.adapters.vllm.lifetch_v2 import FetchWorkspace

    batch, history, resident = s.batch, s.history, s.resident
    def empty(shape, dtype=torch.int32):
        return torch.empty(shape, dtype=dtype, device=device)
    def words(values):
        return torch.tensor(values, dtype=torch.int64, device=device)

    st = SimpleNamespace(index=index, output=arena[index], forward=torch.empty_like(s.forward_dev),
                         inverse=torch.empty_like(s.inverse_dev), scores=empty((batch, QUERIES, history), torch.int16),
                         ready=empty((batch, config.aic_count * 2, 16), torch.int64),
                         post_state=empty((batch, 29, STATUS_WORDS)), pending=empty((batch, history)),
                         tokens=empty((batch, QUERIES, TOPK)), dest=empty((batch, QUERIES, TOPK)),
                         slots=empty((batch, QUERIES, TOPK)), selected=empty((batch, QUERIES, TOPK)),
                         status=empty((batch, STATUS_WORDS)), compact_status=empty((batch,)),
                         misses=empty((batch, STATUS_WORDS)), trace=empty((batch, QUERIES, 16), torch.int64))
    # One registered KVAF buffer, ten disjoint physical cache partitions. Every
    # Jetty's HBM base stays equal to the registered base throughout the graph.
    st.target = _upload(torch, device, s.target_pages + index * batch * (s.output_stride // PAGE))
    st.fetch = FetchWorkspace(torch, batch, config.fetch_aiv_count, device)
    st.fetch_binding = st.fetch.bind(torch, resources, arena, config.fetch_inflight_total,
                                    config.fetch_pipeline_depth, config.fetch_submit_gap_ticks)
    st.owner_state = words([
        history | (1 << 31) | (resident << 32), s.address.shape[1] | (3 << 30) | (history << 32),
        s.model_rows.data_ptr(), st.selected.data_ptr(), st.slots.data_ptr(), 0, st.compact_status.data_ptr(),
        1, st.target.data_ptr(), s.entries.data_ptr(), st.target.stride(0), TOKEN_BYTES,
    ])
    fields = [None, s.key, None, None, s.kscale, s.qlength, s.klength, None, st.scores, st.ready,
              None, s.query_ends, st.forward, s.lru, st.pending, st.tokens, st.dest, None, st.status,
              st.misses, s.address_dev, st.inverse, None, None, st.post_state, None]
    st.binding = words([*(v.data_ptr() if v is not None else 0 for v in fields),
                        TOKEN_BYTES | (s.output_stride << 32), resident | (s.lru.shape[1] << 32),
                        s.bitmap.data_ptr(), s.row_owners.data_ptr(), s.bounds.data_ptr(), 1])
    return st


def _reset(st, s):
    st.forward.copy_(s.forward_dev)
    st.inverse.copy_(s.inverse_dev)
    st.output.copy_(s.pristine)
    for t in (st.status, st.misses, st.selected, st.slots, st.compact_status):
        t.fill_(-2)
    st.scores.zero_()
    st.trace.zero_()


def _assert_equal(actual, expected, message):
    if not np.array_equal(actual, expected):
        raise AssertionError(message)


def _counts(st, s):
    status = st.status[:, 0].cpu().numpy()
    compact = st.compact_status.cpu().numpy()
    if status.any() or compact.any():
        raise RuntimeError(f'LIFetchV2 call {st.index + 1} status {status.tolist()}, owner status {compact.tolist()}')
    packed_counts = st.misses[:, 0].cpu().numpy()
    counts = np.empty(s.batch, dtype=np.int32)
    counts[s.order] = packed_counts
    expected = [len(r['expected_unique_get']) for r in s.rows]
    _assert_equal(counts, expected, f'call {st.index+1} GET counts {counts.tolist()} differ from fixture {expected}')
    return counts.tolist()


def _verify_selection(row, expected_scores, actual_scores, selected, slots, prefix):
    for q, end in enumerate(row['query_ends']):
        ids = row['expected_topk'][q]
        _assert_equal(np.sort(selected[q, :len(ids)]), ids, f'{prefix} Q{q+1} TopK IDs')
        if (selected[q, len(ids):] != -1).any() or (slots[q, len(ids):] != -1).any():
            raise AssertionError(f'{prefix} Q{q+1} padding')
        if _produces_scores(row['length']):
            _assert_equal(actual_scores[q, :end], expected_scores[q, :end], f'{prefix} Q{q+1} visible scores')


def _verify(st, s):
    counts = _counts(st, s)
    select, slots = st.selected.cpu().numpy(), st.slots.cpu().numpy()
    scores = st.scores.cpu().numpy().view(np.uint16)
    forward, inverse = st.forward.cpu().numpy(), st.inverse.cpu().numpy()
    arena = st.output.cpu().numpy()
    tokens = st.tokens.cpu().numpy().reshape(s.batch, -1)
    dest = st.dest.cpu().numpy().reshape(s.batch, -1)
    expected_remote, expected_slots = [], []
    for packed, original in enumerate(s.order):
        row, ref = s.rows[original], s.refs[original]
        owner, count = int(s.owners[original]), counts[original]
        prefix = f'call {st.index+1}, row {original}, owner {owner}'
        sel = select[original]
        _verify_selection(row, ref.scores, scores[packed], sel, slots[original], prefix)
        fetched, assigned = tokens[packed, :count], dest[packed, :count]
        _assert_equal(np.sort(fetched), np.sort(row['expected_unique_get']), f'{prefix} actual GET IDs')
        cand = row['lru_candidate_slots']
        _assert_equal(np.sort(assigned), np.sort(cand[:count]), f'{prefix} LRU victims')
        fwd, inv = s.forward[owner].copy(), s.inverse[owner].copy()
        fwd[inv[assigned]] = -1
        fwd[fetched] = assigned
        inv[assigned] = fetched
        _assert_equal(forward[owner], fwd, f'{prefix} complete forward Index')
        _assert_equal(inverse[owner], inv, f'{prefix} complete reverse Index')
        # Resolve logical slots independently from captured output. All selected
        # KV records, including cache hits and the resident ring, are checked.
        target = fwd[ref.union].astype(np.int32)
        begin, end = row['abc']
        in_ring = (ref.union >= begin) & (ref.union < end)
        target[in_ring] = s.resident + ref.union[in_ring] % PAGE
        if (target < 0).any() or len(np.unique(target)) != len(target):
            raise AssertionError(f'{prefix} assigned duplicate or invalid slots')
        active = sel >= 0
        _assert_equal(slots[original][active], target[np.searchsorted(ref.union, sel[active])], f'{prefix} Q output slots')
        _assert_equal(arena[owner-1, target], ref.payload, f'{prefix} KV payload')
        expected_remote.append(s.address[owner, fetched // PAGE] + fetched.astype(np.int64) % PAGE * TOKEN_BYTES)
        expected_slots.append((st.index * s.batch + owner - 1) * s.output_stride + assigned)
    _assert_equal(forward[0], s.forward[0], 'unowned forward Index was modified')
    _assert_equal(inverse[0], s.inverse[0], 'unowned reverse Index was modified')
    # Match the real stripe plans consumed by Fetch to per-row reads/dests.
    # Queue delta and payload checks catch incomplete or skipped submissions.
    total = sum(counts)
    tail = int(st.fetch.tail[0].cpu().item()) & 0xffffffff
    if tail != (s.batch << 19) + total:
        raise AssertionError(f'call {st.index+1} incomplete published Fetch FIFO')
    lane_columns = (total + st.fetch.cores - 1) // st.fetch.cores
    actual_slots = st.fetch.slots[:, :lane_columns].cpu().numpy().T.reshape(-1)[:total]
    actual_remote = st.fetch.remote[:, :lane_columns].cpu().numpy().T.reshape(-1)[:total]
    wanted_slots, wanted_remote = np.concatenate(expected_slots), np.concatenate(expected_remote)
    a, b = np.argsort(actual_slots), np.argsort(wanted_slots)
    _assert_equal(actual_slots[a], wanted_slots[b], f'call {st.index+1} Fetch destination stripe plan')
    _assert_equal(actual_remote[a], wanted_remote[b], f'call {st.index+1} Fetch DDR stripe plan')
    return counts


def _stage_timeline(raw, visible, counts, batch_per_round, groups, clock_mhz):
    """Interpret only published score timestamps as LI work in this launch."""
    if not raw or len(raw) != len(visible) or len(raw) != len(counts) or not np.isfinite(clock_mhz) or clock_mhz <= 0:
        raise ValueError('Invalid ragged trace geometry or counter calibration')
    rows = []
    last_by_group = [None] * groups
    for idx, phases in enumerate(raw):
        if len(phases) != QUERIES or len(visible[idx]) != QUERIES or any(len(q) < 9 for q in phases):
            raise ValueError(f'Incomplete Q4 trace for packed row {idx}')
        group = idx % groups
        scored = _produces_scores(max(visible[idx]))
        for q in phases:
            ready, start, topk, lidu, post, cq, commit, begin, end = q[:9]
            if not 0 < start <= topk <= lidu <= post <= cq <= commit:
                raise ValueError(f'Out-of-order Post timestamps for packed row {idx}: {q[:9]}')
            if scored and not 0 < begin <= end == ready <= start:
                raise ValueError(f'Out-of-order score timestamps for packed row {idx}: {q[:9]}')
        # A zero-tile row's four Post lanes sample their own clocks at entry.
        # These samples identify neither a score producer nor a shared ready event.
        score_begin = min(q[7] for q in phases) if scored else None
        ready = max(q[8] for q in phases) if scored else None
        first_post = min(q[1] for q in phases)
        last_post = max(q[4] for q in phases)
        prior = last_by_group[group]
        if (scored and ready > first_post) or (prior is not None and prior > first_post):
            raise ValueError(f'Packed row {idx} started before its scores or Post group was ready')
        last_by_group[group] = last_post
        rows.append(dict(request=idx + 1, round=idx // batch_per_round + 1, service=group + 1,
                         visible=visible[idx], misses=counts[idx], score_skipped=not scored,
                         score_begin_ticks=score_begin, score_ready_ticks=ready,
                         first_post_start_ticks=first_post, last_post_done_ticks=last_post))
    score_starts = [r['score_begin_ticks'] for r in rows if not r['score_skipped']]
    score_ends = [r['score_ready_ticks'] for r in rows if not r['score_skipped']]
    first_score = min(score_starts, default=None)
    last_score = max(score_ends, default=None)
    # If the entire batch bypassed scoring, give the Post-only interval its own
    # explicit origin. There is no score-ready event in such a launch.
    first_post = min(r['first_post_start_ticks'] for r in rows)
    origin = first_score if first_score is not None else first_post
    finish = max(q[6] for phases in raw for q in phases)
    latest_post = max(q[4] for phases in raw for q in phases)
    latest_cq = max(q[5] for phases in raw for q in phases)
    if not origin <= latest_post <= latest_cq <= finish or (last_score is not None and last_score > finish):
        raise ValueError('Ragged score or Post trace extends beyond completion')
    rounds = []
    for first in range(0, len(rows), batch_per_round):
        scored_in_round = [r for r in rows[first:first+batch_per_round] if not r['score_skipped']]
        rounds.append(dict(scored_rows=len(scored_in_round),
                           score_begin_ticks=min((r['score_begin_ticks'] for r in scored_in_round), default=None),
                           score_ready_ticks=max((r['score_ready_ticks'] for r in scored_in_round), default=None)))
    return dict(unit='ticks', rows=rows, rounds=rounds, raw=raw,
                origin='first_li_score_begin' if score_starts else 'first_post_start_no_scores',
                origin_ticks=origin, all_scores_skipped=not score_starts, score_begin_ticks=first_score,
                all_scores_ready_ticks=last_score, post_receipts_joined_ticks=finish,
                LI_us=(last_score-first_score)/clock_mhz if score_starts else 0.0,
                tail_us=(finish-(last_score if score_starts else first_post))/clock_mhz)


def _diagnostics(states, s, config, clock_mhz, *, with_fetch_clocks):
    if with_fetch_clocks:
        from ragged_clocks import fetch_clocks
    details = []
    for st in states:
        counts = _counts(st, s)
        raw = st.trace.cpu().tolist()
        receipts = st.fetch.completion[:, :9].cpu().tolist()
        if any(stage != 5 or error for stage, error, *_ in receipts) or sum(x[2] for x in receipts) != sum(counts):
            raise AssertionError(f'call {st.index+1} invalid diagnostic URMA receipts {receipts}')
        timeline = _stage_timeline(raw, s.visible.tolist(), [counts[i] for i in s.order],
                                   config.batch_per_round, config.post_aiv_count // QUERIES, clock_mhz)
        timeline.update(reads_per_lane=[x[2] for x in receipts], reads_per_original_row=counts)
        if with_fetch_clocks:
            obs = fetch_clocks(raw, receipts, origin_ticks=timeline['origin_ticks'], origin_name=timeline['origin'])
            for name in ('first_get', 'last_cq', 'get_to_cq'):
                tick = obs[name + '_ticks']
                timeline[name + '_us'] = tick / clock_mhz if tick is not None else None
            timeline['fetch_clocks'] = obs
        details.append(timeline)
    return details


def _execute(config, rows, folder, *, diagnostic):
    import kvaf
    import torch
    import torch_npu  # noqa: F401 - register NPU device and graph APIs
    from ragged_common import register_pages

    rows, folder = list(rows), Path(folder)
    if (config.batch != len(rows) or config.aic_count != 32 or config.batch_per_round != 4 or
            config.fetch_aiv_count != 4 or config.post_aiv_count != 16 or config.measured_replays != 1):
        raise ValueError('Expected the declared ragged 32 AIC, Post 16, Fetch 4, four-row, one-replay geometry')
    torch.npu.set_device(config.device)
    device = torch.device(f'npu:{config.device}')
    stream = torch.npu.current_stream(device)
    library = config.diag_library if diagnostic else config.library
    launch = _launcher(library)
    runtime, get = _runtime(config, kvaf)
    table = lease = graph = None
    try:
        table, view = register_pages(torch, runtime, stream, device, rows, config.kvaf_server)
        s = _prepare(config, torch, device, rows, view)
        total = CALLS * s.batch * s.output_stride
        if total * TOKEN_BYTES > np.iinfo(np.uint32).max:
            raise ValueError('Packed physical cache exceeds the 32-bit Fetch destination range')
        output = torch.empty((total, TOKEN_BYTES), device=device, dtype=torch.uint8)
        arena = output.view(CALLS, s.batch, s.output_stride, TOKEN_BYTES)
        lease = runtime.begin_get_graph(get, output, 1, stream)
        resources = runtime.get_graph_urma_resources(lease)
        if (resources['worker_count'] != config.fetch_aiv_count or
                resources['jettys_per_core'] != config.fetch_jettys_per_core):
            raise ValueError('Unexpected number of Direct URMA workers or Jettys')
        states = [_state(config, torch, device, s, arena, resources, i) for i in range(CALLS)]
        def submit(st, on_stream):
            code = launch(on_stream.npu_stream, st.binding.data_ptr(), None, st.owner_state.data_ptr(),
                          s.query.data_ptr(), s.weights.data_ptr(), s.qscale.data_ptr(), s.pages.data_ptr(),
                          s.sources.data_ptr(), s.weights.reshape(-1, 32).stride(0), s.pages.stride(0), s.bounds.stride(0),
                          s.batch, config.batch_per_round, s.history, config.aic_count, config.post_aiv_count,
                          st.fetch_binding.data_ptr(), config.fetch_aiv_count)
            if code:
                raise RuntimeError(f'LIFetchV2 call {st.index+1} launch returned {code}')
        def reset_all():
            for st in states:
                _reset(st, s)
            stream.synchronize()
        def enable_trace():
            from v2_bench import POST_TRACE_WORD
            for st in states:
                st.binding[POST_TRACE_WORD] = st.trace.data_ptr()
        # Initialize each leased queue before any capture, then verify this first
        # real launch. The measured graph has a private cache for every call.
        _reset(states[0], s)
        submit(states[0], stream)
        stream.synchronize()
        _verify(states[0], s)
        if diagnostic:
            enable_trace()
        reset_all()
        graph = torch.npu.NPUGraph()
        capture = torch.npu.Stream(device=device)
        with torch.npu.graph(graph, stream=capture):
            for st in states:
                submit(st, capture)
        capture.synchronize()
        if not diagnostic:
            for _ in range(config.warmup):
                reset_all()
                graph.replay()
                stream.synchronize()
        reset_all()
        before = _queue_heads(resources)
        if not diagnostic:
            start, end = (torch.npu.Event(enable_timing=True) for _ in range(2))
            start.record(stream)
        graph.replay()
        if not diagnostic:
            end.record(stream)
        stream.synchronize()
        after = _queue_heads(resources)
        counts = [_verify(st, s) for st in states]
        sq_delta = [b[0] - a[0] for a, b in zip(before, after)]
        cq_delta = [b[1] - a[1] for a, b in zip(before, after)]
        if sum(sq_delta) != sum(map(sum, counts)) or any(n and c <= 0 for n, c in zip(sq_delta, cq_delta)):
            raise AssertionError(f'URMA queue deltas disagree with ten completed calls: SQ={sq_delta}, CQ={cq_delta}')
        result = dict(graph_calls=CALLS, checked_calls=CALLS, checked_rows=CALLS*s.batch,
                      checked_queries=CALLS*s.batch*QUERIES, correctness='PASS', misses_per_call=counts,
                      graph_row_to_fixture_row=s.order, graph_row_owners=s.owners[s.order].tolist(),
                      sq_read_delta_per_lane=sq_delta, cq_delta_per_lane=cq_delta,
                      selected_kv_record_bytes=TOKEN_BYTES)
        if not diagnostic:
            event_us = start.elapsed_time(end)*1000
            if not np.isfinite(event_us) or event_us <= 0:
                raise RuntimeError(f'Invalid measured NPU graph event: {event_us}')
            result.update(graph_mean_us=event_us / CALLS, graph_event_us=[event_us],
                          graph_samples_us=[event_us / CALLS], measured_replays=1)
            # Reuse the captured operator launches with fresh caches, enabling
            # their diagnostic output only after measuring the production graph.
            enable_trace()
            reset_all()
            graph.replay()
            stream.synchronize()
        clock_mhz = _calibrate(config, torch, device)
        details = _diagnostics(states, s, config, clock_mhz, with_fetch_clocks=diagnostic)
        summary = dict(counter_clock_mhz=clock_mhz, phase_diagnostic_calls=len(details),
                       LI_samples_us=[x['LI_us'] for x in details],
                       tail_samples_us=[x['tail_us'] for x in details])
        summary['LI_mean_us'] = float(np.mean(summary['LI_samples_us']))
        summary['tail_mean_us'] = float(np.mean(summary['tail_samples_us']))
        if diagnostic:
            for name in ('first_get_us', 'last_cq_us', 'get_to_cq_us'):
                samples = [x[name] for x in details]
                summary[name] = None if all(v is None for v in samples) else float(np.mean(samples))
                summary[name.removesuffix('_us') + '_samples_us'] = samples
        atomic_json(folder / ('fetch_clocks.json' if diagnostic else 'fused_stages.json'),
                    dict(graph_row_to_fixture_row=s.order, counter_clock_mhz=clock_mhz,
                         library=str(library), invocations=details))
        return {**result, **summary}
    finally:
        # No device allocations or Jettys may be unmapped while URMA is active.
        stream.synchronize()
        if graph is not None:
            graph.reset()
        if lease is not None:
            runtime.end_get_graph(lease, stream, discard_result=True)
        if table is not None:
            runtime.release_access_table(table)
        runtime.shutdown()


def run(config, rows, folder):
    return _execute(config, rows, folder, diagnostic=False)


def run_diagnostic(config, rows, folder):
    """Run only in a fresh process with the diagnostic GET/CQ marker library."""
    return _execute(config, rows, folder, diagnostic=True)
