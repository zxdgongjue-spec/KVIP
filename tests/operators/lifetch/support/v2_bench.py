# SPDX-License-Identifier: Apache-2.0
"""V2 synthetic cases for the unified LIFetch benchmark worker."""

import ctypes
import hashlib
import struct
import sys

import numpy as np
from functools import partial
from types import SimpleNamespace

from reporting import atomic_json, record_case_failure, timing_summary
from workloads import BLOCK as PAGE, QUERIES, ROOT, TOKEN_BYTES, TOPK
from workloads import ReplayPagePlan, ReplaySequence, configuration, validate_v2_geometry

HEADS = 32
DIM = 128
ENTITY_BYTES = 192
QUEUE_BYTES = 64
POST_TRACE_WORD = 23


class ReplayPayload:
    """Generate deterministic C8 payloads only for the requested logical IDs."""

    def __init__(self, torch, pages):
        self.torch = torch
        self.pages = pages

    def __getitem__(self, index):
        row, ids = index
        return self.torch.from_numpy(self.pages.token_payload(row, ids.numpy()))


def resolve_active_q_counts(batch, pattern):
    """Broadcast one active-Q count or validate one explicit count per request."""
    values = tuple(int(value) for value in (pattern or (QUERIES,)))
    if not values or any(value < 1 or value > QUERIES for value in values):
        raise ValueError("active-Q values must be in 1..4")
    if len(values) == 1:
        return np.full(batch, values[0], dtype=np.int32)
    if len(values) != batch:
        raise ValueError(f"active-Q vector has {len(values)} entries; expected one or batch={batch}")
    return np.asarray(values, dtype=np.int32)


def _tick_stats(values):
    if not values:
        return dict(samples=0)
    data = np.asarray(values, dtype=np.float64)
    return dict(samples=int(data.size), p50_ticks=float(np.percentile(data, 50)),
                p90_ticks=float(np.percentile(data, 90)), p99_ticks=float(np.percentile(data, 99)),
                max_ticks=int(data.max()))


def score_profile_summary(detail):
    """Aggregate measured AIC/AIV ScoreRange durations by active Q and S2 tiles."""
    groups = {}
    aic_by_request = {}
    aiv_by_request = {}
    for item in detail.get("score_aic_intervals", []):
        aic_by_request.setdefault(item["request"], []).append((item["ticks"], item["tile_count"]))
    for item in detail.get("score_producers", []):
        lane = item["aiv"] % 2
        aiv_by_request.setdefault((item["request"], lane), []).append(
            (item["published_at"] - item["start_at"], item["tile_count"]))
    for row in detail["rows"]:
        key = (row["active_q"], row["s2_tiles"])
        bucket = groups.setdefault(key, dict(
            requests=0, aic=[], aic_per_tile=[], aiv=[], aiv_per_tile=[],
            aiv_lane0=[], aiv_lane0_per_tile=[], aiv_lane1=[], aiv_lane1_per_tile=[]))
        bucket["requests"] += 1
        for ticks, tile_count in aic_by_request.get(row["request"], []):
            bucket["aic"].append(ticks)
            if tile_count:
                bucket["aic_per_tile"].append(ticks / tile_count)
        for lane in (0, 1):
            for ticks, tile_count in aiv_by_request.get((row["request"], lane), []):
                bucket["aiv"].append(ticks)
                bucket["aiv_lane" + str(lane)].append(ticks)
                if tile_count:
                    bucket["aiv_per_tile"].append(ticks / tile_count)
                    bucket["aiv_lane" + str(lane) + "_per_tile"].append(ticks / tile_count)
    return [
        dict(active_q=q, s2_tiles=tiles, requests=values["requests"],
             aic_score_range=_tick_stats(values["aic"]),
             aic_ticks_per_tile=_tick_stats(values["aic_per_tile"]),
             aiv_score_range=_tick_stats(values["aiv"]),
             aiv_ticks_per_tile=_tick_stats(values["aiv_per_tile"]),
             aiv_lane0_score_range=_tick_stats(values["aiv_lane0"]),
             aiv_lane0_ticks_per_tile=_tick_stats(values["aiv_lane0_per_tile"]),
             aiv_lane1_score_range=_tick_stats(values["aiv_lane1"]),
             aiv_lane1_ticks_per_tile=_tick_stats(values["aiv_lane1_per_tile"]))
        for (q, tiles), values in sorted(groups.items())
    ]


def v2_timeline(trace, visible, counts, batch_per_round, groups, *,
                aic_trace=None, active_q=None, key_lengths=None, history=None,
                total_aics=None, post_aiv_count=0):
    """Summarize one instrumented launch, preserving independent AIC/AIV clocks."""
    starts = [q[7] for row in trace for q in row]
    if aic_trace is not None:
        starts.extend(begin for row in aic_trace for values in row for begin in (values[0],) if begin)
    origin = min(starts)
    previous_post = [origin] * groups
    rows = []
    for index, queries in enumerate(trace):
        round_index, local = divmod(index, batch_per_round)
        group = local % groups
        for phase in queries:
            ready, start, topk, lidu, post, cq, commit, score_start, score_end = phase[:9]
            if not 0 < score_start <= score_end == ready <= start <= topk <= lidu <= post <= cq <= commit:
                raise ValueError(f"V2 request {index + 1} invalid diagnostic timestamps: {phase[:9]}")
        start = min(q[1] for q in queries)
        ready, topk, lidu, post = (max(q[i] for q in queries) for i in (0, 2, 3, 4))
        available = max(ready, previous_post[group])
        if available > start:
            raise ValueError(f"V2 request {index + 1} started before its score or service was ready")
        rows.append(dict(request=index + 1, round=round_index + 1, service=group + 1,
                         visible=visible[index], misses=counts[index],
                         li=ready - min(q[7] for q in queries), ready_at=ready - origin,
                         start_at=start - origin, queue=max(0, previous_post[group] - ready),
                         dispatch=start - available, topk=topk - start, lidu=lidu - topk,
                         post=post - lidu, published_at=post - origin))
        previous_post[group] = post
    rounds = []
    for offset in range(0, len(trace), batch_per_round):
        queries = [q for row in trace[offset:offset + batch_per_round] for q in row]
        rounds.append(dict(start_at=min(q[7] for q in queries) - origin,
                           ready_at=max(q[8] for q in queries) - origin))
    aic_intervals = []
    if aic_trace is not None:
        for row_index, cores in enumerate(aic_trace):
            round_index = row_index // batch_per_round
            score_cores = total_aics if round_index == 0 else total_aics - post_aiv_count // 2
            for core, values in enumerate(cores[:score_cores]):
                begin, end, tile_begin, tile_end = values
                if begin and end >= begin and tile_end >= tile_begin:
                    aic_intervals.append(dict(request=row_index + 1, core=core,
                                              start_at=begin - origin, end_at=end - origin,
                                              ticks=end - begin, tile_begin=tile_begin,
                                              tile_end=tile_end, tile_count=tile_end - tile_begin))
    if active_q is not None and key_lengths is not None:
        for index, row in enumerate(rows):
            q = int(active_q[index])
            key_length = min(int(key_lengths[index]), int(history))
            tiles = (key_length + PAGE - 1) // PAGE
            raw_m = q * 32
            cube_m = min(128, ((raw_m + 63) // 64) * 64)
            row.update(active_q=q, key_length=key_length, s2_tiles=tiles,
                       raw_m=q * 32, aic_mmad_m=cube_m,
                       aiv_query_rows=[(q + 1) // 2, q // 2])
            intervals = [item for item in aic_intervals if item["request"] == row["request"]]
            if intervals:
                row["aic_score_span_ticks"] = (
                    max(item["end_at"] for item in intervals) -
                    min(item["start_at"] for item in intervals))
    last_post = max(q[4] for row in trace for q in row)
    last_cq = max(q[5] for row in trace for q in row)
    last_commit = max(q[6] for row in trace for q in row)
    first_wqes = [q[13] for row in trace for q in row if q[13]]
    return dict(unit="ticks", origin_tick=origin, rows=rows, rounds=rounds,
                score_aic_intervals=aic_intervals, last_post=last_post - origin,
                cq_tail=last_cq - last_post, commit_tail=last_commit - last_cq,
                last_commit=last_commit - origin, raw=trace,
                first_wqe_to_last_cq=last_cq - min(first_wqes) if first_wqes else 0)


def write_v2_core_timeline(path, detail):
    """Draw individual score producers and the four-Q post service intervals."""
    rows = detail["rows"]
    producers = detail["score_producers"]
    core_count = detail["score_aics"]
    group_count = max(row["service"] for row in rows)
    width, left, track = 1420, 170, 1230
    end = detail["last_commit"]
    height = 117 + (core_count + group_count) * 27

    def x(tick):
        return left + tick * track / end

    def bar(start, finish, y, height, color, label, title):
        size = x(finish) - x(start)
        text = (f'<text x="{x(start) + 4:.2f}" y="{y + 10}" fill="white">{label}</text>'
                if size > 28 and label else "")
        return (f'<g><title>{title} · {start:,} → {finish:,} · {finish - start:,} ticks</title>'
                f'<rect x="{x(start):.2f}" y="{y}" width="{size:.2f}" height="{height}" '
                f'fill="{color}" rx="2"/>{text}</g>')

    chart = [f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="逐核设备时间线">']
    for tick in range(0, end + 1, 50_000):
        chart.append(f'<path d="M {x(tick):.2f} 32 V {height - 10}" stroke="#dce4ef"/>'
                     f'<text x="{x(tick):.2f}" y="23">{tick // 1000}K</text>')
    aic_intervals = detail.get("score_aic_intervals", [])
    for core in range(core_count):
        y = 42 + core * 27
        chart.append(f'<text x="10" y="{y + 14}">AIC {core:02d} / 2 AIV</text>')
        for task in aic_intervals:
            if task["core"] == core:
                chart.append(bar(task["start_at"], task["end_at"], y, 7, "#56616f",
                                 str(task["request"]),
                                 f'AIC {core} · 请求 #{task["request"]} · ScoreRange'))
        for task in producers:
            lane = task["aiv"]
            if lane // 2 != core:
                continue
            request = task["request"]
            chart.append(bar(task["start_at"], task["published_at"], y + 9 + 9 * (lane % 2),
                             7, "#255db0" if lane % 2 == 0 else "#287e76",
                             str(request), f'AIV {lane} · 请求 #{request} · ScoreRange'))
    for group in range(1, group_count + 1):
        y = 54 + (core_count + group - 1) * 27
        chart.append(f'<text x="10" y="{y + 12}">Post 组 {group}</text>')
        for row in rows:
            if row["service"] != group:
                continue
            cursor = row["start_at"]
            for key, color, label in (("topk", "#5946a8", "TopK + 写回"),
                                      ("lidu", "#057367", "LIDU"),
                                      ("post", "#9a5410", "校验 + WQE")):
                finish = cursor + row[key]
                chart.append(bar(cursor, finish, y, 14, color,
                                 str(row["request"]) if key == "topk" else "",
                                 f'请求 #{row["request"]} · {label}'))
                cursor = finish
    y = 54 + (core_count + group_count) * 27
    chart.append(f'<text x="10" y="{y + 12}">CQ / 状态收尾</text>')
    last_post = detail["last_post"]
    last_cq = last_post + detail["cq_tail"]
    if last_post < last_cq:
        chart.append(bar(last_post, last_cq, y, 14, "#376786", "等 CQ",
                         "最后一条 WQE 发布到最后一个 CQ 完成"))
    if last_cq < end:
        chart.append(bar(last_cq, end, y, 14, "#505e71", "提交",
                         "最后一个 CQ 完成到最后一次状态发布"))
    chart.append("</svg>")
    path.write_text(
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>LIFetchV2 逐核时间线</title>'
        '<style>body{font:15px system-ui;color:#192b42;margin:24px}section{overflow:auto}'
        'svg{min-width:1100px;width:100%;font:11px system-ui}g:hover rect{opacity:.7}</style>'
        '<h1>LIFetchV2 逐核时间线</h1>'
        '<p>横轴为设备 ticks，编号为请求。每个 AIC 行显示 AIC ScoreRange 区间及其两个配套 AIV 的实测区间。'
        'AIC/AIV 区间均包含各自 ScoreRange 内部的跨核同步等待；跨引擎绝对偏移尚未验证，不可据此推断重叠。'
        '悬停查看精确时间。</p>'
        '<p>Post 三段依次为 TopK + 写回、LIDU、校验 + WQE。'
        'Post 使用四个 Q 的阶段汇总。各核在校验通过后提交映射，末尾单独标出 CQ 和状态收尾。</p>'
        '<section>' + "".join(chart) + '</section></html>', encoding="utf-8")


def captured_residency(inputs):
    g = inputs.geometry
    rows = []
    for row in range(g["batch"]):
        hot = inputs.captured_layout[row, :g["resident"]][inputs.captured_hot_valid[row] != 0]
        start, end = inputs.tail_bounds[row]
        rows.append(np.unique(np.concatenate((hot, np.arange(start, end, dtype=np.int32)))))
    return rows


def measure_v2_case(config, publish_v2, *, replay=None, replay_pages=None, stateful=False,
                    diagnostic_folder=None):
    import kvaf
    import torch
    import torch_npu
    from execution import gather_access_table, upload_kv_pages
    from performance import replay_graph_samples

    torch.npu.set_device(config.device)
    if replay is None:
        torch.manual_seed(config.seed)
    device = torch.device(f"npu:{config.device}")
    stream = torch.npu.current_stream(device)
    batch, history, size = config.batch, config.history, config.batch_per_round
    lanes = config.post_aiv_count
    round_size = min(batch, size)
    groups = lanes // QUERIES
    resident = config.resident
    pages = history // PAGE
    block_bytes = PAGE * TOKEN_BYTES
    page_count = pages if replay is None else replay_pages.page_count

    launch = ctypes.CDLL(str(config.library.resolve())).lifetch_v2_launch
    launch.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint32] * 5
    launch.restype = ctypes.c_int
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int

    get = kvaf.GetExecutionConfig("urma", "aiv", "direct")
    put = kvaf.PutExecutionConfig("urma", "aiv")
    binary_root = config.kvaf_root / "build-npu" / "bin"

    def create_runtime():
        return kvaf.NpuRuntime(
            batch_get_token_bytes=TOKEN_BYTES, batch_get_tokens_per_block=PAGE,
            device_id=config.device, transport_mode="urma", default_get=get, default_put=put,
            get_resources=[(get, kvaf.ExecutionResources(
                cores=lanes, jettys=1, kernel_path=str(binary_root / "kvaf_execute_batch_get_kernels.o")))],
            put_resources=[(put, kvaf.ExecutionResources(
                cores=lanes, jettys=1, kernel_path=str(binary_root / "kvaf_execute_batch_put_kernels.o")))],
        )

    def upload_pages(runtime):
        runtime.link_to(config.kvaf_server)
        runtime.initialize((page_count + 2) * block_bytes, block_bytes)
        def source_batch(keys):
            if replay is None:
                return source, [key * block_bytes for key in keys]
            data = torch.from_numpy(replay_pages.page_payload(keys)).to(device)
            return data, [i * block_bytes for i in range(len(keys))]

        upload_kv_pages(runtime, stream, page_count, block_bytes, source_batch)
        return runtime.prepare_access_table(list(range(page_count)))

    def request_table(runtime, table):
        view = runtime.access_table_view(table, device="npu")
        valid = None
        if replay is not None:
            published = replay.logical_address_valid[:, ::PAGE].reshape(-1)
            valid = torch.from_numpy(published).to(device=device, dtype=view.valid.dtype)
        return gather_access_table(view, page_ids, valid=valid)

    runtime = create_runtime()
    if not callable(getattr(runtime, "get_graph_urma_resources", None)):
        raise RuntimeError("Use the KVAF build with KVIP's URMA graph-resource binding")
    lease = table = graph = None
    cleanup_safe = True
    try:
        if replay is None:
            raw_payload = torch.randint(0, 256, (history, TOKEN_BYTES), dtype=torch.uint8)
            source = raw_payload.to(device)
            payload = raw_payload.unsqueeze(0).expand(batch, -1, -1)
            page_ids = torch.arange(pages, device=device).expand(batch, pages)
        else:
            payload = ReplayPayload(torch, replay_pages)
            page_ids = torch.from_numpy(replay_pages.page_indices.astype(np.int64)).to(device)
        table = upload_pages(runtime)
        expanded = request_table(runtime, table)
        offsets = torch.arange(PAGE, dtype=torch.int64, device=device) * TOKEN_BYTES
        page_addresses = expanded.addresses.to(torch.int64).reshape(-1, 1) + offsets
        addresses = page_addresses.masked_fill(expanded.valid.reshape(-1, 1) == 0, 0).reshape(batch, history)
        output = torch.zeros((batch * resident, TOKEN_BYTES), dtype=torch.uint8, device=device)
        lease = runtime.begin_get_graph(get, output, 1, stream)
        resources = runtime.get_graph_urma_resources(lease)
        if resources["worker_count"] != lanes or resources["jettys_per_core"] != 1:
            raise RuntimeError("V2 requires one exclusive Jetty per post AIV")

        def words(values):
            return torch.tensor(values, dtype=torch.int64, device=device)

        def scratch(shape, fill=-1):
            return torch.full(shape, fill, dtype=torch.int32, device=device)

        entities = resources["device_channel_entity"]
        queues = resources["device_queue_state"]
        snapshot = ctypes.create_string_buffer(lanes * ENTITY_BYTES)
        code = copy(snapshot, len(snapshot), entities, len(snapshot), 2)
        if code:
            raise RuntimeError(f"KVAF entity read failed ({code})")
        jetty_fields, template_bytes = [], bytearray()
        for lane in range(lanes):
            entity = struct.unpack_from("<24Q", snapshot, lane * ENTITY_BYTES)
            delta = entity[17] - entity[1] if entity[17] else 0
            entity_address = entities + lane * ENTITY_BYTES
            queue_address = queues + lane * QUEUE_BYTES
            jetty_fields.extend([entity_address, queue_address])
            fields = struct.unpack_from("<48I", snapshot, lane * ENTITY_BYTES)
            template = bytearray(128)
            struct.pack_into("<9I", template, 4, 6 << 8,
                             (fields[20] & 0xffffff) | 0x1000000, fields[6] & 0xfffff,
                             *fields[22:26], fields[7], 0)
            struct.pack_into("<QIIQ", template, 40, delta & ((1 << 64) - 1),
                             TOKEN_BYTES, fields[12], entity[4])
            struct.pack_into("<I", template, 68, fields[19])
            struct.pack_into("<Q", template, 96, entity[7])
            template_bytes.extend(template)
        jettys = words(jetty_fields)
        templates = torch.frombuffer(template_bytes, dtype=torch.int32).to(device)

        def fp8(*shape):
            raw = torch.rand(shape).to(torch.float8_e4m3fn).view(torch.uint8)
            return raw.to(device).view(torch.float8_e4m3fn)

        if replay is None:
            active_q_counts = resolve_active_q_counts(
                batch, getattr(config, "active_q", (QUERIES,)))
            qlength = torch.from_numpy(active_q_counts).to(device=device, dtype=torch.int32)
        else:
            active_q_counts = np.full(batch, QUERIES, dtype=np.int32)
            qlength = scratch((batch,), QUERIES)
        query_ends = None
        sparse_mode = 0
        if replay is None:
            query = fp8(batch, QUERIES, HEADS, DIM)
            key = fp8(pages, PAGE, 1, DIM)
            weights = torch.ones((batch, QUERIES, HEADS), dtype=torch.bfloat16, device=device)
            qscale = torch.ones(weights.shape, dtype=torch.float32, device=device)
            kscale = torch.ones((pages, PAGE, 1), dtype=torch.float32, device=device)
            klength = scratch((batch,), history)
            page_table = torch.arange(pages, dtype=torch.int32, device=device).expand(batch, pages).contiguous()
            visible = np.zeros((batch, QUERIES), dtype=np.int32)
            for row, active_q in enumerate(active_q_counts):
                visible[row, :int(active_q)] = history
        else:
            def upload(array):
                return torch.from_numpy(np.ascontiguousarray(array)).to(device)

            query = upload(replay.query).view(torch.float8_e4m3fn)
            key = upload(replay.logical_keys).view(torch.float8_e4m3fn).reshape(-1, PAGE, 1, DIM)
            weights = upload(replay.weights.view(np.int16)).view(torch.bfloat16)
            qscale = upload(replay.query_scale)
            kscale = upload(replay.logical_scales).reshape(-1, PAGE, 1)
            visible = replay.query_ends
            lengths = visible[:, -1:]
            if np.array_equal(visible, lengths + np.arange(1 - QUERIES, 1)):
                sparse_mode = 3
            elif not np.all(visible == lengths):
                raise ValueError("Captured Q4 bounds must be equal or consecutive for the serial native LI reference")
            if np.any(visible < TOPK) or np.any(visible > history):
                raise ValueError("Captured Q4 visibility is outside the comparison geometry")
            query_ends = upload(visible.astype(np.int32))
            klength = upload(lengths.reshape(-1).astype(np.int32))
            page_table = torch.arange(batch * pages, dtype=torch.int32, device=device).reshape(batch, pages)
        scores = torch.empty((batch, QUERIES, history), dtype=torch.int16, device=device)
        # Preserve the original one-cache-line Ready ABI. AIC diagnostics
        # use a separate sidecar allocated only for an instrumented replay.
        ready = torch.empty((batch, 2 * config.aic_count, 16),
                            dtype=torch.int64, device=device)
        score_trace = (torch.zeros((batch, config.aic_count, 16),
                                   dtype=torch.int64, device=device)
                       if diagnostic_folder is not None else None)
        post_state = scratch((batch, 29, 32))
        selected = scratch((batch, QUERIES, TOPK))
        mapping = scratch((batch, history))
        max_seeded_slots = 0
        pending = scratch((batch, history))
        tokens = scratch((batch, QUERIES, TOPK))
        destinations = scratch(tokens.shape)
        slots = scratch(selected.shape)
        status = scratch((batch, 32))
        misses = scratch(status.shape)
        inverse = scratch((batch, resident))

        initial_map = torch.full((batch, history), -1, dtype=torch.int32)
        initial_inverse = torch.full((batch, resident), -1, dtype=torch.int32)
        if replay is not None:
            seed_ids = [torch.from_numpy(ids.astype(np.int64)) for ids in captured_residency(replay)]
        elif config.miss_percent < 100:
            seed_ids = []
            native = torch_npu.npu_quant_lightning_indexer(
                query=query, key=key, weights=weights,
                query_dequant_scale=qscale, key_dequant_scale=kscale,
                actual_seq_lengths_query=qlength, actual_seq_lengths_key=klength,
                block_table=page_table, query_quant_mode=0, key_quant_mode=0,
                layout_query="BSND", layout_key="PA_BSND", sparse_count=TOPK, sparse_mode=0,
            )
            native = native[0] if isinstance(native, (list, tuple)) else native
            native = native.cpu().reshape(batch, QUERIES, TOPK)
            for row in range(batch):
                ids = native[row][native[row] >= 0].unique()
                if ids.numel() and ids.max().item() >= history:
                    raise RuntimeError(f"Native LI returned out-of-range IDs for row {row}")
                count = min(resident, round(ids.numel() * (1 - config.miss_percent / 100)))
                seed_ids.append(ids[:count].long())
        else:
            seed_ids = []
        for row, ids in enumerate(seed_ids):
            count = ids.numel()
            initial_map[row, ids] = torch.arange(count, dtype=torch.int32)
            initial_inverse[row, :count] = ids.to(torch.int32)
            max_seeded_slots = max(max_seeded_slots, count)
            output[row * resident:row * resident + count].copy_(payload[row, ids].to(device))
        # All rows seed a prefix of slots. Give the V1 packer the free
        # suffix directly, with no holes and no occupied slots.
        lru_count = resident - max_seeded_slots
        lru = torch.arange(max_seeded_slots, resident, dtype=torch.int32).repeat(batch, 1).to(device)
        initial_map_device = initial_map.to(device)
        initial_inverse_device = initial_inverse.to(device)

        inputs = (query, key, weights, qscale, kscale, qlength, klength, page_table, scores, ready, selected)
        work = (mapping, lru, pending, tokens, destinations, slots, status, misses, addresses, inverse, jettys)
        binding = words([*(tensor.data_ptr() for tensor in inputs), query_ends.data_ptr() if query_ends is not None else 0,
                         *(tensor.data_ptr() for tensor in work),
                         0,
                         post_state.data_ptr(), templates.data_ptr(),
                         TOKEN_BYTES | (resident << 32), resident | (lru_count << 32),
                         score_trace.data_ptr() if score_trace is not None else 0])

        def submit(on_stream):
            code = launch(on_stream.npu_stream, binding.data_ptr(),
                          batch, size, history, config.aic_count, lanes)
            if code:
                raise RuntimeError(f"LIFetchV2 launch failed ({code})")

        def reset():
            mapping.copy_(initial_map_device)
            inverse.copy_(initial_inverse_device)

        def check_status(phase):
            counts = misses[:, 0].cpu().tolist()
            states = status[:, 0].cpu().tolist()
            if any(states):
                lanes_state = post_state[:, :QUERIES, 1:4].cpu().tolist()
                queue_snapshot = ctypes.create_string_buffer(lanes * QUEUE_BYTES)
                queue_read = copy(queue_snapshot, len(queue_snapshot), queues, len(queue_snapshot), 2)
                details = []
                for row, value in enumerate(states):
                    if not value:
                        continue
                    _, local = divmod(row, round_size)
                    group = local % groups
                    for q, (error, count, cq_error) in enumerate(lanes_state[row]):
                        if error or (count and cq_error):
                            jetty = group * QUERIES + q
                            queue_state = {} if queue_read else dict(zip(
                                ("sq_producer", "cq_consumer", "completed", "last_error", "poisoned"),
                                struct.unpack_from("<5Q", queue_snapshot, jetty * QUEUE_BYTES + 8),
                            ))
                            details.append(dict(request=row + 1, q=q + 1, jetty=jetty,
                                                post_error=error, posted=count,
                                                cq_error=cq_error, queue=queue_state))
                print(f"LIFetchV2 {phase} failure. All failed lanes: {details}")
                raise RuntimeError(f"LIFetchV2 {phase} row status={states}, misses={counts}")
            return counts

        with config.library.open("rb") as library:
            digest = hashlib.file_digest(library, "sha256").hexdigest()
        print(f"Running LIFetchV2, library={config.library.resolve()}, sha256={digest}, "
              f"BS={batch}, score AICs={config.aic_count - lanes // 2}, post AIVs={lanes}")
        reset()
        submit(stream)
        stream.synchronize()
        check_status("first warmup")
        capture = torch.npu.Stream(device=device)
        graph = torch.npu.NPUGraph()
        reset()
        stream.synchronize()
        with torch.npu.graph(graph, stream=capture):
            submit(capture)
        capture.synchronize()
        for _ in range(config.warmup):
            reset()
            graph.replay()
            stream.synchronize()

        times = replay_graph_samples(torch, graph, stream, reset, config.iterations)

        counts = check_status("measured replay")
        if stateful:
            graph.replay()
            stream.synchronize()
            if any(check_status("retained-cache replay")):
                raise AssertionError("V2 fetched tokens again after committing the first replay")
        # Keep the device allocation alive for the additional diagnostic replay.
        selected_device = selected
        selected = selected.cpu()
        slots = slots.cpu()
        output = output.cpu().reshape(batch, resident, TOKEN_BYTES)
        final_map = mapping.cpu()
        final_inverse = inverse.cpu()
        # LIv2 writes sortable unsigned keys. Compare score multisets to accept
        # any token at a tied cutoff while rejecting duplicate or lower ranks.
        sortable_scores = scores.cpu().to(torch.int32).bitwise_and(0xffff)
        for row in range(batch):
            active = selected[row] >= 0
            token = selected[row][active].long()
            if not torch.all((selected[row] == -1) | ((selected[row] >= 0) & (selected[row] < history))):
                raise AssertionError(f"row {row} contains an invalid token ID")
            for query_index, ids in enumerate(selected[row]):
                ids = ids[ids >= 0].long()
                if visible[row, query_index] == 0:
                    if ids.numel():
                        raise AssertionError(f"row {row}, inactive Q{query_index + 1} produced TopK IDs")
                    continue
                expected = sortable_scores[row, query_index, :visible[row, query_index]].topk(TOPK).values
                actual = sortable_scores[row, query_index][ids].sort(descending=True).values
                if (ids.unique().numel() != expected.numel() or bool((ids >= visible[row, query_index]).any())
                        or not torch.equal(expected, actual)):
                    raise AssertionError(f"row {row}, Q{query_index + 1} did not select the top scores")
            slot = slots[row][active].long()
            if not torch.all(slots[row][~active] == -1):
                raise AssertionError(f"row {row} contains a slot for a padded TopK entry")
            if (token.numel() != int(active_q_counts[row]) * min(history, TOPK) or not torch.all(token < history)
                    or not torch.all((slot >= 0) & (slot < resident))
                    or counts[row] != token[initial_map[row][token] < 0].unique().numel()
                    or not torch.equal(output[row][slot], payload[row, token])
                    or not torch.equal(final_map[row][token].long(), slot)):
                raise AssertionError(f"row {row} failed TopK bounds, deduplication or fetched KV check")
            unique_tokens = token.unique()
            assigned = final_map[row][unique_tokens].long()
            prior_slots = initial_map[row][unique_tokens]
            hits = prior_slots >= 0
            if assigned.unique().numel() != unique_tokens.numel() or not torch.equal(
                    assigned[hits], prior_slots[hits].long()):
                raise AssertionError(f"row {row} reassigned a hit or assigned one slot to multiple tokens")
            expected_map = initial_map[row].clone()
            expected_inverse = initial_inverse[row].clone()
            victims = expected_inverse[assigned[~hits]]
            expected_map[victims[victims >= 0].long()] = -1
            expected_map[unique_tokens] = assigned.to(torch.int32)
            expected_inverse[assigned] = unique_tokens.to(torch.int32)
            if not torch.equal(final_map[row], expected_map) or not torch.equal(final_inverse[row], expected_inverse):
                raise AssertionError(f"row {row} committed inconsistent token and slot maps")
        fused = timing_summary(times)
        publish_v2(fused, counts)
        graph.reset()
        graph = None
        if diagnostic_folder is not None:
            trace = torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device)
            # The measured graph has been destroyed. Enable trace only for this extra replay.
            binding[POST_TRACE_WORD] = trace.data_ptr()
            reset()
            submit(stream)
            stream.synchronize()
            trace_counts = check_status("diagnostic replay")

            # Q1/Q2/Q3 skip the native LIDU/Fetch serial fixture, but still
            # compare the V2 TopK score multiset with native QLI indices.
            native_reference = torch_npu.npu_quant_lightning_indexer(
                query=query, key=key, weights=weights,
                query_dequant_scale=qscale, key_dequant_scale=kscale,
                actual_seq_lengths_query=qlength, actual_seq_lengths_key=klength,
                block_table=page_table, query_quant_mode=0, key_quant_mode=0,
                layout_query="BSND", layout_key="PA_BSND", sparse_count=TOPK, sparse_mode=0,
            )
            native_reference = (native_reference[0]
                                if isinstance(native_reference, (list, tuple))
                                else native_reference)
            native_reference = native_reference.cpu().reshape(batch, QUERIES, TOPK).long()
            diagnostic_selected = selected_device.cpu().reshape(batch, QUERIES, TOPK).long()
            diagnostic_scores = scores.cpu().to(torch.int32).bitwise_and(0xffff)
            for row, active_q in enumerate(active_q_counts):
                for query_index in range(int(active_q)):
                    expected_values = diagnostic_scores[row, query_index, :visible[row, query_index]].topk(TOPK).values
                    for label, result in (("V2", diagnostic_selected[row, query_index]),
                                          ("native QLI", native_reference[row, query_index])):
                        ids = result[result >= 0]
                        if (ids.numel() != TOPK or ids.unique().numel() != TOPK
                                or bool((ids >= visible[row, query_index]).any())):
                            raise AssertionError(
                                f"diagnostic {label} Q{query_index + 1} has invalid TopK IDs for row {row}")
                        values = diagnostic_scores[row, query_index, ids].sort(descending=True).values
                        if not torch.equal(values, expected_values):
                            raise AssertionError(
                                f"diagnostic {label} Q{query_index + 1} TopK score multiset mismatch for row {row}")
                for query_index in range(int(active_q), QUERIES):
                    ids = diagnostic_selected[row, query_index]
                    if bool((ids >= 0).any()):
                        raise AssertionError(
                            f"diagnostic inactive Q{query_index + 1} produced TopK IDs for row {row}")

            if score_trace is None:
                raise RuntimeError("AIC score trace buffer is required for V2 diagnostics")
            aic_trace = score_trace[:, :, :4].cpu().tolist()
            detail = v2_timeline(
                trace.cpu().tolist(), visible.tolist(), trace_counts, size, groups,
                aic_trace=aic_trace, active_q=active_q_counts.tolist(),
                key_lengths=klength.cpu().tolist(), history=history,
                total_aics=config.aic_count, post_aiv_count=lanes)
            detail["native_qli_topk_parity"] = "PASS"
            detail["clock_alignment_verified"] = False
            detail["clock_alignment_note"] = (
                "AIC/AIV interval durations are retained separately; cross-engine absolute offsets "
                "in the HTML timeline are provisional until GetSystemCycle epoch/frequency alignment is verified."
            )
            # Read the same replay as the post timeline, before reset replaces the flags.
            origin = detail["origin_tick"]
            flags = ready[:, :, :5].cpu().tolist()
            detail["score_aics"] = config.aic_count
            detail["score_producers"] = [
                dict(request=row + 1, aiv=lane, aic_core=lane // 2, aiv_lane=lane % 2,
                     start_at=begin - origin, published_at=end - origin,
                     tile_begin=tile_begin, tile_end=tile_end, tile_count=tile_end - tile_begin)
                for row, values in enumerate(flags)
                for lane, (published, begin, end, tile_begin, tile_end) in enumerate(values)
                if published and origin <= begin <= end and tile_end >= tile_begin
            ]
            detail["score_profile_summary"] = score_profile_summary(detail)
            if config.level == 3:
                # Only the leader posts WQEs. Save counters from this replay.
                post_breakdown = post_state[:, 0, 4:6].cpu().tolist()
                for row, (load, submit_ticks) in zip(detail["rows"], post_breakdown):
                    row.update(descriptor_load_ticks=load, wqe_submit_ticks=submit_ticks)
            timeline = diagnostic_folder / "v2_core_timeline.html"
            write_v2_core_timeline(timeline, detail)
            print(f"V2 per-core timeline: {timeline}", flush=True)
            if config.level == 3:
                trace[:, :, 15].fill_(1)
                reset()
                submit(stream)
                stream.synchronize()
                check_status("TopK diagnostic replay")
                detail["topk_detail_ticks"] = [
                    [q[9:13] for q in row] for row in trace.cpu().tolist()
                ]
            atomic_json(diagnostic_folder / "v2_timeline.json", detail)
        runtime.end_get_graph(lease, stream, discard_result=True)
        lease = None
        runtime.release_access_table(table)
        table = None
        runtime.shutdown()
        runtime = None
        if getattr(config, "skip_serial_reference", False):
            return None, counts
        runtime = create_runtime()
        table = upload_pages(runtime)
        expanded = request_table(runtime, table)
        serial = serial_benchmark(
            config, torch, torch_npu, runtime, expanded, device, payload,
            (query, key, weights, qscale, kscale, qlength, klength, page_table),
            initial_map_device, initial_inverse_device, max_seeded_slots, resident, sparse_mode,
            diagnostic_folder=diagnostic_folder,
        )
        return serial["timing"], serial["counts"]
    except BaseException:
        # Preserve the original device failure if synchronization also fails
        # during teardown. Leave outstanding device state to process exit.
        try:
            stream.synchronize()
        except Exception:
            print("Device synchronization failed during cleanup; preserving the original error", file=sys.stderr)
            cleanup_safe = False
        raise
    finally:
        if cleanup_safe:
            stream.synchronize()
            if graph is not None:
                graph.reset()
            if lease is not None:
                runtime.end_get_graph(lease, stream, discard_result=True)
            if table is not None:
                runtime.release_access_table(table)
            if runtime is not None:
                runtime.shutdown()


def serial_benchmark(config, torch, torch_npu, runtime, expanded, device, payload,
                     inputs, initial_map, initial_inverse, seeded, resident, sparse_mode, *, diagnostic_folder=None):
    from execution import (
        NativeMtp, Registration, capture_native_get, native_li, native_mtp_fixture,
        prepare_native_bitmap, seed_native_bitmap,
    )
    from kvip.cache.lru import SlotLRU
    from performance import measure_graph, profile_graph_batch

    Registration.require_a5_dsa_registration(("lidu_fused_batch_get_prepare_mtp_out",))
    fixture = native_mtp_fixture(torch, device, inputs, sparse_mode)
    # Native LIDU indexes request-major logical pages. Every request in this
    # fixture references the same registered physical pages as V2.
    pages = config.history // PAGE
    session = SimpleNamespace(runtime=runtime, device_table=expanded, batch_get_attempted=False,
                              cpu_payload=payload)
    owner = SimpleNamespace(batch=config.batch, resident_budget=resident,
                            cache_map=initial_map, lease=None, session=session)
    native = NativeMtp(torch, device, owner, fixture, source_tokens=config.history,
                       padded_tokens=config.history)
    native.reverse_initial.copy_(initial_inverse)
    prepare_native_bitmap(torch, native)
    policy = SlotLRU()
    policy.resize(resident, resident)
    policy.commit(torch.arange(seeded, dtype=torch.int32).numpy())
    preferred = torch.as_tensor(policy.slots[0], device=device)
    for row in range(config.batch):
        native.preferred[row].copy_(preferred)
        seed_native_bitmap(torch, native, row, policy.bitmap[0])

    selected = None
    counts = None
    initial_cpu = initial_map.cpu()

    def call():
        nonlocal selected
        selected = native_li(torch_npu, fixture)
        native.launch(selected)

    def describe_mismatch(row, ids, slots, actual, expected):
        total = int(native.total.cpu().item())
        destinations = native.outputs[:total].cpu()
        indices = native.indices[:total].cpu()
        offsets = native.offsets[:total].cpu()
        mismatched = (actual != expected).any(dim=1).nonzero().flatten().tolist()
        positions = {int(ids[i]): i for i in mismatched}
        details = []
        for token in sorted(positions)[:4]:
            i = positions[token]
            slot = int(slots[i])
            matches = (destinations == row * resident + slot).nonzero().flatten()
            details.append(dict(token=token, slot=slot, initial_slot=int(initial_cpu[row, token]),
                                expected_source=(row * pages + token // PAGE, token % PAGE * TOKEN_BYTES),
                                descriptors=[(int(indices[j]), int(offsets[j])) for j in matches[:4]],
                                actual_first_bytes=actual[i, :8].tolist(),
                                expected_first_bytes=expected[i, :8].tolist()))
        return f"; total={total}; first mismatches={details}"

    def validate():
        nonlocal counts
        counts = native.verify(selected, describe_mismatch=describe_mismatch)[:-1]
        rows = selected.cpu().reshape(config.batch, -1).long()
        demand = [ids[initial_cpu[row, ids] < 0].unique().numel() for row, ids in enumerate(rows)]
        if counts != demand:
            raise AssertionError(f"serial miss counts {counts} != unique demand {demand}")

    def diagnose(graph, reset, verify):
        reset()
        torch.npu.current_stream().synchronize()
        folder = diagnostic_folder / "serial"
        try:
            profile_graph_batch(torch, graph, calls=1, folder=folder, serial=True)
        except ValueError as error:
            atomic_json(folder / "profile_error.json", dict(error=str(error)))
        verify()

    result = measure_graph(torch, call, native.reset, validate, warmup=config.warmup,
                           iterations=config.iterations, validate_each=False,
                           capture_scope=partial(capture_native_get, runtime),
                           diagnose=diagnose if diagnostic_folder is not None else None)
    if result["correctness"] != "PASS":
        raise AssertionError(f"serial correctness failed: {result['failures']}")
    return dict(timing=result["timing"], counts=counts)


def run_v2_bench(config, directory):
    import acl
    import torch

    from execution import progress
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from kvip.runtime.device import query_device_resources

    torch.npu.set_device(config.device)
    cann, _ = kvaf_build_paths(config.kvaf_root / "build-npu")
    aics = query_device_resources(cann, config.device)["effective_aic"]
    if config.post_aiv_count >= 2 * aics:
        raise ValueError(f"lifetchv2 needs score AICs after reserving {config.post_aiv_count} post AIVs; device has {aics} AICs")
    (library,) = build_libraries(cache_dir=ROOT / "build/lifetch", cann=cann, soc=acl.get_soc_name(),
                                 operator="lifetchv2")
    if config.mode == "check" and config.operation == "real":
        sequence = ReplaySequence.from_snapshot(config.snapshot, max_batch=32)
    elif config.input == "real":
        sequence = ReplaySequence(config.trace_root, config.group, config.round_range, max_batch=32)
    else:
        sequence = None

    def cases():
        if sequence is None:
            misses = config.miss_percent if isinstance(config.miss_percent, list) else [config.miss_percent]
            for miss in misses:
                for batch in config.batches:
                    yield f"miss{miss:g}/case-b{batch}", dict(batch=batch, miss_percent=miss), None, None
            return
        pages = ReplayPagePlan(sequence)
        for replay in sequence:
            geometry = replay.geometry
            if geometry["token_bytes"] != TOKEN_BYTES:
                raise ValueError("lifetchv2 real replay requires 656-byte KV slots")
            batch, history = geometry["batch"], geometry["history"]
            validate_v2_geometry((batch,), history, geometry["resident"], geometry["heads"])
            # V2 consumes a free-slot suffix. Preserve captured resident token
            # membership and provision room for this round's four TopK lists.
            seeded = max(map(len, captured_residency(replay)))
            capacity = min(history, 65536, max(geometry["output_stride"], seeded + QUERIES * TOPK))
            if capacity < seeded:
                raise ValueError("Captured resident tokens exceed V2 slot capacity")
            resident = (capacity + PAGE - 1) // PAGE * PAGE
            validate_v2_geometry((batch,), history, resident, geometry["heads"])
            yield f"round-{replay.source_round}", dict(batch=batch, history=history,
                                                      resident=resident, miss_percent=None), replay, pages

    checks = []
    for name, values, replay, pages in cases():
        folder = directory / name
        progress(directory, f"LIFetchV2 {name}")
        case = SimpleNamespace(**{**vars(config), **values, "aic_count": aics, "library": library})
        report = dict(batch=case.batch, miss_percent=case.miss_percent, operator="lifetchv2", input=case.input,
                      history=case.history, resident=case.resident, post_aiv_count=case.post_aiv_count,
                      batch_per_round=case.batch_per_round,
                      active_q_pattern=list(getattr(case, "active_q", (QUERIES,))),
                      skip_serial_reference=getattr(case, "skip_serial_reference", False),
                      execution="INCOMPLETE", correctness="NOT_RUN", timing={})
        if replay is not None:
            report.update(source_round=replay.source_round, source_paths=list(replay.source_paths),
                          captured_resident=replay.geometry["resident"],
                          replay_protocol="independent captured residency per round",
                          kv_payload="deterministic C8 KV for captured logical pages")

        def publish_v2(timing, counts):
            report["timing"]["prototype_with_update"] = timing
            report["v2_misses"] = counts
            atomic_json(folder / "completed_timings.json", report)

        try:
            serial, counts = measure_v2_case(case, publish_v2, replay=replay, replay_pages=pages,
                                            stateful=getattr(config, "check_suite", None) == "stateful",
                                            diagnostic_folder=folder if config.mode == "diagnose" else None)
        except Exception as error:
            record_case_failure(folder, error)
            raise
        if serial is not None:
            report["timing"]["native_chain"] = serial
            report["serial_misses"] = counts
        else:
            report["serial_reference"] = "SKIPPED_BY_REQUEST"
            report["v2_misses"] = counts
        report.update(execution="COMPLETED", correctness="PASS")
        atomic_json(folder / "report.json", report)
        checks.append(dict(case=name, correctness="PASS"))
    if config.mode == "check":
        atomic_json(directory / "checks.json", checks)
    return 0


def v2_check_jobs(config):
    from correctness import FIXED_CASES

    cases = {
        "init": [("init", 1, 5.)],
        "contract": [("contract", 1, 0.)],
        "real": [("real", 1, 0.)],
        "basic": [(name, batch, miss) for name, batch, miss, _ in FIXED_CASES["basic"]]
                 + [("basic_bs32", 32, 5.)],
        "boundary": [("all_hit", 2, 0.), ("all_miss", 2, 100.), ("boundary_regular", 2, 10.)],
        "stateful": [("stateful", 2, 100.)],
    }
    defaults = vars(configuration(["bench", "--operator", "lifetchv2"]))
    available = {name for suite in config.suite for name, _, _ in cases[suite]}
    selected = set(config.cases or available)
    if selected - available:
        raise ValueError(f"Unknown lifetchv2 check cases: {sorted(selected - available)}")
    for suite in config.suite:
        for name, batch, miss in cases[suite]:
            if name in selected:
                yield name, SimpleNamespace(**{
                    **defaults, **vars(config), "operation": suite, "check_suite": suite,
                    "batches": (batch,), "miss_percent": miss, "warmup": 0, "iterations": 1,
                    "input": "real" if suite == "real" else "synthetic",
                    **({"history": TOPK, "resident": TOPK} if name == "all_hit" else {}),
                })


def v2_contract_checks():
    configurations = {
        "reject_bs33": ((33,), 131072, 16384, 32),
        "reject_heads64": ((1,), 131072, 16384, 64),
        "reject_unaligned_history": ((1,), 131073, 16384, 32),
        "reject_unaligned_resident": ((1,), 131072, 16385, 32),
    }
    rows = []
    for name, geometry in configurations.items():
        try:
            validate_v2_geometry(*geometry)
        except ValueError as error:
            rows.append(dict(case=name, correctness="PASS", detail=str(error)))
        else:
            rows.append(dict(case=name, correctness="FAIL"))
    return rows
