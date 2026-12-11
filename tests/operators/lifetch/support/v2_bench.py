# SPDX-License-Identifier: Apache-2.0
"""V2 synthetic cases for the unified LIFetch benchmark worker."""

import ctypes
import hashlib
import json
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
POST_POLICIES = {"rr": 0, "second-slot-lpt": 1, "ready-first": 2}


class ReplayPayload:
    """Generate deterministic C8 payloads only for the requested logical IDs."""

    def __init__(self, torch, pages):
        self.torch = torch
        self.pages = pages

    def __getitem__(self, index):
        row, ids = index
        return self.torch.from_numpy(self.pages.token_payload(row, ids.numpy()))


def _second_slot_lpt_group_rows(visible, groups):
    """Mirror the frozen integer Model A and stable four-Group LPT mapping."""
    if groups != 4 or len(visible) != 8:
        return None
    costs = []
    for row_visible in visible:
        if len(row_visible) != QUERIES:
            return None
        lane_costs = []
        for value in row_visible:
            value = int(value)
            if value < 16384 or value > 131072:
                return None
            chunks = (value + 16384 - 1) // 16384
            lane_costs.append(677795 + 2768471 * chunks + 10999000)
        costs.append(max(lane_costs) + 6815500)

    group_loads = costs[:4]
    assigned = set()
    second_rows = [None] * 4
    for _ in range(4):
        row = max(
            (candidate for candidate in range(4, 8) if candidate not in assigned),
            key=lambda candidate: (costs[candidate], -candidate),
        )
        group = min(range(4), key=lambda candidate: (group_loads[candidate], candidate))
        second_rows[group] = row
        group_loads[group] += costs[row]
        assigned.add(row)
    return [[group, second_rows[group]] for group in range(4)]


def _ready_first_order(trace, group_rows, batch_per_round):
    """Decode the actual device decision. Never infer a decision from wall clocks."""
    promotions = []
    for group, original in enumerate(group_rows):
        slots = {}
        for row in original:
            lanes = trace[row]
            if len(lanes) != QUERIES or any(len(q) <= 14 for q in lanes):
                raise ValueError("missing ready-first trace word")
            tags = {int(q[14]) for q in lanes}
            if len(tags) != 1:
                raise ValueError("inconsistent ready-first slot across Q lanes")
            slot = tags.pop() - 1
            if not 0 <= slot < len(original) or slot in slots:
                raise ValueError("invalid or duplicate ready-first slot")
            slots[slot] = row
        actual = [slots[i] for i in range(len(original))]
        begin = 0
        while begin < len(original):
            round_id = original[begin] // batch_per_round
            end = begin + 1
            while end < len(original) and original[end] // batch_per_round == round_id:
                end += 1
            head = actual[begin]
            if head not in original[begin:min(end, begin + 4)] or (
                    actual[begin + 1:end] != [r for r in original[begin:end] if r != head]):
                raise ValueError("ready-first crossed a round/window or changed the tail order")
            if head != original[begin]:
                promotions.append(dict(group=group + 1, round=round_id + 1,
                                       original=original[begin] + 1, promoted=head + 1))
            begin = end
        group_rows[group] = actual
    return promotions


def v2_timeline(trace, visible, counts, batch_per_round, groups,
                post_group_policy="rr"):
    """Summarize a single instrumented launch using the executed Group row map."""
    if post_group_policy not in POST_POLICIES:
        raise ValueError(f"unknown PostGroup policy: {post_group_policy}")

    if post_group_policy == "second-slot-lpt":
        group_rows = _second_slot_lpt_group_rows(visible, groups)
        if group_rows is None:
            # The device has the same geometry/range guard and safely falls back to RR.
            post_group_policy_applied = "rr"
            group_rows = [[] for _ in range(groups)]
            for offset in range(0, len(trace), batch_per_round):
                for local in range(min(batch_per_round, len(trace) - offset)):
                    group_rows[local % groups].append(offset + local)
        else:
            post_group_policy_applied = "second-slot-lpt"
    else:
        post_group_policy_applied = "rr"
        group_rows = [[] for _ in range(groups)]
        for offset in range(0, len(trace), batch_per_round):
            for local in range(min(batch_per_round, len(trace) - offset)):
                group_rows[local % groups].append(offset + local)

    promotions = []
    if post_group_policy == "ready-first":
        promotions = _ready_first_order(trace, group_rows, batch_per_round)
        post_group_policy_applied = "ready-first"

    group_by_row = [None] * len(trace)
    predecessor = [None] * len(trace)
    for group, mapped_rows in enumerate(group_rows):
        previous = None
        for row in mapped_rows:
            if row >= len(trace) or group_by_row[row] is not None:
                raise ValueError("PostGroup row map contains an invalid or duplicate row")
            group_by_row[row] = group
            predecessor[row] = previous
            previous = row
    if any(group is None for group in group_by_row):
        raise ValueError("PostGroup row map does not cover every request")

    origin = min(q[7] for row in trace for q in row)
    rows = []
    for index, queries in enumerate(trace):
        round_index = index // batch_per_round
        group = group_by_row[index]
        for phase in queries:
            ready, start, topk, lidu, post, cq, commit, score_start, score_end = phase[:9]
            if not 0 < score_start <= score_end == ready <= start <= topk <= lidu <= post <= cq <= commit:
                raise ValueError(f"V2 request {index + 1} invalid diagnostic timestamps: {phase[:9]}")
        start = min(q[1] for q in queries)
        ready, topk, lidu, post = (max(q[i] for q in queries) for i in (0, 2, 3, 4))
        # Prefetch-OFF permits each Q to enter the next row after its own
        # PostDone. Compare matching lanes in execution order, not row ID order.
        prev = predecessor[index]
        prior = [origin] * QUERIES if prev is None else [q[4] for q in trace[prev]]
        queued = [max(0, p - q[0]) for p, q in zip(prior, queries)]
        dispatch = [q[1] - max(q[0], p) for p, q in zip(prior, queries)]
        if min(dispatch) < 0:
            raise ValueError(f"V2 request {index + 1} started before its own lane was ready")
        # Retain row-level envelope values for existing reports. Overlap is
        # explicitly separated so a legal early lane never has negative dispatch.
        available = max(ready, max(prior))
        rows.append(dict(request=index + 1, round=round_index + 1, service=group + 1,
                         visible=visible[index], misses=counts[index],
                         li=ready - min(q[7] for q in queries),
                         ready_at=ready - origin, start_at=start - origin,
                         previous_request=None if prev is None else prev + 1,
                         queue_by_q=queued, dispatch_by_q=dispatch,
                         queue=max(0, min(start, available) - ready),
                         prior_post_overlap=max(0, max(prior) - start),
                         dispatch=max(0, start - available), topk=topk - start,
                         lidu=lidu - topk, post=post - lidu,
                         published_at=post - origin))
    rounds = []
    for offset in range(0, len(trace), batch_per_round):
        queries = [q for row in trace[offset:offset + batch_per_round] for q in row]
        rounds.append(dict(start_at=min(q[7] for q in queries) - origin,
                           ready_at=max(q[8] for q in queries) - origin))
    last_post = max(q[4] for row in trace for q in row)
    last_cq = max(q[5] for row in trace for q in row)
    last_commit = max(q[6] for row in trace for q in row)
    first_wqes = [q[13] for row in trace for q in row if q[13]]
    planner_details = []
    if post_group_policy == "second-slot-lpt":
        for group, mapped_rows in enumerate(group_rows):
            first_row = mapped_rows[0]
            by_q = [int(phase[14]) for phase in trace[first_row]]
            planner_details.append(dict(
                group=group + 1, first_request=first_row + 1,
                by_q=by_q, max_ticks=max(by_q),
            ))
    return dict(unit="ticks", rows=rows, rounds=rounds, last_post=last_post - origin,
                cq_tail=last_cq - last_post, commit_tail=last_commit - last_cq,
                last_commit=last_commit - origin, raw=trace,
                ready_first_promotions=promotions,
                post_group_policy_requested=post_group_policy,
                post_group_policy_applied=post_group_policy_applied,
                post_group_rows=[
                    dict(group=group + 1, requests=[row + 1 for row in mapped_rows])
                    for group, mapped_rows in enumerate(group_rows)
                ],
                post_group_planner_ticks=planner_details,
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
    for core in range(core_count):
        y = 42 + core * 27
        chart.append(f'<text x="10" y="{y + 14}">AIC {core:02d} / 2 AIV</text>')
        for task in producers:
            lane = task["aiv"]
            if lane // 2 != core:
                continue
            request = task["request"]
            chart.append(bar(task["start_at"], task["published_at"], y + 11 * (lane % 2),
                             10, "#255db0" if lane % 2 == 0 else "#287e76",
                             str(request), f'AIV {lane} · 请求 #{request} · 分片开工到分数发布'))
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
        '<p>横轴为设备 ticks，编号为请求。每个 AIC 下两条线分别使用配套 AIV '
        '的实测分片开工和分数发布时间。悬停查看精确时间。</p>'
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
    from execution import gather_access_table, report_runtime_provenance, upload_kv_pages
    from performance import replay_graph_samples

    report_runtime_provenance("v2_after_torch_npu_import")
    torch.npu.set_device(config.device)
    if replay is None:
        torch.manual_seed(config.seed)
    device = torch.device(f"npu:{config.device}")
    stream = torch.npu.current_stream(device)
    batch, history, size = config.batch, config.history, config.batch_per_round
    round_size = min(batch, size)
    requested_lanes = config.post_aiv_count
    # One Post group services one request's four Q lanes. Additional groups
    # beyond the round width are idle and would unnecessarily reserve AICs.
    lanes = min(requested_lanes, QUERIES * round_size)
    if lanes < QUERIES or lanes % QUERIES:
        raise ValueError("LIFetchV2 requires at least one complete four-Q Post group")
    groups = lanes // QUERIES
    resident = config.resident
    pages = history // PAGE
    block_bytes = PAGE * TOKEN_BYTES
    page_count = pages if replay is None else replay_pages.page_count

    library_handle = ctypes.CDLL(str(config.library.resolve()))
    report_runtime_provenance("v2_after_bridge_load")
    launch = library_handle.lifetch_v2_launch
    launch.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint32] * 5
    launch.restype = ctypes.c_int
    post_group_policy = getattr(config, "post_group_policy", "rr")
    if post_group_policy not in POST_POLICIES:
        raise ValueError(f"unknown PostGroup policy: {post_group_policy}")
    prefetch_tokens = int(getattr(config, "prefetch_tokens", 0) or 0)
    prefetch_enabled = prefetch_tokens > 0
    if post_group_policy != "rr" and prefetch_enabled:
        raise ValueError(f"{post_group_policy} is Prefetch-OFF only")
    launch_policy = None
    if post_group_policy != "rr":
        launch_policy = library_handle.lifetch_v2_launch_policy
        launch_policy.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint32] * 6
        launch_policy.restype = ctypes.c_int
    prefetch_launch = None
    if prefetch_enabled:
        prefetch_launch = library_handle.lifetch_v2_prefetch_launch
        prefetch_launch.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint32] * 5
        prefetch_launch.restype = ctypes.c_int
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
        report_runtime_provenance("v2_after_kvaf_link")
        runtime.initialize((page_count + 2) * block_bytes, block_bytes)
        report_runtime_provenance("v2_after_kvaf_initialize")
        def source_batch(keys):
            if replay is None:
                return source, [key * block_bytes for key in keys]
            data = torch.from_numpy(replay_pages.page_payload(keys)).to(device)
            return data, [i * block_bytes for i in range(len(keys))]

        upload_kv_pages(
            runtime, stream, page_count, block_bytes, source_batch,
            stage_callback=lambda stage: report_runtime_provenance(f"v2_kvaf_{stage}"))
        report_runtime_provenance("v2_after_kvaf_upload_pages")
        table = runtime.prepare_access_table(list(range(page_count)))
        report_runtime_provenance("v2_after_kvaf_prepare_access_table")
        return table

    def request_table(runtime, table):
        view = runtime.access_table_view(table, device="npu")
        valid = None
        if replay is not None:
            published = replay.logical_address_valid[:, ::PAGE].reshape(-1)
            valid = torch.from_numpy(published).to(device=device, dtype=view.valid.dtype)
        return gather_access_table(view, page_ids, valid=valid)

    runtime = create_runtime()
    report_runtime_provenance("v2_after_kvaf_runtime_create")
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
        report_runtime_provenance("v2_after_kvaf_upload_pages")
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

        qlength = scratch((batch,), QUERIES)
        query_ends = None
        sparse_mode = 0
        if replay is None:
            query = fp8(batch, QUERIES, HEADS, DIM)
            key = fp8(pages, PAGE, 1, DIM)
            weights = torch.ones((batch, QUERIES, HEADS), dtype=torch.bfloat16, device=device)
            qscale = torch.ones(weights.shape, dtype=torch.float32, device=device)
            kscale = torch.ones((pages, PAGE, 1), dtype=torch.float32, device=device)
            configured_lengths = getattr(config, "key_lengths", None)
            if configured_lengths is None:
                key_length_values = [history] * batch
            else:
                key_length_values = list(configured_lengths)
                if len(key_length_values) != batch:
                    raise ValueError("key-length count does not match batch")

            klength = torch.tensor(
                key_length_values, dtype=torch.int32, device=device
            )
            page_table = torch.arange(
                pages, dtype=torch.int32, device=device
            ).expand(batch, pages).contiguous()
            visible = np.repeat(
                np.asarray(key_length_values, dtype=np.int32)[:, None],
                QUERIES,
                axis=1,
            )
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
        ready = torch.empty((batch, 2 * config.aic_count, 16),
                            dtype=torch.int64, device=device)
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
                         TOKEN_BYTES | (resident << 32), resident | (lru_count << 32)])

        prefetch_resources = None
        if prefetch_enabled:
            candidate_capacity = min(TOPK, prefetch_tokens + 1)
            bitmap_words = (history + 31) // 32
            state_stride_words = 16 + ((bitmap_words + 15) // 16) * 16
            candidate_buffer = torch.empty((batch, candidate_capacity), dtype=torch.int32, device=device)
            candidate_state = torch.empty((batch, state_stride_words), dtype=torch.int32, device=device)
            slot_records = torch.empty((batch, candidate_capacity, 16), dtype=torch.int32, device=device)
            queue_ledger = torch.empty((batch, 1, 16), dtype=torch.int32, device=device)
            prefetch_bindings = torch.empty((32,), dtype=torch.int32, device=device)
            extension = bytearray(128)
            struct.pack_into("<8I", extension, 0,
                             0x3246504C, 1, 128, 0, 1, 1, 0, 0)
            struct.pack_into("<6Q", extension, 32,
                             0, 0, candidate_buffer.data_ptr(), candidate_state.data_ptr(),
                             slot_records.data_ptr(), queue_ledger.data_ptr())
            struct.pack_into("<4I", extension, 80,
                             candidate_capacity, lru_count, prefetch_tokens, prefetch_tokens)
            struct.pack_into("<4I", extension, 96,
                             prefetch_tokens, 64, 1, 1)
            struct.pack_into("<2IQ", extension, 112,
                             1, int(getattr(config, "prefetch_rank_start", 1024)), 0)
            prefetch_bindings.copy_(
                torch.from_numpy(np.frombuffer(extension, dtype=np.int32).copy()).to(device)
            )
            prefetch_resources = dict(
                extension=prefetch_bindings, candidates=candidate_buffer,
                state=candidate_state, slots=slot_records, ledger=queue_ledger,
                candidate_capacity=candidate_capacity, state_stride_words=state_stride_words,
            )

        def submit(on_stream):
            if prefetch_enabled:
                code = prefetch_launch(on_stream.npu_stream, binding.data_ptr(),
                                       prefetch_resources["extension"].data_ptr(),
                                       batch, size, history, config.aic_count, lanes)
            elif launch_policy is not None:
                code = launch_policy(on_stream.npu_stream, binding.data_ptr(),
                                     batch, size, history, config.aic_count, lanes,
                                     POST_POLICIES[post_group_policy])
            else:
                code = launch(on_stream.npu_stream, binding.data_ptr(),
                              batch, size, history, config.aic_count, lanes)
            if code:
                raise RuntimeError(f"LIFetchV2 launch failed ({code})")

        def reset():
            mapping.copy_(initial_map_device)
            inverse.copy_(initial_inverse_device)

        def check_prefetch_state(final_map, final_inverse):
            if not prefetch_enabled:
                return None
            state_words = prefetch_resources["state"].cpu().numpy().view(np.uint32)
            state_words = state_words.reshape(batch, prefetch_resources["state_stride_words"])
            slot_words = prefetch_resources["slots"].cpu().numpy().view(np.uint32)
            slot_words = slot_words.reshape(batch, prefetch_resources["candidate_capacity"], 16)
            summary = []
            for row in range(batch):
                header = state_words[row]
                if int(header[0]) != 1 or int(header[10]) != (history + 31) // 32:
                    raise AssertionError(f"row {row} has an invalid Prefetch state header")
                if int(header[7]) != 0:
                    raise AssertionError(f"row {row} Prefetch runtime status={int(header[7])}")
                admitted = int(header[3])
                if admitted > prefetch_tokens or admitted > lru_count:
                    raise AssertionError(f"row {row} exceeded Prefetch token/slot budget")
                if int(header[8]) != admitted:
                    raise AssertionError(f"row {row} CQ-completed count differs from admitted count")
                if admitted:
                    records = slot_words[row, :admitted, :]
                    if np.any(records[:, 5] != 5):
                        raise AssertionError(f"row {row} has a Prefetch slot that is not consumable")
                    token_ids = records[:, 0].astype(np.int64)
                    slot_ids = records[:, 1].astype(np.int64)
                    if (np.any(token_ids < 0) or np.any(token_ids >= history) or
                            np.any(slot_ids < 0) or np.any(slot_ids >= resident) or
                            not np.array_equal(final_map[row, token_ids].astype(np.int64), slot_ids) or
                            not np.array_equal(final_inverse[row, slot_ids].astype(np.int64), token_ids)):
                        raise AssertionError(f"row {row} Prefetch mapping/slot commit mismatch")
                summary.append(dict(
                    candidates=int(header[2]), admitted=admitted,
                    completed=int(header[8]), duplicates=int(header[5]),
                    truncated=int(header[6]),
                    scan_limited=bool(int(header[9]) & (1 << 31)),
                ))
            return summary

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
        report_runtime_provenance("v2_before_first_lifetchv2_submit")
        submit(stream)
        stream.synchronize()
        report_runtime_provenance("v2_after_first_lifetchv2_submit")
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
        selected = selected.cpu()
        slots = slots.cpu()
        output = output.cpu().reshape(batch, resident, TOKEN_BYTES)
        final_map = mapping.cpu()
        final_inverse = inverse.cpu()
        prefetch_summary = check_prefetch_state(final_map.numpy(), final_inverse.numpy())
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
                expected = sortable_scores[row, query_index, :visible[row, query_index]].topk(TOPK).values
                actual = sortable_scores[row, query_index][ids].sort(descending=True).values
                if (ids.unique().numel() != expected.numel() or bool((ids >= visible[row, query_index]).any())
                        or not torch.equal(expected, actual)):
                    raise AssertionError(f"row {row}, Q{query_index + 1} did not select the top scores")
            slot = slots[row][active].long()
            if not torch.all(slots[row][~active] == -1):
                raise AssertionError(f"row {row} contains a slot for a padded TopK entry")
            if (token.numel() != QUERIES * min(history, TOPK) or not torch.all(token < history)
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
        # Outside graph timing. Hash each ordered ID vector because score-only
        # validation accepts a different tie order. Never hash uninitialized padding.
        evidence = None
        if diagnostic_folder is not None and config.level == 3:
            score_hash = hashlib.sha256()
            id_hashes = []
            for row in range(batch):
                for q in range(QUERIES):
                    score_hash.update(sortable_scores[row, q, :visible[row, q]].numpy().tobytes())
                    id_hashes.append(hashlib.sha256(selected[row, q].numpy().tobytes()).hexdigest())
            build_options = json.loads(config.library.with_name("complete.json").read_text())
            evidence = dict(block_select_b1=build_options.get("KVIP_LIFETCHV2_BLOCK_SELECT_B1"),
                            bridge_sha256=digest, visible_scores_sha256=score_hash.hexdigest(),
                            ordered_topk_sha256=id_hashes)
        publish_v2(fused, counts, prefetch_summary, evidence)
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
            trace_values = trace.cpu().tolist()
            detail = v2_timeline(
                trace_values, visible.tolist(), trace_counts, size, groups,
                post_group_policy=post_group_policy,
            )
            if prefetch_enabled:
                state_words = prefetch_resources["state"].cpu().numpy().view(np.uint32)
                state_words = state_words.reshape(
                    batch, prefetch_resources["state_stride_words"]
                )
                slot_trace_words = prefetch_resources["slots"].cpu().numpy().view(np.uint32)
                slot_trace_words = slot_trace_words.reshape(
                    batch, prefetch_resources["candidate_capacity"], 16
                )
                detail["prefetch_timing"] = []
                for row in range(batch):
                    header = state_words[row]
                    reservation_trace = (
                        slot_trace_words[row, 0, 8:12].astype(np.uint64).tolist()
                        if int(header[3]) else [0, 0, 0, 0]
                    )
                    detail["prefetch_timing"].append(dict(
                        request=row + 1,
                        candidates=int(header[2]),
                        admitted=int(header[3]),
                        completed=int(header[8]),
                        candidate_build_ticks=int(header[11]),
                        queue_drain_ticks=int(header[12]),
                        budget_ticks=int(header[13]),
                        address_reserve_ticks=int(header[14]),
                        address_slot_validation_ticks=reservation_trace[0],
                        slot_publish_ticks=reservation_trace[2],
                        slot_flush_ticks=reservation_trace[3],
                        wqe_build_submit_ticks=int(header[15]),
                        q_prefetch_span_ticks=[
                            int(trace_values[row][q][14]) for q in range(QUERIES)
                        ],
                    ))
            if config.level == 3:
                # Preserve per-Q costs: Prefetch-OFF FinalMiss uses each Q lane's
                # exclusive Jetty; Prefetch-ON remains leader-owned.
                post_breakdown = post_state[:, :QUERIES, 4:6].cpu().tolist()
                for row, per_q in zip(detail["rows"], post_breakdown):
                    load_by_q = [int(values[0]) for values in per_q]
                    submit_by_q = [int(values[1]) for values in per_q]
                    row.update(
                        descriptor_load_ticks=max(load_by_q),
                        wqe_submit_ticks=max(submit_by_q),
                        descriptor_load_ticks_total=sum(load_by_q),
                        wqe_submit_ticks_total=sum(submit_by_q),
                        descriptor_load_ticks_by_q=load_by_q,
                        wqe_submit_ticks_by_q=submit_by_q,
                    )
                # Read the same replay as the post timeline, before reset replaces the flags.
                origin = min(q[7] for row in detail["raw"] for q in row)
                flags = ready[:, :, :3].cpu().tolist()
                detail["score_aics"] = config.aic_count
                detail["score_producers"] = [
                    dict(request=row + 1, aiv=lane, start_at=begin - origin,
                         published_at=end - origin)
                    for row, values in enumerate(flags)
                    for lane, (published, begin, end) in enumerate(values)
                    if published and origin <= begin <= end
                ]
                timeline = diagnostic_folder / "v2_core_timeline.html"
                write_v2_core_timeline(timeline, detail)
                print(f"V2 per-core timeline: {timeline}", flush=True)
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
        runtime = create_runtime()
        table = upload_pages(runtime)
        expanded = request_table(runtime, table)
        serial = serial_benchmark(
            config, torch, torch_npu, runtime, expanded, device, payload,
            (query, key, weights, qscale, kscale, qlength, klength, page_table),
            initial_map_device, initial_inverse_device, max_seeded_slots, resident, sparse_mode,
            diagnostic_folder=diagnostic_folder,
        )
        return serial["timing"], serial["counts"], prefetch_summary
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
    all_hit_fixture = (
        config.history == TOPK
        and resident == TOPK
        and bool(torch.all(initial_map >= 0).item())
        and bool(torch.all(initial_inverse >= 0).item())
    )
    if all_hit_fixture:
        # LIDU interprets a set bitmap bit as miss-slot membership: a mapped
        # token whose slot bit is set is deliberately reclassified as a miss.
        # A full-capacity LRU returns all TOPK slots as victims, which would
        # turn this all-hit fixture into TOPK misses. No eviction candidates
        # are needed when every logical token is already resident.
        native.bitmap.zero_()
    else:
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

    def validate_post_lanes(batch):
        effective_lanes = min(config.post_aiv_count, QUERIES * min(batch, config.batch_per_round))
        if effective_lanes >= 2 * aics:
            raise ValueError(
                f"lifetchv2 needs score AICs after reserving {effective_lanes} effective post AIVs; "
                f"device has {aics} AICs"
            )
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
                    validate_post_lanes(batch)
                    yield f"miss{miss:g}/case-b{batch}", dict(batch=batch, miss_percent=miss), None, None
            return
        pages = ReplayPagePlan(sequence)
        for replay in sequence:
            geometry = replay.geometry
            if geometry["token_bytes"] != TOKEN_BYTES:
                raise ValueError("lifetchv2 real replay requires 656-byte KV slots")
            batch, history = geometry["batch"], geometry["history"]
            validate_post_lanes(batch)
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
                      effective_post_aiv_count=min(
                          case.post_aiv_count, QUERIES * min(case.batch, case.batch_per_round)
                      ),
                      batch_per_round=case.batch_per_round,
                      key_lengths=(
                          list(case.key_lengths)
                          if getattr(case, "key_lengths", None) is not None
                          else [case.history] * case.batch
                      ),
                      execution="INCOMPLETE", correctness="NOT_RUN", timing={})
        if replay is not None:
            report.update(source_round=replay.source_round, source_paths=list(replay.source_paths),
                          captured_resident=replay.geometry["resident"],
                          replay_protocol="independent captured residency per round",
                          kv_payload="deterministic C8 KV for captured logical pages")

        def publish_v2(timing, counts, prefetch_summary=None, evidence=None):
            if evidence is not None:
                report["topk_evidence"] = evidence
            report["timing"]["prototype_with_update"] = timing
            report["v2_misses"] = counts
            if prefetch_summary is not None:
                report["prefetch"] = dict(
                    enabled=True, rank_start=int(getattr(case, "prefetch_rank_start", 1024)),
                    token_limit=int(getattr(case, "prefetch_tokens", 0)),
                    requests=prefetch_summary,
                )
            atomic_json(folder / "completed_timings.json", report)

        try:
            serial, counts, prefetch_summary = measure_v2_case(case, publish_v2, replay=replay, replay_pages=pages,
                                            stateful=getattr(config, "check_suite", None) == "stateful",
                                            diagnostic_folder=folder if config.mode == "diagnose" else None)
        except Exception as error:
            record_case_failure(folder, error)
            raise
        report["timing"]["native_chain"] = serial
        report.update(execution="COMPLETED", correctness="PASS", serial_misses=counts)
        if prefetch_summary is not None:
            report["prefetch"] = dict(
                enabled=True, rank_start=int(getattr(case, "prefetch_rank_start", 1024)),
                token_limit=int(getattr(case, "prefetch_tokens", 0)),
                requests=prefetch_summary,
            )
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
