# SPDX-License-Identifier: Apache-2.0
"""V2 synthetic cases for the unified LIFetch benchmark worker."""

import ctypes
import hashlib
import struct
import sys
import time

import numpy as np
from contextlib import contextmanager
from types import SimpleNamespace

from replay_barrier import replay_barrier
from reporting import atomic_json, record_case_failure, timing_summary
from workloads import BLOCK as PAGE, QUERIES, ROOT, TOKEN_BYTES, TOPK
from workloads import ReplayPagePlan, ReplaySequence, SERIAL_GET_BACKENDS, configuration, validate_v2_geometry

HEADS = 32
DIM = 128
POST_TRACE_WORD = 23
GATHER_WORKERS = 5
GATHER_WINDOW_CAPACITY = 65536


class ReplayPayload:
    """Generate deterministic C8 payloads only for the requested logical IDs."""

    def __init__(self, torch, pages):
        self.torch = torch
        self.pages = pages

    def __getitem__(self, index):
        row, ids = index
        return self.torch.from_numpy(self.pages.token_payload(row, ids.numpy()))


def v2_timeline(trace, visible, counts, batch_per_round, groups):
    """Summarize a single instrumented launch on the device counter timeline."""
    origin = min(q[7] for row in trace for q in row)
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
    last_post = max(q[4] for row in trace for q in row)
    last_cq = max(q[5] for row in trace for q in row)
    last_commit = max(q[6] for row in trace for q in row)
    return dict(unit="ticks", rows=rows, rounds=rounds, wqe_rounds=[],
                last_post=last_post - origin, cq_tail=last_cq - last_post,
                commit_tail=last_commit - last_cq, last_commit=last_commit - origin, raw=trace,
                first_wqe_to_last_cq=0)


def attach_fetch_timeline(detail, profiles, completions, first_aiv):
    origin = min(q[7] for row in detail["raw"] for q in row)
    tasks = []
    for round_index, (profile_rows, receipts) in enumerate(zip(profiles, completions)):
        for lane, (profile, receipt) in enumerate(zip(profile_rows, receipts)):
            if not (receipt[1] & 0xffffffff):
                continue
            # First eight words are the Direct result, followed by its profile.
            start, first_wqe, last_wqe, last_cq = (profile[i] for i in (9, 12, 13, 14))
            wait_begin, plan_ready = receipt[2:4]
            if not 0 < wait_begin <= plan_ready <= start <= first_wqe <= last_wqe <= last_cq:
                raise ValueError(f"Invalid KVAF Fetch timestamps in round {round_index + 1}, core {lane}")
            tasks.append(dict(round=round_index + 1, aiv=first_aiv + lane,
                              start_at=start - origin, first_wqe=first_wqe - origin,
                              last_wqe=last_wqe - origin, last_cq=last_cq - origin,
                              misses=receipt[1] & 0xffffffff, wait_begin=max(0, wait_begin - origin),
                              plan_ready=plan_ready - origin))
    detail["fetch_tasks"] = tasks
    for round_number in sorted({task["round"] for task in tasks}):
        wave = [task for task in tasks if task["round"] == round_number]
        first = min(task["first_wqe"] for task in wave)
        last = max(task["last_wqe"] for task in wave)
        cq = max(task["last_cq"] for task in wave)
        detail["wqe_rounds"].append(dict(round=round_number,
            requests=sum(row["misses"] > 0 for row in detail["rows"] if row["round"] == round_number),
            misses=sum(task["misses"] for task in wave), first_wqe=first, last_wqe=last, last_cq=cq,
            issue_ticks=last - first, cq_tail_ticks=cq - last, span_ticks=cq - first))
    if tasks:
        first_wqe = min(task["first_wqe"] for task in tasks)
        last_wqe = max(task["last_wqe"] for task in tasks)
        last_cq = max(task["last_cq"] for task in tasks)
        detail.update(last_post=last_wqe, cq_tail=last_cq - last_wqe,
                      commit_tail=detail["last_commit"] - last_cq,
                      first_wqe_to_last_cq=last_cq - first_wqe)


def write_v2_core_timeline(path, detail):
    """Draw individual score producers and the four-Q post service intervals."""
    rows = detail["rows"]
    producers = detail["score_producers"]
    core_count = detail["score_aics"]
    group_count = max(row["service"] for row in rows)
    width, left, track = 1420, 170, 1230
    end = detail["last_commit"]
    fetch_tasks = detail.get("fetch_tasks", [])
    fetch_lanes = sorted({task["aiv"] for task in fetch_tasks})
    height = 144 + (core_count + group_count + len(fetch_lanes)) * 27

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
                                      ("post", "#9a5410", "校验 + HBM 写入" if fetch_lanes else "校验 + WQE")):
                finish = cursor + row[key]
                chart.append(bar(cursor, finish, y, 14, color,
                                 str(row["request"]) if key == "topk" else "",
                                 f'请求 #{row["request"]} · {label}'))
                cursor = finish
    y = 54 + (core_count + group_count) * 27
    for lane in fetch_lanes:
        chart.append(f'<text x="10" y="{y + 12}">Fetch AIV {lane}</text>')
        for task in fetch_tasks:
            if task["aiv"] != lane:
                continue
            for start_key, end_key, color, label in (
                ("wait_begin", "plan_ready", "#697588", "等 Post"),
                ("plan_ready", "start_at", "#6c4a82", "整理读计划"),
                ("start_at", "first_wqe", "#80775d", "准备 SQ"),
                ("first_wqe", "last_wqe", "#9a5410", "WQE 发布与流控"),
                ("last_wqe", "last_cq", "#376786", "等 CQ"),
            ):
                start, finish = task[start_key], task[end_key]
                if start < finish:
                    chart.append(bar(start, finish, y, 14, color, label,
                                     f'轮 {task["round"]} · {label}'))
        y += 27
    chart.append(f'<text x="10" y="{y + 12}">WQE → CQ</text>')
    for wave in detail.get("wqe_rounds", []):
        number = wave["round"]
        chart.append(bar(wave["first_wqe"], wave["last_cq"], y, 14, "#376786",
                         f"轮 {number}", f"轮 {number} · 首条 WQE 发布到最后观测 CQ"))
    y += 27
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
        '<p>Post 三段依次为 TopK + 写回、LIDU 和校验后的写入。'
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
    from kvip.adapters.vllm.lifetch_v2 import FetchWorkspace
    from performance import replay_graph_samples

    torch.npu.set_device(config.device)
    if replay is None:
        torch.manual_seed(config.seed)
    device = torch.device(f"npu:{config.device}")
    stream = torch.npu.current_stream(device)
    batch, history, size = config.batch, config.history, config.batch_per_round
    lanes = config.post_aiv_count
    fetch_cores = config.fetch_aiv_count
    fetch_jettys = config.fetch_jettys_per_core
    groups = lanes // QUERIES
    resident = config.resident
    slot_case = getattr(config, "slot_case", None)
    mixed = slot_case == "mixed_resident_first"
    resident_row = 0
    compact_map = mixed or slot_case == "compact_candidate_hit"
    if slot_case == "compact_candidate_hit":
        slot_case = "candidate_hit"
    tail_capacity = PAGE if slot_case == "abc_without_ddr" else 0
    output_stride = resident + tail_capacity
    owner_addressed = slot_case in {"owner_stride", "owner_interleaved"}
    service_output = compact_map or slot_case in {"owner_interleaved", "abc_without_ddr", "short_decode"} or getattr(config, "service_output", False)
    slot_step = 4 if mixed or slot_case == "owner_interleaved" else 1
    owners = [2, 0] if owner_addressed else list(range(batch))
    tail_begin, tail_end = (TOPK - PAGE, TOPK) if tail_capacity else (0, 0)
    pages = history // PAGE
    block_bytes = PAGE * TOKEN_BYTES
    page_count = pages if replay is None else replay_pages.page_count

    target_pages = None
    if mixed:
        # Interleave physical pages from two requests in reverse page order.
        blocks = torch.arange(output_stride // PAGE - 1, -1, -1, dtype=torch.int32)
        target_pages = torch.stack((2 * blocks, 2 * blocks + 1))

    def physical_slots(row, slots):
        if target_pages is None:
            return owners[row] * output_stride + slots
        return target_pages[row, slots // PAGE].long() * PAGE + slots % PAGE

    backend = getattr(config, "serial_get_backend", None)
    if not backend:
        launch = ctypes.CDLL(str(config.library.resolve())).lifetch_v2_launch_model_fetch
        launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 8 + [ctypes.c_void_p, ctypes.c_uint32]
        launch.restype = ctypes.c_int
        copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
        copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                         ctypes.c_size_t, ctypes.c_int]
        copy.restype = ctypes.c_int

    get = kvaf.GetExecutionConfig("urma", "aiv", "direct")
    put = kvaf.PutExecutionConfig("urma", "aiv")
    binary_root = config.kvaf_root / "build-npu" / "bin"

    def create_runtime(*, gather_read=False):
        if backend:
            transport, executor, algorithm = SERIAL_GET_BACKENDS[backend]
            serial_get = kvaf.GetExecutionConfig(transport, executor, algorithm)
            serial_put = kvaf.PutExecutionConfig(transport, "aiv")
            return kvaf.NpuRuntime(
                batch_get_token_bytes=TOKEN_BYTES, batch_get_tokens_per_block=PAGE,
                device_id=config.device, transport_mode=transport, default_get=serial_get, default_put=serial_put,
                get_resources=[(serial_get, kvaf.ExecutionResources())],
            )
        execution = kvaf.GetExecutionConfig("urma", "aicpu", "gather") if gather_read else get
        resources = (kvaf.ExecutionResources(
            cores=GATHER_WORKERS, request_capacity=min(batch * QUERIES * TOPK, GATHER_WINDOW_CAPACITY))
            if gather_read else kvaf.ExecutionResources(
                cores=fetch_cores, jettys=fetch_jettys,
                kernel_path=str(binary_root / "kvaf_execute_batch_get_kernels.o")))
        return kvaf.NpuRuntime(
            batch_get_token_bytes=TOKEN_BYTES, batch_get_tokens_per_block=PAGE,
            device_id=config.device, transport_mode="urma", default_get=execution, default_put=put,
            get_resources=[(execution, resources)],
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
    if not backend and not callable(getattr(runtime, "get_graph_urma_resources", None)):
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
        if not backend:
            offsets = torch.arange(PAGE, dtype=torch.int64, device=device) * TOKEN_BYTES
            page_addresses = expanded.addresses.to(torch.int64).reshape(-1, 1) + offsets
            addresses = page_addresses.masked_fill(expanded.valid.reshape(-1, 1) == 0, 0).reshape(batch, history)
            if tail_capacity:
                addresses[:, tail_begin:tail_end].zero_()
            if mixed:
                addresses[resident_row].zero_()
            output = torch.zeros(((max(owners) + 1) * output_stride * slot_step, TOKEN_BYTES),
                                 dtype=torch.uint8, device=device)
            row_owners = (torch.tensor(owners, dtype=torch.int32, device=device)
                          if owner_addressed or service_output else None)
            tail_bounds = (torch.tensor([[tail_begin, tail_end]] * batch, dtype=torch.int32, device=device)
                           if tail_capacity else None)
        def words(values):
            return torch.tensor(values, dtype=torch.int64, device=device)

        def scratch(shape, fill=-1):
            return torch.full(shape, fill, dtype=torch.int32, device=device)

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
            length = TOPK if mixed or slot_case in {"candidate_hit", "abc_without_ddr"} else history
            klength = scratch((batch,), length)
            page_table = torch.arange(pages, dtype=torch.int32, device=device).expand(batch, pages).contiguous()
            visible = np.full((batch, QUERIES), length, dtype=np.int32)
            if slot_case == "short_decode":
                # One non-tile-aligned query on a real row and an empty graph row.
                length = PAGE + 3
                klength = torch.tensor([length, 0], dtype=torch.int32, device=device)
                qlength = torch.tensor([1, 0], dtype=torch.int32, device=device)
                visible.fill(0)
                visible[0, 0] = length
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
        max_seeded_slots = 0
        initial_map = torch.full((batch, history), -1, dtype=torch.int32)
        initial_inverse = torch.full((batch, resident), -1, dtype=torch.int32)
        if replay is not None:
            seed_ids = [torch.from_numpy(ids.astype(np.int64)) for ids in captured_residency(replay)]
        elif slot_case == "short_decode":
            seed_ids = [torch.arange(1, PAGE + 3)]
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
            if tail_capacity:
                ids = ids[ids < tail_begin][1:]  # Keep one genuine DDR miss alongside the ABC hits.
            count = ids.numel()
            initial_map[row, ids] = torch.arange(count, dtype=torch.int32)
            initial_inverse[row, :count] = ids.to(torch.int32)
            max_seeded_slots = max(max_seeded_slots, count)
            if not backend:
                base = owners[row] * output_stride
                output[base * slot_step:(base + count) * slot_step:slot_step].copy_(payload[row, ids].to(device))
                if tail_capacity:
                    tail_tokens = torch.arange(tail_begin, tail_end)
                    tail_slots = (base + resident + tail_tokens % tail_capacity).to(device)
                    output[tail_slots * slot_step] = payload[row, tail_tokens].to(device)
        if backend:
            serial = serial_benchmark(
                config, torch, torch_npu, runtime, expanded, device, payload,
                (query, key, weights, qscale, kscale, qlength, klength, page_table),
                initial_map.to(device), initial_inverse.to(device), max_seeded_slots, resident, sparse_mode,
                diagnostic_folder=diagnostic_folder,
            )
            return serial["timing"], serial["counts"]
        scores = torch.empty((batch, QUERIES, history), dtype=torch.int16, device=device)
        ready = torch.empty((batch, 2 * config.aic_count, 16),
                            dtype=torch.int64, device=device)
        post_state = scratch((batch, 29, 32))
        selected = scratch((batch, QUERIES, TOPK))
        mapping = scratch((batch, history))
        pending = scratch((batch, history))
        tokens = scratch((batch, QUERIES, TOPK))
        destinations = scratch(tokens.shape)
        slots = scratch(selected.shape)
        status = scratch((batch, 32))
        misses = scratch(status.shape)
        inverse = scratch((batch, resident))

        lease = runtime.begin_get_graph(get, output, 1, stream)
        resources = runtime.get_graph_urma_resources(lease)
        fetch = FetchWorkspace(torch, batch, fetch_cores, device)
        fetch_binding = fetch.bind(torch, resources, output, config.fetch_inflight_total)
        output_address = output.data_ptr()

        if mixed:
            logical = torch.arange(TOPK)
            output[(physical_slots(resident_row, logical) * slot_step).to(device)] = payload[resident_row, logical].to(device)
        # All rows seed a prefix of slots. Give the V1 packer the free
        # suffix directly, with no holes and no occupied slots.
        candidates = torch.arange(max_seeded_slots, resident, dtype=torch.int32)
        candidate_bitmap = None
        if slot_case == "candidate_hit":
            # Put the occupied candidate last so its token must move and its
            # old inverse entry must be cleared without overwriting that slot.
            candidates = torch.tensor([max_seeded_slots, 0], dtype=torch.int32)
        elif slot_case in {"abc_without_ddr", "short_decode"}:
            # Exercise the unmodified LRU order. The first free physical slot
            # is above the committed logical prefix, with one real DDR miss.
            candidates = torch.tensor([resident - 1], dtype=torch.int32)
        elif slot_case == "extend_candidates":
            candidates = candidates[:1]
        if slot_case in {"candidate_hit", "abc_without_ddr", "short_decode"}:
            bitmap_words = torch.zeros((batch, (resident + 31) // 32), dtype=torch.int32)
            for slot in candidates.tolist():
                bitmap_words[:, slot // 32] |= int(np.array(1 << (slot % 32), dtype=np.uint32).view(np.int32))
            candidate_bitmap = bitmap_words.to(device)
        lru_count = candidates.numel()
        lru = candidates.repeat(batch, 1).to(device)
        initial_map_device = initial_map.to(device)
        initial_inverse_device = initial_inverse.to(device)

        owner_state = None
        if service_output:
            owner_count = max(owners) + 1
            mapping = scratch((owner_count, history + PAGE))
            if compact_map:
                mapping = mapping.to(torch.int16)
            inverse = scratch((owner_count, resident + 2 * PAGE))
            address_columns = pages + 3 if mixed else history + 3 * PAGE
            owner_addresses = torch.zeros((owner_count, address_columns),
                                           dtype=torch.int64, device=device)
            for row, owner in enumerate(owners):
                if mixed:
                    owner_addresses[owner, :pages].copy_(addresses[row, ::PAGE])
                else:
                    owner_addresses[owner, :history].copy_(addresses[row])
            addresses = owner_addresses
            output_rows = torch.arange(batch * QUERIES - 1, -1, -1, dtype=torch.int32)
            model_rows = output_rows.to(device)
            logical_out = scratch((batch * QUERIES, TOPK))
            lru_out = scratch(logical_out.shape)
            sfa_out = scratch(logical_out.shape) if slot_step > 1 else lru_out
            service_status = scratch((batch,))
            sfa_lane = slot_step - 1
            paged_words = ()
            if mixed:
                device_target_pages = target_pages.to(device)
                entries = [0] * batch
                entries[resident_row] = -1
                device_entries = torch.tensor(entries, dtype=torch.int32, device=device)
                paged_words = (device_target_pages.data_ptr(), device_entries.data_ptr(), device_target_pages.stride(0), TOKEN_BYTES)
            owner_state = words([
                mapping.stride(0) | (int(compact_map) << 31) | (inverse.stride(0) << 32),
                addresses.stride(0) | (int(mixed) * 3 << 30) | (history << 32), model_rows.data_ptr(),
                logical_out.data_ptr(), lru_out.data_ptr(), sfa_out.data_ptr() if slot_step > 1 else 0,
                service_status.data_ptr(), slot_step | (sfa_lane << 32), *paged_words,
            ])
            # Exercise the service ABI with model rows in a different order
            # from graph rows and projection/page views with real row strides.
            model_row_order = torch.arange(batch - 1, -1, -1, device=device)
            query_bytes = query.view(torch.uint8).reshape(batch, QUERIES, HEADS, DIM)
            model_query = query_bytes[model_row_order].contiguous().view(query.dtype)
            model_scale = qscale.reshape(batch, QUERIES, HEADS)[model_row_order].contiguous()
            model_weights = torch.empty((batch * QUERIES, DIM + HEADS),
                                        dtype=weights.dtype, device=device)[:, DIM:]
            model_weights.copy_(weights.reshape(batch, QUERIES, HEADS)[model_row_order].reshape(-1, HEADS))
            model_pages = torch.empty((batch, pages + PAGE), dtype=torch.int32, device=device)[:, :pages]
            model_pages.copy_(page_table[model_row_order])
            source_rows = model_row_order.to(torch.int32)
            model_sources = torch.cat((source_rows * QUERIES, source_rows))

        inputs = (query, key, weights, qscale, kscale, qlength, klength, page_table, scores, ready, selected)
        work = (mapping, lru, pending, tokens, destinations, slots, status, misses, addresses, inverse)
        binding = words([*(tensor.data_ptr() for tensor in inputs), query_ends.data_ptr() if query_ends is not None else 0,
                         *(tensor.data_ptr() for tensor in work),
                         0, 0,
                         post_state.data_ptr(), 0,
                         TOKEN_BYTES | (output_stride << 32), resident | (lru_count << 32),
                         candidate_bitmap.data_ptr() if candidate_bitmap is not None else 0,
                         row_owners.data_ptr() if row_owners is not None else 0,
                         tail_bounds.data_ptr() if tail_bounds is not None else 0, slot_step])

        gather_output = None
        if mixed or slot_case in {"owner_interleaved", "abc_without_ddr"} or getattr(config, "follower_gather", False):
            capacity = batch * QUERIES * TOPK
            layer_groups, owner_group = 8, 2
            gather_output = (scratch((capacity,)), scratch((capacity,)),
                             scratch((capacity,)), scratch((1,)))
            gather_binding = words([*(column.data_ptr() for column in gather_output),
                                    capacity | (layer_groups << 32), owner_group | (pages << 32)])

        def submit(on_stream):
            model = (model_query.data_ptr(), model_weights.data_ptr(), model_scale.data_ptr(),
                     model_pages.data_ptr(), model_sources.data_ptr(), model_weights.stride(0),
                     model_pages.stride(0)) if owner_state is not None else (None,) * 5 + (32, 0)
            code = launch(on_stream.npu_stream, binding.data_ptr(),
                          gather_binding.data_ptr() if gather_output is not None else None,
                          owner_state.data_ptr() if owner_state is not None else None,
                          *model, 2, batch, size, history, config.aic_count, lanes, fetch_binding.data_ptr(), fetch_cores)
            if code:
                raise RuntimeError(f"LIFetchV2 launch failed ({code})")

        def reset():
            if owner_state is None:
                mapping.copy_(initial_map_device)
                inverse.copy_(initial_inverse_device)
            else:
                for row, owner in enumerate(owners):
                    mapping[owner, :history].copy_(initial_map_device[row])
                    inverse[owner, :resident].copy_(initial_inverse_device[row])

        def inspect_fetch_sq(round_index, wanted_slots, wanted_addresses):
            # The SQ retains the WQEs from the measured replay until its ring
            # wraps. Recover the exact round on a single-Jetty Fetch lane.
            if fetch_jettys != 1:
                return "SQ inspection requires one Jetty per Fetch AIV"
            def read_device(address, size):
                blob = ctypes.create_string_buffer(size)
                result = copy(blob, size, address, size, 2)
                if result:
                    raise RuntimeError(f"aclrtMemcpy={result}")
                return blob.raw

            try:
                entity_bytes, queue_bytes, wqe_bytes = 192, 64, 64
                entities = read_device(resources["device_channel_entity"], fetch_cores * entity_bytes)
                queues = read_device(resources["device_queue_state"], fetch_cores * queue_bytes)
                receipts = fetch.completion[:(batch + size - 1) // size, :, 2].cpu().tolist()
                requested = set(wanted_slots)
                observed = {}
                cursors = fetch.status[:len(receipts), :, 4].cpu().tolist()
                for core in range(fetch_cores):
                    entity = core * entity_bytes
                    remote_base = struct.unpack_from("<Q", entities, entity + 8)[0]
                    sq_base = struct.unpack_from("<Q", entities, entity + 56)[0]
                    depth = struct.unpack_from("<I", entities, entity + 76)[0]
                    registered = struct.unpack_from("<Q", entities, entity + 136)[0]
                    software_head = struct.unpack_from("<Q", queues, core * queue_bytes + 8)[0]
                    if not receipts[round_index][core]:
                        continue
                    last_round = max(index for index, wave in enumerate(receipts) if wave[core])
                    head = cursors[last_round][core]
                    end = cursors[round_index][core]
                    begin = end - receipts[round_index][core]
                    if not depth or begin < max(0, head - depth) or end > head:
                        return dict(core=core, depth=depth, begin=begin, end=end,
                                    direct_head=head, queue_head=software_head)
                    if head != software_head:
                        return dict(core=core, depth=depth, direct_head=head, queue_head=software_head)
                    ring = read_device(sq_base, depth * wqe_bytes)
                    for ordinal in range(begin, end):
                        wqe = ordinal % depth * wqe_bytes
                        remote = struct.unpack_from("<Q", ring, wqe + 40)[0]
                        length = struct.unpack_from("<I", ring, wqe + 48)[0]
                        local = struct.unpack_from("<Q", ring, wqe + 56)[0]
                        slot, misalignment = divmod(local - output_address, TOKEN_BYTES)
                        if not misalignment and slot in requested:
                            observed.setdefault(slot, []).append((remote - registered + remote_base, length))
                expected = dict(zip(wanted_slots, wanted_addresses))
                return dict(found=len(observed),
                            wrong_source=sum(all(source != expected[slot] for source, _ in entries)
                                             for slot, entries in observed.items()),
                            wrong_length=sum(any(length != TOKEN_BYTES for _, length in entries)
                                             for entries in observed.values()),
                            duplicated=sum(len(entries) > 1 for entries in observed.values()))
            except (RuntimeError, struct.error) as error:
                return f"SQ inspection unavailable ({error})"

        def check_status(phase):
            counts = misses[:, 0].cpu().tolist()
            states = status[:, 0].cpu().tolist()
            if any(states):
                lanes_state = post_state[:, :QUERIES, 1:4].cpu().tolist()
                receipts = fetch.completion[:, :, 1:3].cpu().tolist()
                details = [dict(request=row + 1, lanes=lanes_state[row],
                                fetch=receipts[row // size])
                           for row, value in enumerate(states) if value]
                print(f"LIFetchV2 {phase} failure. All failed lanes: {details}")
                raise RuntimeError(f"LIFetchV2 {phase} row status={states}, misses={counts}")
            return counts

        def validate_gather(counts, *, fresh=False):
            if gather_output is None:
                return
            indices, offsets, outputs, total = (column.cpu() for column in gather_output)
            if int(total[0]) != sum(counts):
                raise AssertionError("incorrect follower descriptor count")
            if fresh and any(bool((column[int(total[0]):] != -1).any()) for column in (indices, offsets, outputs)):
                raise AssertionError("follower Gather modified entries beyond its effective count")
            at = 0
            logical_tokens = tokens.cpu().reshape(batch, -1)
            local_slots = destinations.cpu().reshape(batch, -1)
            for row, count in enumerate(counts):
                active = slice(at, at + count)
                token = logical_tokens[row, :count]
                slot = local_slots[row, :count]
                owner = owners[row]
                expected = ((owner * layer_groups + owner_group) * pages + token // PAGE,
                            (token % PAGE) * TOKEN_BYTES,
                            (physical_slots(row, slot.long()) * slot_step).to(torch.int32))
                if any(not torch.equal(values[active], want)
                       for values, want in zip((indices, offsets, outputs), expected)):
                    raise AssertionError(f"row {row} has incorrect follower Gather descriptors")
                at += count

        with config.library.open("rb") as library:
            digest = hashlib.file_digest(library, "sha256").hexdigest()
        print(f"Running LIFetchV2, library={config.library.resolve()}, sha256={digest}, "
              f"BS={batch}, score AICs={config.aic_count - lanes // 2}, post AIVs={lanes}, "
              f"Fetch AIVs={fetch_cores}, Jettys per AIV={fetch_jettys}, in-flight limit={config.fetch_inflight_total}")
        reset()
        submit(stream)
        stream.synchronize()
        first_counts = check_status("first warmup")
        if mixed and any(first_counts):
            # KVAF's first ordinary Get must recognize the cursors advanced by
            # this V2 launch, even if it has never used the Jetty before.
            queue_bytes = 64  # KVAF_AIV_BATCH_GET_QUEUE_STATE_BYTES
            snapshot = ctypes.create_string_buffer(fetch_cores * fetch_jettys * queue_bytes)
            result = copy(snapshot, len(snapshot), resources["device_queue_state"], len(snapshot), 2)
            if result:
                raise RuntimeError(f"Unable to read shared URMA queue state ({result})")
            posted = 0
            for jetty in range(fetch_cores * fetch_jettys):
                magic, initialized, sq_head, cq_head = struct.unpack_from("<IIQQ", snapshot, jetty * queue_bytes)
                if sq_head and ((magic, initialized) != (0x4B564151, 1) or not cq_head):
                    raise AssertionError(f"V2 did not publish initialized SQ/CQ state for Jetty {jetty}")
                posted += sq_head
            if posted != sum(first_counts):
                raise AssertionError(f"KVAF SQ cursors account for {posted} of {sum(first_counts)} misses")
        validate_gather(first_counts, fresh=True)
        capture = torch.npu.Stream(device=device)
        graph = torch.npu.NPUGraph()
        reset()
        stream.synchronize()
        with torch.npu.graph(graph, stream=capture):
            submit(capture)
        capture.synchronize()
        barrier = replay_barrier(getattr(config, "replay_case", None), "fused")
        if barrier is None:
            for _ in range(config.warmup):
                reset()
                graph.replay()
                stream.synchronize()
            times = replay_graph_samples(torch, graph, stream, reset, config.iterations)
        else:
            times = replay_graph_samples(torch, graph, stream, reset, config.warmup + config.iterations,
                                         barrier=barrier, warmup=config.warmup)[config.warmup:]

        counts = check_status("measured replay")
        validate_gather(counts)
        if stateful:
            graph.replay()
            stream.synchronize()
            retained = check_status("retained-cache replay")
            if any(retained):
                raise AssertionError("V2 fetched tokens again after committing the first replay")
            validate_gather(retained)
        if service_output:
            output_order = output_rows.long()
            selected = logical_out.cpu()[output_order].reshape(batch, QUERIES, TOPK)
            slots = lru_out.cpu()[output_order].reshape(batch, QUERIES, TOPK)
        else:
            selected = selected.cpu()
            slots = slots.cpu()
        raw_output = output.cpu().reshape(-1, output_stride, slot_step, TOKEN_BYTES)
        if slot_step > 1 and bool(raw_output[:, :, 1:].any()):
            raise AssertionError("V2 wrote another layer's HBM lane")
        output = raw_output[:, :, 0]
        flat_output = output.reshape(-1, TOKEN_BYTES)
        if owner_addressed and bool(output[1].any()):
            raise AssertionError("URMA wrote into an unowned output partition")
        final_map = mapping.cpu()
        final_inverse = inverse.cpu()
        if owner_state is not None:
            raw_slots = slots.reshape(-1, TOPK)
            expected_sfa = torch.where(raw_slots >= 0, raw_slots * slot_step + sfa_lane, raw_slots)
            if not torch.equal(sfa_out.cpu()[output_order], expected_sfa):
                raise AssertionError("V2 interleaved model-order SFA slots mismatch")
            if not torch.equal(service_status.cpu(), status[:, 0].cpu()):
                raise AssertionError("V2 compact service status mismatch")
            if owner_addressed and (bool((final_map[1] != -1).any()) or bool((final_inverse[1] != -1).any())):
                raise AssertionError("owner table writes touched an unowned row")
            if (bool((final_map[:, history:] != -1).any())
                    or bool((final_inverse[:, resident:] != -1).any())):
                raise AssertionError("owner table writes crossed a row or touched stride padding")
            final_map = final_map[owners, :history]
            final_inverse = final_inverse[owners, :resident]
        # LIv2 writes sortable unsigned keys. Compare score multisets to accept
        # any token at a tied cutoff while rejecting duplicate or lower ranks.
        if np.any(visible > TOPK):
            sortable_scores = scores.cpu().to(torch.int32).bitwise_and(0xffff)
        for row in range(batch):
            active = selected[row] >= 0
            token = selected[row][active].long()
            if not torch.all((selected[row] == -1) | ((selected[row] >= 0) & (selected[row] < history))):
                raise AssertionError(f"row {row} contains an invalid token ID")
            for query_index, ids in enumerate(selected[row]):
                ids = ids[ids >= 0].long()
                length = int(visible[row, query_index])
                if length <= TOPK:
                    if not torch.equal(ids.sort().values, torch.arange(length)):
                        raise AssertionError(f"row {row}, Q{query_index + 1} short selection or padding is wrong")
                    continue
                expected = sortable_scores[row, query_index, :length].topk(TOPK).values
                actual = sortable_scores[row, query_index][ids].sort(descending=True).values
                if (ids.unique().numel() != expected.numel() or bool((ids >= visible[row, query_index]).any())
                        or not torch.equal(expected, actual)):
                    raise AssertionError(f"row {row}, Q{query_index + 1} did not select the top scores")
            slot = slots[row][active].long()
            if not torch.all(slots[row][~active] == -1):
                raise AssertionError(f"row {row} contains a slot for a padded TopK entry")
            if mixed and row == resident_row:
                if (counts[row] != 0 or not torch.equal(slot, token)
                        or not torch.equal(final_map[row], initial_map[row])
                        or not torch.equal(final_inverse[row], initial_inverse[row])
                        or not torch.equal(flat_output[physical_slots(row, slot)], payload[row, token])):
                    raise AssertionError("resident row must keep logical slots and emit zero historical reads")
                continue
            abc = (token >= tail_begin) & (token < tail_end)
            if tail_capacity and (abc.sum().item() != QUERIES * PAGE or counts[row] != 1
                                  or not torch.equal(slot[abc], resident + token[abc] % tail_capacity)):
                raise AssertionError("ABC must hit the ring with DDR addresses cleared")
            hot_tokens, hot_slots = token[~abc], slot[~abc]
            miss = initial_map[row][hot_tokens] < 0
            if candidate_bitmap is not None:
                miss |= torch.isin(initial_map[row][hot_tokens], candidates)
            expected_entries = int(np.minimum(visible[row], TOPK).sum())
            if token.numel() != expected_entries:
                raise AssertionError(f"row {row} TopK entries: got {token.numel()}, expected {expected_entries}")
            if not torch.all((hot_slots >= 0) & (hot_slots < resident)):
                bad = hot_slots[(hot_slots < 0) | (hot_slots >= resident)]
                raise AssertionError(f"row {row} invalid hot slots: {bad[:8].tolist()}")
            expected_misses = hot_tokens[miss].unique().numel()
            if counts[row] != expected_misses:
                raise AssertionError(f"row {row} deduplicated reads: got {counts[row]}, expected {expected_misses}")
            if not torch.equal(final_map[row][hot_tokens].long(), hot_slots):
                raise AssertionError(f"row {row} committed token-to-slot differs from Post output")
            physical = physical_slots(row, slot)
            wrong = (flat_output[physical] != payload[row, token]).any(dim=-1)
            if bool(wrong.any()):
                round_index = row // size
                count = counts[row]
                round_first = round_index * size
                start = sum(counts[round_first:row])
                packed = slice(start, start + count)
                round_plan = fetch.compact_remote.flatten().narrow(
                    0, round_first * QUERIES * TOPK, (min(batch, round_first + size) - round_first) * QUERIES * TOPK)
                round_slots = fetch.compact_slots.flatten().narrow(0, round_first * QUERIES * TOPK, round_plan.numel())
                compact_base = round_first * QUERIES * TOPK + start
                direct_indices = fetch.indices.flatten()[compact_base:compact_base + count].cpu()
                direct_offsets = fetch.offsets.flatten()[compact_base:compact_base + count].cpu()
                indices_ok = torch.equal(direct_indices, torch.arange(start, start + count, dtype=torch.int32))
                offsets_ok = not bool(direct_offsets.any())
                ids = tokens[row].flatten()[:count].cpu().long()
                assigned = destinations[row].flatten()[:count].cpu().long()
                expected_slots = physical_slots(row, assigned) * slot_step
                row_addresses = addresses[owners[row] if owner_state is not None else row]
                if mixed:
                    expected_addresses = row_addresses[ids // PAGE].cpu() + ids.remainder(PAGE) * TOKEN_BYTES
                else:
                    expected_addresses = row_addresses[ids].cpu()
                plan_slots = fetch.slots[row, :count].cpu().long()
                plan_remote = fetch.remote[row, :count].cpu()
                completed = fetch.completion[round_index, :, 1:3].cpu().tolist()
                first_bad = torch.where(wrong)[0][:8]
                wrong_slots = set((physical[wrong] * slot_step).tolist())
                bad_reads = [(slot_id, address) for slot_id, address in
                             zip(expected_slots.tolist(), expected_addresses.tolist()) if slot_id in wrong_slots]
                sampled_slots, sampled_addresses = map(list, zip(*bad_reads)) if bad_reads else ([], [])
                sq_check = inspect_fetch_sq(round_index, sampled_slots, sampled_addresses)
                bad_items = list(zip(token[first_bad].tolist(), slot[first_bad].tolist()))
                raise AssertionError(
                    f"row {row} fetched KV differs for {int(wrong.sum())}/{token.numel()} entries; "
                    f"sample (token, slot)={bad_items}; expected_misses={expected_misses}; "
                    f"HBM plan source={torch.equal(plan_remote, expected_addresses)}, "
                    f"destination={torch.equal(plan_slots, expected_slots)}; "
                    f"Direct compact source={torch.equal(round_plan[packed].cpu(), plan_remote)}, "
                    f"destination={torch.equal(round_slots[packed].cpu().long(), plan_slots)}, "
                    f"indices={indices_ok}, offsets={offsets_ok}; "
                    f"Fetch receipts (error, reads)={completed}; bad miss slots={len(bad_reads)}, SQ={sq_check}"
                )
            unique_tokens = hot_tokens.unique()
            assigned = final_map[row][unique_tokens].long()
            prior_slots = initial_map[row][unique_tokens]
            hits = prior_slots >= 0
            if candidate_bitmap is not None:
                hits &= ~torch.isin(prior_slots, candidates)
            if slot_case == "candidate_hit":
                candidate_token = initial_inverse[row, 0]
                if not bool((unique_tokens == candidate_token).any()) or counts[row] != 1:
                    raise AssertionError("candidate-hit case must refetch exactly the occupied candidate")
                if int(final_map[row, candidate_token]) != int(candidates[0]):
                    raise AssertionError("refetched token did not use the first candidate")
            if slot_case in {"abc_without_ddr", "short_decode"} and row == 0:
                if counts[row] != 1 or int(final_map[row, 0]) != resident - 1:
                    raise AssertionError("short prefix must fetch token zero into the original high LRU slot")
            if slot_case == "extend_candidates" and counts[row] <= lru_count:
                raise AssertionError("extension case did not exceed the supplied candidate count")
            if slot_case and not torch.isin(candidates[:min(counts[row], lru_count)], assigned[~hits]).all():
                raise AssertionError("allocation did not preserve the candidate prefix")
            if assigned.unique().numel() != unique_tokens.numel() or not torch.equal(
                    assigned[hits], prior_slots[hits].long()):
                raise AssertionError(f"row {row} reassigned a hit or assigned one slot to multiple tokens")
            expected_map = initial_map[row].clone()
            expected_inverse = initial_inverse[row].clone()
            victims = expected_inverse[assigned[~hits]]
            expected_map[victims[victims >= 0].long()] = -1
            moved = (~hits) & (prior_slots >= 0) & (assigned != prior_slots)
            expected_inverse[prior_slots[moved].long()] = -1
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
            trace_barrier = replay_barrier(getattr(config, "replay_case", None), "fused-diagnostic")

            def replay_trace(step):
                reset()
                if trace_barrier is None:
                    submit(stream)
                else:
                    stream.synchronize()
                    record_launch = trace_barrier(step, False)
                    begin = time.monotonic_ns()
                    submit(stream)
                    record_launch(begin, time.monotonic_ns())
                stream.synchronize()

            replay_trace(0)
            trace_counts = check_status("diagnostic replay")
            detail = v2_timeline(trace.cpu().tolist(), visible.tolist(), trace_counts, size, groups)
            receipt_rounds = (batch + size - 1) // size
            first_fetch_aiv = 2 * (config.aic_count - (fetch_cores + 1) // 2)
            attach_fetch_timeline(detail, fetch.status[:receipt_rounds, :, :15].cpu().tolist(),
                                  fetch.completion.view(torch.int64)[:receipt_rounds, :, :4].cpu().tolist(), first_fetch_aiv)
            if gather_output is not None:
                stamps = post_state[:, 1, 8:12].cpu().numpy()
                stamps = np.ascontiguousarray(stamps).view(np.int64)
                origin = min(q[7] for row in detail["raw"] for q in row)
                last_wqe = max((origin + task["last_wqe"] for task in detail["fetch_tasks"]), default=None)
                wqe_by_round = {wave["round"]: origin + wave["last_wqe"] for wave in detail["wqe_rounds"]}
                last_cq = max(row[0][5] for row in detail["raw"])
                per_request = [
                    dict(request=row + 1, ticks=int(end - start),
                         wqe_delta_ticks=int(end) - wqe_by_round[row // size + 1])
                    for row, (start, end) in enumerate(stamps)
                    if end > start and trace_counts[row] and row // size + 1 in wqe_by_round
                ]
                detail["follower_gather"] = dict(
                    per_request=per_request,
                    group_ticks=[
                        sum(int(end - start) for row, (start, end) in enumerate(stamps)
                            if (row % size) % groups == group)
                        for group in range(min(groups, batch, size))
                    ],
                    wqe_to_gather_done_ticks=(int(stamps[:, 1].max()) - last_wqe
                                              if last_wqe is not None else None),
                    cq_to_gather_done_ticks=int(stamps[:, 1].max()) - last_cq,
                )
            if config.level == 3:
                origin = min(q[7] for row in detail["raw"] for q in row)
                # Read the same replay as the post timeline, before reset replaces the flags.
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
                replay_trace(1)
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
        # These cases validate V2 against an explicit slot layout or candidate list.
        if mixed or slot_case in {"candidate_hit", "extend_candidates", "owner_stride", "owner_interleaved", "abc_without_ddr", "short_decode"}:
            return None, None
        runtime = create_runtime(gather_read=True)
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

    backend = getattr(config, "serial_get_backend", None)
    acl_graph_factory = None
    if backend:
        from kvaf import AclGraph
        acl_graph_factory = AclGraph
    check_get = backend is None or backend not in {"aiv_direct", "ubmem_direct"}
    selected = None
    counts = None
    bandwidth = {}
    initial_cpu = initial_map.cpu()
    gather_stream = torch.npu.Stream(device=device)
    resources = None

    @contextmanager
    def capture_scope(stream, submit):
        nonlocal resources
        with capture_native_get(runtime, stream, submit) as owner:
            resources = owner
            yield owner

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
        if resources is None:
            runtime.drain_get()
        elif check_get:
            for graph_lease in resources.leases:
                runtime.check_batch_get_status(stream=gather_stream, graph_lease=graph_lease)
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
            profile = profile_graph_batch(torch, graph, calls=1, folder=folder, serial=True,
                                          raw_accounting=bool(backend),
                                          barrier=replay_barrier(config.replay_case, "serial-bandwidth") if backend else None)
            verify()
            if backend:
                intervals = profile["intervals_us"].get("fetch", [])
                if intervals:
                    span = max(end for _, end in intervals) - min(begin for begin, _ in intervals)
                    if span > 0:
                        payload_bytes = sum(counts) * TOKEN_BYTES
                        bandwidth.update(bytes=payload_bytes, fetch_span_us=span,
                                         effective_gbps=payload_bytes / (1000 * span))
                if not bandwidth:
                    print(f"{backend}: no attributable Get device span; see {folder / 'trace.json'}", flush=True)
        except ValueError as error:
            atomic_json(folder / "profile_error.json", dict(error=str(error)))
            verify()

    # Gather graph resources are stream-bound. Keep prepare, capture, replay and
    # status checks on one non-default stream.
    torch.npu.current_stream().synchronize()
    with torch.npu.stream(gather_stream):
        result = measure_graph(torch, call, native.reset, validate, warmup=config.warmup,
                               iterations=config.iterations, validate_each=False,
                               capture_scope=capture_scope, capture_stream=gather_stream,
                               acl_graph_factory=acl_graph_factory,
                               barrier=replay_barrier(getattr(config, "replay_case", None), "serial"),
                               diagnose=diagnose if diagnostic_folder is not None else None)
    if result["correctness"] != "PASS":
        raise AssertionError(f"serial correctness failed: {result['failures']}")
    if backend:
        result["timing"]["get_bandwidth"] = bandwidth
        if bandwidth:
            print(f"{backend}: {bandwidth['bytes']} B / {bandwidth['fetch_span_us']:.2f} µs "
                  f"= {bandwidth['effective_gbps']:.2f} GB/s (Get span, separate replay)", flush=True)
    return dict(timing=result["timing"], counts=counts)


def require_serial_gather_build(kvaf_root):
    cache = kvaf_root / "build-npu" / "CMakeCache.txt"
    if cache.is_file() and "KVAF_ENABLE_AICPU_URMA:BOOL=OFF" in cache.read_text().splitlines():
        raise RuntimeError(
            f"Serial baseline requires URMA AICPU Gather Read, but {cache} has "
            "KVAF_ENABLE_AICPU_URMA=OFF. Rebuild with "
            "bash scripts/build.sh --with-aicpu --kvaf-root <KVAF checkout>."
        )


def run_v2_bench(config, directory):
    import acl
    import torch

    from execution import progress
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from kvip.runtime.device import query_device_resources

    backend = getattr(config, "serial_get_backend", None)
    if (backend is None or backend.startswith("aicpu")) and config.mode in {"bench", "diagnose"}:
        require_serial_gather_build(config.kvaf_root)
    torch.npu.set_device(config.device)
    aics = library = None
    if not backend:
        cann, headers = kvaf_build_paths(config.kvaf_root / "build-npu")
        aics = query_device_resources(cann, config.device)["effective_aic"]
        if config.post_aiv_count + 2 * ((config.fetch_aiv_count + 1) // 2) >= 2 * aics:
            raise ValueError(f"lifetchv2 needs score AICs after reserving {config.post_aiv_count} Post AIVs and {config.fetch_aiv_count} Fetch AIVs; device has {aics} AICs")
        (library,) = build_libraries(cache_dir=ROOT / "build/lifetch", cann=cann, headers=headers, soc=acl.get_soc_name(),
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
        case = SimpleNamespace(**{**vars(config), **values, "aic_count": aics, "library": library, "replay_case": name})
        report = dict(batch=case.batch, miss_percent=case.miss_percent, operator="lifetchv2", input=case.input,
                      history=case.history, resident=case.resident, post_aiv_count=case.post_aiv_count,
                      fetch_aiv_count=case.fetch_aiv_count, fetch_jettys_per_core=case.fetch_jettys_per_core,
                      fetch_inflight_total=case.fetch_inflight_total,
                      batch_per_round=case.batch_per_round, execution="INCOMPLETE", correctness="NOT_RUN", timing={})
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
                                            diagnostic_folder=folder if config.mode == "diagnose" or backend else None)
        except Exception as error:
            record_case_failure(folder, error)
            raise
        if serial is not None:
            report["serial_get_backend"] = backend or "urma_aicpu_gather"
            report["timing"]["native_chain"] = serial
            report["serial_misses"] = counts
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
        "boundary": [("all_hit", 2, 0.), ("all_miss", 2, 100.), ("boundary_regular", 2, 10.),
                     ("candidate_hit", 2, 0.), ("compact_candidate_hit", 2, 0.),
                     ("mixed_resident_first", 2, 100.), ("extend_candidates", 2, 5.),
                     ("owner_stride", 2, 100.), ("owner_interleaved", 2, 100.), ("abc_without_ddr", 2, 0.), ("short_decode", 2, 0.)],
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
                    "slot_case": name,
                    "input": "real" if suite == "real" else "synthetic",
                    **({"history": TOPK, "resident": TOPK} if name in {"all_hit", "mixed_resident_first"} else
                       {"history": TOPK + PAGE, "resident": TOPK + PAGE} if name in {"candidate_hit", "compact_candidate_hit", "abc_without_ddr"} else {}),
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
