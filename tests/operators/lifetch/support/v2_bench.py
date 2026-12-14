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
POST_TRACE_WORD = 23
PREPARED_ADDRESS_FLAG = 1 << 62
FAST_PUBLISH_FLAG = 1 << 61
POST_ALIGNED_FLAG = 1 << 60
POST_STRIDE = 6 * 64
CARRY_WORDS = 8 + 2 * POST_STRIDE
POST7_CARRY_WORDS = 8 + 2 * (7 * 128)


def read_worker_bounds(copy, lease, workers, origin):
    """Diagnostic only. The final lease owns the post-mission stamp for each physical stream."""
    # The second bank of 17 sync slots is unused by direct Post. The SDK
    # appends a stamp to each worker's stream before recording its done event.
    if (workers not in (6, 7) or lease[24] != workers or lease[25] or lease[26] != 1
            or not lease[15] or lease[15] % 64 or lease[15] != lease[14] + 128):
        raise ValueError("Expected a profiled Post lease with private CCU sync slots")
    data = (ctypes.c_uint64 * (8 * workers))()
    size = ctypes.sizeof(data)
    rc = copy(data, size, lease[15] + 17 * 64, size, 2)
    if rc:
        raise RuntimeError(f"CCU worker completion stamp read failed ({rc})")
    stamps = data[::8]
    if any(t <= origin for t in stamps):
        raise ValueError("Missing or stale CCU worker completion stamp")
    return [t - origin for t in stamps]


def apply_post_order(blob, stripe_block, *, paired=False):
    """Tag the validated private Post copy. Never mutate the SDK's lease."""
    from b16_ccu_pipeline import MIX_ARGS
    from b16_ccu_probe import post_alignment_for_order
    groups, extra = divmod(len(blob), MIX_ARGS.size)
    if (type(stripe_block) is not int or extra or (not paired and (groups != 5 or stripe_block in (0x371, 0x731)))
            or (paired and (groups not in (4, 6, 8) or stripe_block not in (0x3B1, 0x371, 0x731)))):
        raise ValueError("Invalid Post order or group count")
    post_alignment_for_order(stripe_block)
    for args in MIX_ARGS.iter_unpack(blob):
        if (args[16] or args[17] != 32768 or args[21:26] != (656, 128, 64, 7, 0)
                or args[27:] != (0, 1, 0)):
            raise ValueError("Post order requires a private seven-worker W64 lease")
    if stripe_block:
        for i in range(groups):
            struct.pack_into("<Q", blob, i * MIX_ARGS.size + 16 * 8, 0x504F535400000000 | stripe_block)


def read_post_headers(copy, leases, workers=6, stripe_block=None):
    """Inspect the published headers after the end event. Retain only counts and sequences."""
    def words(address, count):
        buf = (ctypes.c_uint64 * count)()
        size = ctypes.sizeof(buf)
        rc = copy(buf, size, address, size, 2)  # ACL_MEMCPY_DEVICE_TO_HOST
        if rc:
            raise RuntimeError(f"Unable to read Post CCU publication ({rc})")
        return buf

    if workers not in (6, 7):
        raise ValueError("Expected six or seven W64 prologues")
    result = []
    for lease in leases:
        # CcuResolveStatus and the W64 prologues in this lease's HBM.
        magic, sequence, error, _, reads, active = words(lease[14], 6)
        if magic != 0x4b56414643435552 or error or not sequence:
            raise AssertionError("Missing or failed Post CCU publication")
        end = workers * 144
        headers = words(lease[12], end + (2 if stripe_block is not None else 0))
        result.append(dict(sequence=sequence, reads=reads, active_workers=active,
                           worker_reads=headers[6:end:144]))
        if stripe_block is not None:
            if workers != 7 or headers[end + 1] != stripe_block:
                raise AssertionError("Device reported the wrong Post stripe_block")
            result[-1]["stripe_block"] = headers[end + 1]
    return result


def _attach_paired_headers(report, headers, previous, counts, stripe_block):
    """Link checked logical prologues to the physical streams of the seven-worker chain."""
    from b16_ccu_probe import check_post_headers, post_alignment_for_order
    check_post_headers(headers, previous, counts, bool(post_alignment_for_order(stripe_block)), 7, stripe_block)
    for index, (node, header) in enumerate(zip(report["get_nodes"], headers, strict=True)):
        if node["reads"] != header["reads"] or node["active_ccu_workers"] != header["active_workers"]:
            raise AssertionError("Profiled CCU status and device header disagree")
        logical = header["worker_reads"]
        shift = (3 * index) % 7
        node.update(sequence=header["sequence"], worker_reads=logical,
                    physical_worker_reads=logical[shift:] + logical[:shift])


def fast_post_evidence(post_state, *, paired=False):
    """Read the row publication line once, after the diagnostic replay."""
    votes = post_state[:, 26, 8:20].cpu().numpy()
    if (len(votes) not in ((16, 24, 32) if paired else (20,))
            or votes.shape != (len(votes), 12) or votes.dtype != np.int32):
        raise AssertionError("Invalid Fast Post evidence layout")
    return dict(post_commit_stamps=votes[:, :8].copy().view(np.int64), post_ub_packed=votes[:, 8:])


def check_post_carry(carry, groups, page_bases, args, alignment=POST_STRIDE, *, post_prefetch=False, paired=False):
    """Rebuild each unsent suffix from the checked, unshifted gather columns."""
    words = CARRY_WORDS if alignment == POST_STRIDE else POST7_CARRY_WORDS
    if (type(alignment) is not int or alignment not in (64, 128, POST_STRIDE, 448, 896)
            or carry.shape != (len(groups) - 1, words) or (not paired and len(groups) != 5)
            or (paired and (len(groups) not in (4, 6, 8) or alignment not in (448, 896) or not post_prefetch))):
        raise AssertionError("Incomplete Post carry chain")
    pending = np.empty((0, 2), dtype=np.uint64)
    cursor = 0
    for i, (indices, offsets, outputs) in enumerate(groups[:-1]):
        remote = page_bases[indices] - np.uint64(args[8]) + np.uint64(args[10]) + offsets.astype(np.uint64)
        local = np.uint64(args[6]) + outputs.astype(np.uint64) * np.uint64(TOKEN_BYTES)
        pairs = np.concatenate((pending, np.column_stack((remote, local))))
        issued = len(pairs) // alignment * alignment
        pending = pairs[issued:]
        if alignment == 128:
            cursor = (cursor + issued // 128 + 3) % 7
        if alignment == 128 or post_prefetch:
            # The fixed 896 layout always restarts at logical slot zero.
            # Older bank896 runs leave this reserved word unspecified.
            if int(carry[i, 1]) != cursor:
                raise AssertionError(f"Incorrect Post carry cursor after group {i + 1}")
        actual = carry[i, 8:8 + 2 * len(pending)].reshape(-1, 2)
        if int(carry[i, 0]) != len(pending) or not np.array_equal(actual, pending):
            raise AssertionError(f"Incorrect Post carry count or address pairs after group {i + 1}")


def post_prefill_layouts(counts, *, gate_experiment, prefill_whole, post_alignment):
    """A gate control must replay the same five issued lists as the live chain."""
    from b16_ccu_probe import post_partitions
    if post_alignment == 128:
        raise ValueError("Fast Post does not use prefilled GET")
    layouts = post_partitions(counts, alignment=post_alignment or POST_STRIDE)
    if gate_experiment:
        name = "aligned" if post_alignment else "rows"
        return {name: layouts[name]}
    if not prefill_whole:
        del layouts["whole"]
    return layouts


def _official_aiv_posted(before, after, reads, iterations, *, ccu_posted=0):
    """Audit the whole measurement window without host reads between graph samples."""
    if len(before) != len(after) or not before:
        raise AssertionError("Incomplete AIV queue evidence")
    total = 0
    for old, new in zip(before, after):
        magic, initialized, sq, cq, batches, error, poisoned = new
        posted, completed, active = sq - old[2], cq - old[3], batches - old[4]
        if ((magic, initialized) != (0x4B564151, 1) or error or poisoned
                or not 0 <= active <= iterations or not active <= completed <= posted
                or bool(active) != bool(posted)):
            raise AssertionError(f"Inconsistent measured AIV queue progress: {old} -> {new}")
        total += posted
    if total + ccu_posted != reads * iterations:
        raise AssertionError(f"Measured AIV posted {total} requests plus {ccu_posted} CCU, expected {reads * iterations}")
    return total


def _official_results(probe, initial_map, selected, counts, iterations, aiv_posted, headers_before):
    """Combine the final measured graph's logical-token and full live-cache proofs."""
    batch = len(counts)
    if (not probe.retained or len(probe.checks) != 1 or probe.checks[0]["counts"] != counts
            or len(probe.query_evidence[0]) != batch or any(len(row) != QUERIES for row in probe.query_evidence[0])
            or selected.shape != (batch, QUERIES, TOPK) or np.any(selected < 0)
            or np.any(selected >= initial_map.shape[1])):
        raise AssertionError("Incomplete measured or retained synthetic replay")
    rows = np.arange(batch)[:, None, None]
    cold = (initial_map[rows, selected] < 0).sum(axis=2)
    logical = hashlib.sha256()
    for qrow, cache in zip(probe.query_evidence[0], probe.cache_evidence[0], strict=True):
        for query in qrow:
            logical.update(bytes.fromhex(query["selected_sha256"]))
            logical.update(bytes.fromhex(query["logical_kv_sha256"]))
        logical.update(bytes.fromhex(cache))
    clean, retained = [], []
    if probe.uses_ccu:
        clean, retained = probe.post_headers
        if (len(clean) != batch // 4 or len(headers_before) != len(clean)
                or len(retained) != len(clean)
                or any(b["sequence"] - a["sequence"] != iterations for a, b in zip(headers_before, clean))):
            raise AssertionError("Post sequence did not advance once per measured replay")
    return dict(logical_sha256=logical.hexdigest(), counts=counts, checked_replay=iterations,
                cold_per_query=cold.tolist(), actual_miss_pct=float(cold.sum()) * 100 / selected.size,
                retained_gets=0, retained_unchanged=True, aiv_posted=aiv_posted,
                post_headers=clean, retained_headers=retained, captured_launches=probe.captured_launches)


def round_export_table(plans, ready_addresses, batch, size):
    """The kernel looks up a binding per score round but publishes per GET."""
    if len(plans) != len(ready_addresses) or len(set(ready_addresses)) != len(plans) or not plans:
        raise ValueError("Each GET must own a separate ready line")
    table, cursor = [], 0
    for plan, address in zip(plans, ready_addresses):
        if (plan.begin != cursor or not cursor < plan.end <= batch or cursor % size
                or (plan.end != batch and plan.end % size)):
            raise ValueError("CCU batches must partition the input at whole score rounds")
        table.extend([[plan.binding.data_ptr(), address] for _ in range(cursor, plan.end, size)])
        cursor = plan.end
    if cursor != batch or len({p.binding.data_ptr() for p in plans}) != len(plans):
        raise ValueError("Incomplete or aliased CCU gather table")
    return table


def check_prepared_row(raw_bases, packed, indices, offsets, outputs, page_bases, valid, output_capacity):
    """Compare the actual graph ABI against the independent logical-slot oracle."""
    if (np.any(indices < 0) or np.any(indices >= len(page_bases)) or np.any(indices >= len(valid))
            or np.any(valid[indices] == 0) or np.any(page_bases[indices] == 0)
            or np.any(page_bases[indices] > np.uint64((1 << 64) - 1 - PAGE * TOKEN_BYTES))
            or np.any(offsets < 0) or np.any(offsets % TOKEN_BYTES) or np.any(offsets >= PAGE * TOKEN_BYTES)
            or np.any(outputs < 0) or np.any(outputs >= min(output_capacity, 1 << 25))):
        raise AssertionError("Invalid prepared page, offset or output slot")
    expected = (outputs.astype(np.uint32) << 7) | (offsets // TOKEN_BYTES).astype(np.uint32)
    if not np.array_equal(raw_bases, page_bases[indices]) or not np.array_equal(packed, expected):
        raise AssertionError("Prepared CCU page or packed output differs from the original descriptor")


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
        round_index = index // batch_per_round
        group = index % groups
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
    return dict(unit="ticks", rows=rows, rounds=rounds,
                last_post=last_post - origin, cq_tail=last_cq - last_post,
                commit_tail=last_commit - last_cq, last_commit=last_commit - origin, raw=trace,
                first_wqe_to_last_cq=0)


def attach_fetch_timeline(detail, spans, receipts, first_aiv):
    origin = min(q[7] for row in detail["raw"] for q in row)
    tasks = []
    for lane, (records, receipt) in enumerate(zip(spans, receipts)):
        for phase, start, end, _ in records[:receipt[3]]:
            if phase not in (1, 2, 3, 4) or end < start:
                raise ValueError(f"Invalid Fetch trace on lane {lane}: {[phase, start, end]}")
            tasks.append(dict(aiv=first_aiv + lane, phase=phase, start=max(0, start - origin),
                              end=max(0, end - origin)))
    detail["fetch_tasks"] = tasks
    posts = [task for task in tasks if task["phase"] == 2]
    completions = [task for task in tasks if task["phase"] == 3]
    if posts and completions:
        first = min(task["start"] for task in posts)
        last = max(task["end"] for task in posts)
        cq = max(task["end"] for task in completions)
        detail.update(last_post=last, cq_tail=cq - last, commit_tail=detail["last_commit"] - cq,
                      first_wqe_to_last_cq=cq - first)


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
                             str(request), f'AIV {lane} · 请求 #{request} · tile [{task.get("tile_begin", "?")}, '
                             f'{task.get("tile_end", "?")}) · 分片开工到分数发布'))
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
            color, label = {
                1: ("#697588", "等 FIFO"),
                2: ("#9a5410", "WQE 下发"),
                3: ("#376786", "等 CQ"),
                4: ("#795495", "等下发间隔"),
            }[task["phase"]]
            if task["start"] < task["end"]:
                chart.append(bar(task["start"], task["end"], y, 14, color, label, label))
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
    probe = getattr(config, "ccu_probe", None)
    export_plan = probe is not None and probe.uses_ccu
    official = getattr(probe, "official", False)
    official_profile = getattr(probe, "official_profile", False)
    if type(official_profile) is not bool or (official_profile and not official):
        raise ValueError("Official profiling requires the synthetic comparison")
    hybrid = getattr(probe, "hybrid_tickets", 0)
    if hybrid and (not official or not export_plan or official_profile or hybrid not in (1, 2, 3, 4, 5)):
        raise ValueError("Hybrid Fetch requires a clean official comparison")
    paired = official and export_plan
    lease_rows = 4 if paired else size
    chunk_rows = getattr(probe, "chunk_rows", 0)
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

    def setup_step(name):
        if getattr(probe, "post_suite", False):
            from b16_memory import mark
            mark(name)

    setup_step("load_operator")
    bridge = ctypes.CDLL(str(config.library.resolve()))
    persistent = getattr(probe, "persistent", False)
    lookahead = getattr(probe, "resolver_lookahead", False)
    prepared = getattr(probe, "prepared_addresses", False)
    early = getattr(probe, "early_resolver_wait", False)
    split_first = getattr(probe, "split_first", False)
    mix_ccu = getattr(probe, "mix_ccu", False)
    post_ccu = getattr(probe, "post_ccu", False)
    post_stripe = getattr(probe, "post_stripe", False)
    post_chain = getattr(probe, "post_chain", False)
    fast_publish = getattr(probe, "fast_publish", False)
    post_aligned = getattr(probe, "post_aligned", False)
    post_alignment = getattr(probe, "post_alignment", POST_STRIDE if post_aligned else 0)
    stripe_block = probe.stripe_block if post_chain and getattr(probe, "stream_suite", False) else None
    gate_experiment = getattr(probe, "flow_suite", False) or getattr(probe, "scale_suite", False)
    fast_suite = getattr(probe, "fast_suite", False)
    post_prefetch = getattr(probe, "post_prefetch", False)
    combined_reset = getattr(probe, "combined_reset", False)
    ccu_workers = getattr(probe, "ccu_workers", 4)
    if official:
        from b16_ccu_probe import STAGED_ORDERS
        if (batch not in (16, 24, 32) or batch != probe.official_batch or size != 2 or lanes != 16
                or config.aic_count != 32 or not fast_suite or not probe.seed_cpu_pull
                or not probe.persistent_suite or probe.collect_diagnostics or config.warmup < 1
                or diagnostic_folder is not None or replay is not None or replay_pages is not None
                or slot_case or service_output or (not paired and probe.arm != "aiv")
                or (paired and (STAGED_ORDERS.get(probe.arm) != stripe_block or stripe_block not in (0x3B1, 0x371, 0x731)
                                or not (post_chain and post_prefetch and probe.direct_join and combined_reset
                                        and probe.post_step == 3)))):
            raise ValueError("Invalid official LIFetchV2 synthetic configuration")
        stateful = True
    if post_ccu and (not mix_ccu or lease_rows != 4):
        raise ValueError("Post CCU requires four-row MIX rounds")
    if mix_ccu and (not persistent or not lookahead or early or prepared or split_first
                    or fetch_cores != (4 if hybrid else 0 if post_ccu else 2) or config.aic_count != 32 or lanes != 16):
        raise ValueError("Invalid score, Post or resolver lane allocation for embedded CCU")
    if split_first and (not persistent or not lookahead or early or prepared or size >= batch):
        raise ValueError("Split-first needs a complete first list and an event-ordered resolver")
    independent_workers = getattr(probe, "worker_lookahead", False)
    if fast_publish and (not post_ccu or not post_stripe or not independent_workers or ccu_workers not in (6, 7)):
        raise ValueError("Fast publication requires six or seven independent striped Post workers")
    if stripe_block is not None:
        from b16_ccu_probe import post_alignment_for_order
        if ccu_workers != 7 or not fast_publish or post_alignment_for_order(stripe_block) != post_alignment:
            raise ValueError("Post order does not match the seven-worker alignment")
    if post_prefetch != (stripe_block in (0x331, 0x3B1, 0x371, 0x731)) or (post_prefetch and not fast_suite):
        raise ValueError("Fast Post requires matching private order and prefetch microcode")
    if type(post_alignment) is not int or bool(post_alignment) != post_aligned:
        raise ValueError("Inconsistent Post alignment")
    if post_aligned and (not fast_publish or not post_chain or not combined_reset
                         or (ccu_workers == 6 and (post_alignment != POST_STRIDE or probe.post_rotate))
                         or (ccu_workers == 7 and stripe_block is None)):
        raise ValueError("Aligned Post requires the fast chain, matching worker layout and combined reset")
    if post_chain and (not post_stripe or (batch != 20 and not paired) or not independent_workers or ccu_workers not in (6, 7)):
        raise ValueError("Post chain requires five striped groups on six or seven independent CCU workers")
    if combined_reset and not post_chain:
        raise ValueError("Combined reset requires the Post chain experiment")
    if early and (not lookahead or config.aic_count > 31 or not persistent):
        raise ValueError("Early publication wait requires a persistent producer and a free resolver pair")
    if independent_workers:
        # Each producer row owns [owner * output_stride, (owner + 1) * output_stride).
        # round_export_table verifies that rows belong to exactly one GET lease.
        if (not lookahead or not persistent or target_pages is not None or len(set(owners)) != batch
                or len(owners) != batch or output_stride < resident or slot_step != 1):
            raise ValueError("Independent CCU workers require disjoint linear output ranges per producer row")
    if prepared and (not lookahead or not persistent or PAGE != 128 or TOKEN_BYTES != 656):
        raise ValueError("Prepared CCU requires the persistent 128-token, 656-byte lookahead path")
    batch_reset = bool(chunk_rows) and not getattr(probe, "legacy_chunk_abi", False)
    if split_first:
        launch = bridge.lifetch_v2_launch_model_export_persistent_range
    elif persistent:
        launch = bridge.lifetch_v2_launch_model_export_persistent
    elif batch_reset:
        launch = bridge.lifetch_v2_launch_model_export_chunk
    elif chunk_rows:
        launch = bridge.lifetch_v2_launch_model_export_rounds
    else:
        launch = bridge.lifetch_v2_launch_model_export if export_plan else bridge.lifetch_v2_launch_model_fetch
    launch.argtypes = [ctypes.c_void_p] * 9 + [ctypes.c_uint32] * 8 + [ctypes.c_void_p, ctypes.c_uint32]
    if chunk_rows and not persistent:
        launch.argtypes += [ctypes.c_uint32, ctypes.c_uint32]
    if batch_reset:
        launch.argtypes += [ctypes.c_void_p]
    if split_first:
        launch.argtypes += [ctypes.c_uint32, ctypes.c_uint32]
    launch.restype = ctypes.c_int
    if mix_ccu:
        if hybrid:
            launch_mix = bridge.lifetch_v2_launch_model_hybrid_after_reset
            # Replace the persistent count-table parameter with a ticket quota.
            launch_mix.argtypes = [*launch.argtypes[:-1], ctypes.c_uint32]
            clear_mix = bridge.lifetch_v2_reset_hybrid
        else:
            launch_mix = (bridge.lifetch_v2_launch_model_export_mix_ccu_paired_after_reset if paired
                          else bridge.lifetch_v2_launch_model_export_mix_ccu_after_reset if combined_reset
                          else bridge.lifetch_v2_launch_model_export_mix_ccu)
            launch_mix.argtypes = [*launch.argtypes, ctypes.c_void_p]
            clear_mix = bridge.lifetch_v2_reset_mix_all if combined_reset else bridge.lifetch_v2_reset_mix_ccu
        launch_mix.restype = ctypes.c_int
        clear_mix.argtypes = ([ctypes.c_void_p] * 5 + [ctypes.c_uint32] * 4 if combined_reset
                              else [ctypes.c_void_p] * 3 + [ctypes.c_uint32])
        clear_mix.restype = ctypes.c_int
        if getattr(probe, "prefilled", False):
            if fast_suite or not post_stripe or ccu_workers not in (6, 7) or combined_reset != gate_experiment:
                raise ValueError("Unexpected prefilled GET topology or reset mode")
            # A prefilled lease only needs the gate reset, even when the real
            # fused graph combines its row reset with the gate reset.
            prefill_clear = bridge.lifetch_v2_reset_mix_ccu
            prefill_clear.argtypes = [ctypes.c_void_p] * 3 + [ctypes.c_uint32]
            prefill_clear.restype = ctypes.c_int
            if gate_experiment:
                if (not post_chain or not fast_publish or (post_aligned and ccu_workers != 7)
                        or (probe.post_rotate and not probe.scale_suite)):
                    raise ValueError("Gate control requires five fastchain leases")
                release_gates = bridge.lifetch_v2_release_mix_ccu
                release_gates.argtypes = [ctypes.c_void_p] * 3
                release_gates.restype = ctypes.c_int
            prefill_post = bridge.lifetch_v2_prefill_post
            prefill_post.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
            prefill_post.restype = ctypes.c_int
    copy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    copy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p,
                     ctypes.c_size_t, ctypes.c_int]
    copy.restype = ctypes.c_int
    get = kvaf.GetExecutionConfig("urma", "ccu" if export_plan else "aiv", "direct")
    put = kvaf.PutExecutionConfig("urma", "aiv")
    binary_root = config.kvaf_root / "build-npu" / "bin"

    def create_runtime(*, fused=True):
        get_kernel = binary_root / "kvaf_execute_batch_get_kernels.o"
        if export_plan:
            get_budget = probe.ccu_get_resources(kvaf, get_kernel, batch * QUERIES * TOPK)
        else:
            get_budget = kvaf.ExecutionResources(cores=fetch_cores if fused else (2 if mixed else lanes),
                                                 jettys=fetch_jettys if fused else (2 if mixed else 1),
                                                 kernel_path=str(get_kernel))
        get_resources = [(get, get_budget)]
        if hybrid:
            from b16_hybrid_resources import hybrid_get_resources
            get_resources = hybrid_get_resources(kvaf, get_kernel, get, get_budget)
        elif getattr(probe, "frozen_ledger", None) is not None:
            direct_aiv = kvaf.GetExecutionConfig("urma", "aiv", "direct")
            direct_budget = kvaf.ExecutionResources(cores=4, jettys=1, max_inflight_total=1280,
                                                    request_capacity=65536, kernel_path=str(get_kernel))
            get_resources.append((direct_aiv, direct_budget))
        return kvaf.NpuRuntime(
            batch_get_token_bytes=TOKEN_BYTES, batch_get_tokens_per_block=PAGE,
            device_id=config.device, transport_mode="urma", default_get=get, default_put=put,
            get_resources=get_resources,
            put_resources=[(put, kvaf.ExecutionResources(
                cores=lanes, jettys=1, kernel_path=str(binary_root / "kvaf_execute_batch_put_kernels.o")))],
        )

    def upload_pages(runtime):
        setup_step("peer_link")
        runtime.link_to(config.kvaf_server)
        setup_step("peer_allocate")
        runtime.initialize((page_count + 2) * block_bytes, block_bytes)
        setup_step("fixture_upload")
        def source_batch(keys):
            if replay is None:
                return source, [key * block_bytes for key in keys]
            data = torch.from_numpy(replay_pages.page_payload(keys)).to(device)
            return data, [i * block_bytes for i in range(len(keys))]

        if getattr(probe, "seed_cpu_pull", False):
            from ragged_seed import upload_pages as upload_replay_pages
            if official:
                page_data = raw_payload.numpy().reshape(page_count, block_bytes)
                fill = page_data.__getitem__
            elif replay is not None and replay_pages is not None:
                fill = replay_pages.page_payload
            else:
                raise ValueError("The B16 CPU Pull seed requires replay pages")
            upload_replay_pages(torch, kvaf, runtime, stream, device, page_count, block_bytes, fill)
            if getattr(probe, "stream_suite", False):
                from b16_memory import peer_numa
                peer_numa()
        else:
            upload_kv_pages(runtime, stream, page_count, block_bytes, source_batch)
        return runtime.prepare_access_table(list(range(page_count)))

    def request_table(runtime, table):
        view = runtime.access_table_view(table, device="npu")
        valid = None
        if replay is not None:
            published = replay.logical_address_valid[:, ::PAGE].reshape(-1)
            valid = torch.from_numpy(published).to(device=device, dtype=view.valid.dtype)
        return gather_access_table(view, page_ids, valid=valid)

    setup_step("create_runtime")
    runtime = create_runtime()
    if (hybrid or not export_plan) and not callable(getattr(runtime, "get_graph_urma_resources", None)):
        raise RuntimeError("Use the KVAF build with KVIP's URMA graph-resource binding")
    lease = table = graph = pipeline = hybrid_fetch = None
    lease_stream = stream
    cleanup_safe = True
    try:
        if replay is None:
            raw_payload = torch.randint(0, 256, (history, TOKEN_BYTES), dtype=torch.uint8)
            source = None if official else raw_payload.to(device)
            payload = raw_payload.unsqueeze(0).expand(batch, -1, -1)
            page_ids = torch.arange(pages, device=device).expand(batch, pages)
        else:
            payload = ReplayPayload(torch, replay_pages)
            setup_step("page_ids_h2d")
            page_ids = torch.from_numpy(replay_pages.page_indices.astype(np.int64)).to(device)
        table = upload_pages(runtime)
        expanded = request_table(runtime, table)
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
            base = owners[row] * output_stride
            output[base * slot_step:(base + count) * slot_step:slot_step].copy_(payload[row, ids].to(device))
            if tail_capacity:
                tail_tokens = torch.arange(tail_begin, tail_end)
                tail_slots = (base + resident + tail_tokens % tail_capacity).to(device)
                output[tail_slots * slot_step] = payload[row, tail_tokens].to(device)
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

        fetch_binding = None
        if not export_plan:
            lease = runtime.begin_get_graph(get, output, 1, stream)
            resources = runtime.get_graph_urma_resources(lease)
            fetch = FetchWorkspace(torch, batch, fetch_cores, device)
            fetch_binding = fetch.bind(torch, resources, output, config.fetch_inflight_total,
                                      config.fetch_pipeline_depth, config.fetch_submit_gap_ticks)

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
        if official:
            from b16_ccu_probe import digest_arrays
            # Capture raw bytes for FP8/BF16 as well as the page table, lengths and DDR payload.
            operands = ("query", "key", "weights", "qscale", "kscale", "qlength", "klength", "page_table", "payload")
            input_hash = digest_arrays((name, t.contiguous().view(torch.uint8).cpu().numpy())
                                       for name, t in zip(operands, (*inputs[:8], raw_payload), strict=True))
            initial_hash = digest_arrays((name, t.cpu().numpy()) for name, t in
                                         (("forward", initial_map), ("inverse", initial_inverse), ("lru", lru)))
        work = (mapping, lru, pending, tokens, destinations, slots, status, misses, addresses, inverse)
        binding = words([*(tensor.data_ptr() for tensor in inputs), query_ends.data_ptr() if query_ends is not None else 0,
                         *(tensor.data_ptr() for tensor in work),
                         0, 0,
                         post_state.data_ptr(), 0,
                         TOKEN_BYTES | (output_stride << 32), resident | (lru_count << 32),
                         candidate_bitmap.data_ptr() if candidate_bitmap is not None else 0,
                         row_owners.data_ptr() if row_owners is not None else 0,
                         tail_bounds.data_ptr() if tail_bounds is not None else 0, slot_step])

        gather_plans = []
        round_bindings = None
        round_ready = None
        ready_addresses = []
        using_prepared = False
        post_leases = None
        direct_join = getattr(probe, "direct_join", False)
        if direct_join and (stripe_block is None or not gate_experiment or not independent_workers):
            raise ValueError("Direct join requires a seven-worker gated Post chain")
        if prepared:
            if (expanded.addresses.element_size() != 8 or expanded.valid.element_size() != 1
                    or not expanded.addresses.is_contiguous() or not expanded.valid.is_contiguous()
                    or expanded.addresses.numel() != expanded.valid.numel()
                    or expanded.addresses.numel() != batch * pages or output.numel() // TOKEN_BYTES > 1 << 25):
                raise ValueError("Invalid prepared CCU address table or output capacity")
            # These independent snapshots are for checks outside the timed graph.
            oracle_bases = expanded.addresses.cpu().numpy().view(np.uint64).reshape(-1)
            oracle_valid = expanded.valid.cpu().numpy().reshape(-1)
        if export_plan or mixed or slot_case in {"owner_interleaved", "abc_without_ddr"} or getattr(config, "follower_gather", False):
            layer_groups, owner_group = (1, 0) if export_plan else (8, 2)
            if chunk_rows and chunk_rows % size:
                raise ValueError("CCU chunks must contain whole score rounds")
            ranges = probe.export_ranges(batch) if export_plan else [(0, batch)]
            if post_aligned:
                if list(ranges) != [(i, i + 4) for i in range(0, batch, 4)]:
                    raise ValueError("Aligned Post needs all sixteen Post lanes at each group boundary")
                # Separate, cache-line aligned boundaries. Keep the storage
                # live through capture, replay, the retained-cache check and profiling.
                carry_words = POST7_CARRY_WORDS if ccu_workers == 7 else CARRY_WORDS
                carry = torch.zeros((len(ranges) - 1, carry_words), dtype=torch.int64, device=device)
                if carry.data_ptr() % 64 or not carry.is_contiguous():
                    raise ValueError("Misaligned Post carry storage")
                boundaries = [0, *(row.data_ptr() for row in carry.unbind()), 0]
                carry_bases = expanded.addresses.cpu().numpy().view(np.uint64).reshape(-1)
            for index, (begin, end) in enumerate(ranges):
                capacity = (end - begin) * QUERIES * TOPK
                if prepared:
                    # The ordinary eager warmup sees two int32 columns. The
                    # graph lease reuses this contiguous storage as one u64 column.
                    backing = scratch((2 * capacity,))
                    columns = (backing[:capacity], backing[capacity:], scratch((capacity,)), scratch((1,)))
                else:
                    backing = None
                    columns = (scratch((capacity,)), scratch((capacity,)), scratch((capacity,)), scratch((1,)))
                output_capacity = output.numel() // TOKEN_BYTES
                if fast_publish:
                    output_capacity |= FAST_PUBLISH_FLAG
                if post_aligned:
                    output_capacity |= POST_ALIGNED_FLAG
                if getattr(probe, "unordered_rows", False):
                    # The opt-in flag occupies bit 63 of the uint64 binding word.
                    output_capacity -= 1 << 63
                descriptor = words([*(column.data_ptr() for column in columns),
                                    capacity | (layer_groups << 32), owner_group | (pages << 32),
                                    *([output_capacity] if export_plan else []),
                                    *(boundaries[index:index+2] if post_aligned else [])])
                gather_plans.append(SimpleNamespace(begin=begin, end=end, capacity=capacity,
                                                    columns=columns, binding=descriptor, backing=backing))
        if persistent:
            if chunk_rows != lease_rows:
                raise ValueError("The atomic producer unit must match the export lease")
            # Keep each device-ready flag and its optional release timestamp on a private cache line.
            # Early resolvers stamp entry and acquisition on a separate line in diagnostic replays.
            # Match the clear size across the lookahead control and all targeted candidates.
            ready_line_words = 32 if getattr(probe, "targeted", False) or early or mix_ccu else 16
            round_ready = torch.zeros((len(gather_plans), ready_line_words), dtype=torch.int64, device=device)
            ready_addresses = [round_ready[i].data_ptr() for i in range(len(gather_plans))]
            round_bindings = words(round_export_table(gather_plans, ready_addresses, batch, size))
            if paired:
                # Eager persistent launch takes a binding per two-row score round.
                # The paired embedded ABI takes one per four-row lease instead.
                paired_bindings = words(round_export_table(gather_plans, ready_addresses, batch, lease_rows))
            if mix_ccu:
                from b16_ccu_pipeline import MIX_ARGS
                if any(plan.begin != i * lease_rows or plan.end != min(batch, (i + 1) * lease_rows)
                       for i, plan in enumerate(gather_plans)):
                    raise ValueError("Embedded resolution needs one list per export lease")
                mix_args = torch.zeros((len(gather_plans), MIX_ARGS.size // 8), dtype=torch.int64, device=device)

        row_count_pointers = None
        if batch_reset:
            addresses_by_row = [0] * batch
            for plan in gather_plans:
                addresses_by_row[plan.begin] = plan.columns[3].data_ptr()
            row_count_pointers = words(addresses_by_row)

        # Restore destination contents outside the event pair. The bound HBM buffer
        # and all per-chunk descriptors must outlive their captured graph leases.
        bound_output, bound_selected, bound_slots = output, selected, slots
        initial_output = output.clone() if probe is not None and not official else None
        captured_launches = None

        if split_first:
            if (gather_plans[0].begin, gather_plans[0].end) != (0, size):
                raise ValueError("The first MIX must publish exactly one complete GET list")
            mix_ranges = [(0, size), (size, batch)]
        elif persistent or not export_plan:
            mix_ranges = [(0, batch)]
        else:
            mix_ranges = [(plan.begin, plan.end) for plan in gather_plans]

        def produce(index, on_stream, *, embedded=False):
            model = (model_query.data_ptr(), model_weights.data_ptr(), model_scale.data_ptr(),
                     model_pages.data_ptr(), model_sources.data_ptr(), model_weights.stride(0),
                     model_pages.stride(0)) if owner_state is not None else (None,) * 5 + (32, 0)
            plan = gather_plans[index] if gather_plans else None
            rounds = ()
            if chunk_rows and not persistent:
                rounds = (plan.begin // size, (plan.end - plan.begin + size - 1) // size)
            if row_count_pointers is not None:
                rounds += (row_count_pointers.data_ptr(),)
            if split_first:
                begin, end = mix_ranges[index]
                rounds += (begin // size, (end - begin + size - 1) // size)
            if embedded:
                rounds += (mix_args.data_ptr(),)
            descriptor = round_bindings if persistent else (plan.binding if plan else None)
            if embedded and paired:
                descriptor = paired_bindings
            if embedded and hybrid:
                descriptor, rounds = hybrid_binding, (hybrid,)
            submit_model = launch_mix if embedded else launch
            code = submit_model(
                on_stream.npu_stream, binding.data_ptr(), descriptor.data_ptr() if descriptor is not None else None,
                owner_state.data_ptr() if owner_state is not None else None,
                *model, 2, batch, size, history, config.aic_count, lanes,
                fetch_binding.data_ptr() if fetch_binding is not None else None, fetch_cores, *rounds)
            if code:
                raise RuntimeError(f"LIFetchV2 launch failed ({code}), chunk={index}")
            if captured_launches is not None:
                captured_launches["mix"].append(list(mix_ranges[index]))

        def consume(index, on_stream, graph_lease):
            indices, byte_offsets, output_indices, count = gather_plans[index].columns
            runtime.batch_get(expanded.addresses, expanded.valid, indices, byte_offsets, count,
                              output_indices, bound_output, stream=on_stream, synchronize=not graph_lease,
                              execution=get, graph_lease=graph_lease)
            if captured_launches is not None:
                captured_launches["ccu_get"].append([gather_plans[index].begin, gather_plans[index].end])

        def submit(on_stream):
            # Prime the runtime and check descriptors before graph capture. Complete
            # each eager GET before reusing transport resources for the next chunk.
            if persistent:
                round_ready.zero_()
                for index in range(len(mix_ranges)):
                    produce(index, on_stream)
                for index in range(len(gather_plans)):
                    setup_step(f"eager_get_{index}")
                    consume(index, on_stream, 0)
                return
            for index in range(len(gather_plans) if export_plan else 1):
                produce(index, on_stream)
                if export_plan:
                    consume(index, on_stream, 0)

        def begin_ccu_leases(plans=None):
            nonlocal lease, lease_stream, pipeline
            if plans is None:
                plans = gather_plans
            if chunk_rows:
                from b16_ccu_pipeline import CcuPipeline
                lease_stream = capture if probe.serial_chunks or direct_join else torch.npu.Stream(device=device)
                # Striped workers use this stream only to fork from the gate reset.
                # The actual address resolution remains inside the 16 Post lanes.
                fork = lookahead and (not mix_ccu or (post_stripe and independent_workers))
                resolver = torch.npu.Stream(device=device) if fork else None
                pipeline = CcuPipeline(runtime, get, bound_output, lease_stream,
                                       [plan.capacity for plan in plans], serial=probe.serial_chunks,
                                       resolver_stream=resolver, prepared_addresses=prepared,
                                       ready_words=round_ready.unbind() if early else None,
                                       mix_ccu=mix_ccu, post_ccu=post_ccu, post_stripe=post_stripe,
                                       ccu_workers=ccu_workers, direct_join=direct_join, paired=paired)
                pipeline.prepare()
            elif export_plan:
                lease_stream = capture
                lease = runtime.begin_get_graph(get, bound_output, gather_plans[0].capacity, capture)

        def reset_mix_gates(on_stream):
            if combined_reset:
                reset_table = fetch_binding if hybrid else row_count_pointers
                code = clear_mix(on_stream.npu_stream, binding.data_ptr(), reset_table.data_ptr(),
                                 mix_args.data_ptr(), round_ready.data_ptr(), batch, lease_rows, history, config.aic_count)
            else:
                code = clear_mix(on_stream.npu_stream, mix_args.data_ptr(), round_ready.data_ptr(), len(gather_plans))
            if code:
                raise RuntimeError(f"LIFetchV2 CCU gate reset launch failed ({code})")

        def install_mix_args(*, profiling, plans=None):
            nonlocal post_leases
            # The SDK fixes descriptor addresses and status slots during capture.
            # Refresh them once for each new graph before any replay can run.
            if plans is None:
                plans = gather_plans
            blob = pipeline.mix_snapshot([plan.columns for plan in plans], profiling=profiling,
                                         post_aligned=post_aligned)
            if stripe_block is not None:
                apply_post_order(blob, stripe_block, paired=paired)
            if post_chain and fast_publish:
                post_leases = list(MIX_ARGS.iter_unpack(blob))
                if hybrid:
                    hybrid_fetch.check_mix(post_leases, expanded)
            host_args = torch.from_numpy(np.frombuffer(blob, dtype=np.int64))
            mix_args[:len(plans)].copy_(host_args.reshape(len(plans), -1))
            stream.synchronize()

        def submit_prepared(on_stream):
            if persistent:
                clear = partial(reset_mix_gates, on_stream) if mix_ccu else round_ready.zero_
                pipeline.submit_persistent(on_stream, clear, partial(produce, 0, embedded=mix_ccu), consume, ready_addresses,
                                           launch_tail=partial(produce, 1) if split_first else None)
            elif pipeline is not None:
                pipeline.submit(on_stream, produce, consume, capture=True, serial=probe.serial_chunks)
            else:
                produce(0, on_stream)
                if export_plan:
                    consume(0, on_stream, lease)

        def check_ccu_leases():
            if pipeline is not None:
                pipeline.check()
            elif export_plan:
                runtime.check_batch_get_status(lease_stream, graph_lease=lease)

        def ccu_profile_nodes():
            if not export_plan:
                return []
            ids = pipeline.leases if pipeline is not None else (lease,)
            return [(plan.begin, plan.end, item) for plan, item in zip(gather_plans, ids)]

        def end_ccu_leases(discard_result=True):
            nonlocal pipeline, lease
            if pipeline is not None:
                pipeline.close(discard_result=discard_result)
                pipeline = None
            elif export_plan and lease is not None:
                runtime.end_get_graph(lease, lease_stream, discard_result=discard_result)
                lease = None

        def reset():
            if initial_output is not None:
                output.copy_(initial_output)
            if owner_state is None:
                mapping.copy_(initial_map_device)
                inverse.copy_(initial_inverse_device)
            else:
                for row, owner in enumerate(owners):
                    mapping[owner, :history].copy_(initial_map_device[row])
                    inverse[owner, :resident].copy_(initial_inverse_device[row])

        def check_status(phase, *, diagnostic=False):
            counts = misses[:, 0].cpu().tolist()
            states = status[:, 0].cpu().tolist()
            receipts = fetch.completion[:, 1:3].cpu().tolist() if diagnostic else []
            if any(states):
                lanes_state = post_state[:, :QUERIES, 1:4].cpu().tolist()
                details = [dict(request=row + 1, lanes=lanes_state[row],
                                fetch=receipts)
                           for row, value in enumerate(states) if value]
                print(f"LIFetchV2 {phase} failure. All failed lanes: {details}")
                raise RuntimeError(f"LIFetchV2 {phase} row status={states}, misses={counts}")
            if diagnostic and (any(error for error, _ in receipts) or
                               sum(reads for _, reads in receipts) != sum(counts)):
                raise AssertionError(f"LIFetchV2 {phase} Fetch receipts {receipts} disagree with row counts {counts}")
            return counts

        def validate_gather(counts, *, fresh=False):
            if not gather_plans:
                return
            if persistent and round_ready[:, 0].cpu().tolist() != [1] * len(gather_plans):
                raise AssertionError("Persistent producer did not publish all round lists")
            unordered = getattr(probe, "unordered_rows", False)
            publication = post_state[:, 26, 1:4].cpu().numpy() if unordered else None
            logical_tokens = tokens.cpu().reshape(batch, -1)
            local_slots = destinations.cpu().reshape(batch, -1)
            carry_groups = []
            for plan in gather_plans:
                if using_prepared:
                    raw_bases = plan.backing.cpu().numpy().view(np.uint64)
                    packed = plan.columns[2].cpu().numpy().view(np.uint32)
                    total = plan.columns[3].cpu()
                else:
                    indices, offsets, outputs, total = (column.cpu() for column in plan.columns)
                length = int(total[0])
                if not 0 <= length <= plan.capacity or length != sum(counts[plan.begin:plan.end]):
                    raise AssertionError(f"incorrect descriptor count for rows {plan.begin}:{plan.end}")
                if fresh and using_prepared and (np.any(raw_bases[length:] != np.iinfo(np.uint64).max)
                                                or np.any(packed[length:] != np.iinfo(np.uint32).max)):
                    raise AssertionError("Prepared CCU gather wrote past its published count")
                if fresh and not using_prepared and any(bool((column[length:] != -1).any()) for column in (indices, offsets, outputs)):
                    raise AssertionError("follower Gather exceeded its effective count")
                if unordered:
                    probe.check_row_publication(publication[plan.begin:plan.end], counts[plan.begin:plan.end],
                                                unordered=True)
                at = 0
                for row in range(plan.begin, plan.end):
                    if unordered:
                        at = int(publication[row, 0])
                    count = counts[row]
                    active = slice(at, at + count)
                    token = logical_tokens[row, :count]
                    slot = local_slots[row, :count]
                    expected = ((owners[row] * layer_groups + owner_group) * pages + token // PAGE,
                                (token % PAGE) * TOKEN_BYTES,
                                (physical_slots(row, slot.long()) * slot_step).to(torch.int32))
                    if using_prepared:
                        check_prepared_row(raw_bases[active], packed[active], *(x.numpy() for x in expected),
                                           oracle_bases, oracle_valid, output_capacity)
                    elif any(not torch.equal(values[active], want)
                             for values, want in zip((indices, offsets, outputs), expected)):
                        raise AssertionError(f"row {row} has incorrect follower Gather descriptors")
                    at += count
                if post_aligned and post_leases is not None:
                    carry_groups.append(tuple(col[:length].numpy() for col in (indices, offsets, outputs)))
            if carry_groups:
                check_post_carry(carry.cpu().numpy().view(np.uint64), carry_groups, carry_bases, post_leases[0],
                                 post_alignment, post_prefetch=post_prefetch, paired=paired)

        with config.library.open("rb") as library:
            digest = hashlib.file_digest(library, "sha256").hexdigest()
        if probe is not None:
            print(f"LIFetchV2 library={config.library.resolve()} sha256={digest} "
                  f"arm={probe.arm} first_round_score_aics={config.aic_count} first_round_score_aivs={2 * config.aic_count} "
                  f"later_score_aics={config.aic_count - (lanes + fetch_cores) // 2} "
                  f"later_score_aivs={2 * config.aic_count - lanes - fetch_cores} post_aivs={lanes} "
                  f"reserved_idle_aivs={fetch_cores if export_plan and not mix_ccu else 0} "
                  f"fetch_aivs={0 if export_plan and not hybrid else fetch_cores} "
                  f"ccu_resolver_aivs={2 if export_plan and not post_ccu else 0}")
        else:
            print(f"Running LIFetchV2, library={config.library.resolve()}, sha256={digest}, "
                  f"BS={batch}, first-round score AICs={config.aic_count}, "
                  f"later score AICs={config.aic_count - lanes // 2 - (fetch_cores + 1) // 2}, post AIVs={lanes}, "
                  f"Fetch AIVs={fetch_cores}, Jettys per AIV={fetch_jettys}, in-flight limit={config.fetch_inflight_total}, "
                  f"pipeline depth={config.fetch_pipeline_depth}, submit gap={config.fetch_submit_gap_ticks} ticks")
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
        setup_step("eager_verified")
        if prepared:
            # The compact ABI is opt-in and graph-only. Prime the SDK using
            # ordinary indices first, then verify the new producer before DMA.
            using_prepared = True
            for plan in gather_plans:
                plan.backing.fill_(-1)
                plan.columns[2].fill_(-1)
                plan.binding = words([*(column.data_ptr() for column in plan.columns),
                                      plan.capacity | (layer_groups << 32), owner_group | (pages << 32),
                                      output_capacity | PREPARED_ADDRESS_FLAG, expanded.addresses.data_ptr(),
                                      expanded.valid.data_ptr(), expanded.addresses.numel()])
            round_bindings = words(round_export_table(gather_plans, ready_addresses, batch, size))
            reset()
            round_ready.zero_()
            produce(0, stream)
            stream.synchronize()
            if check_status("prepared descriptor preflight") != first_counts:
                raise AssertionError("Prepared CCU changed per-row misses before capture")
            validate_gather(first_counts, fresh=True)
        if hybrid:
            # Keep the eager SDK priming above an ordinary, independently
            # checked export. Only the captured graph uses the split FIFO.
            from b16_hybrid_resources import HybridFetchLease
            hybrid_fetch = HybridFetchLease(kvaf, runtime, output, stream)
            resources = hybrid_fetch.open(copy)
            fetch = FetchWorkspace(torch, batch, fetch_cores, device)
            fetch_binding = fetch.bind(torch, resources, output, config.fetch_inflight_total,
                                       config.fetch_pipeline_depth, config.fetch_submit_gap_ticks)
            hybrid_binding = words([mix_args.data_ptr(), round_ready.data_ptr(), 0])
        setup_step("capture")
        capture = torch.npu.Stream(device=device)
        begin_ccu_leases()
        graph = torch.npu.NPUGraph()
        reset()
        stream.synchronize()
        if getattr(probe, "persistent_suite", False):
            captured_launches = dict(mix=[], ccu_get=[])
        with torch.npu.graph(graph, stream=capture):
            submit_prepared(capture)
        capture.synchronize()
        if mix_ccu:
            install_mix_args(profiling=False)
        if captured_launches is not None:
            expected_gets = [[p.begin, p.end] for p in gather_plans] if export_plan else []
            expected_mix = [list(span) for span in mix_ranges]
            if captured_launches != dict(mix=expected_mix, ccu_get=expected_gets):
                raise AssertionError(f"Captured graph topology differs from plan: {captured_launches}")
            probe.captured_launches = captured_launches
            if stripe_block is not None:
                probe.captured_direct_join = pipeline.consumer.npu_stream == capture.npu_stream
                if probe.captured_direct_join != direct_join:
                    raise AssertionError("Post chain captured on an unexpected join stream")
            print(f"CAPTURE arm={probe.arm} mix={captured_launches['mix']} ccu_get={captured_launches['ccu_get']} "
                  f"resolver_lookahead={lookahead} prepared_addresses={prepared}")
            captured_launches = None
        setup_step("graph_warmup")
        # The direct path removes the outer join event. Bound the actual
        # replay stream after submission, outside both timing events.
        replay_fence = pipeline.synchronize_replay if direct_join else None
        for _ in range(config.warmup):
            reset()
            graph.replay()
            if replay_fence:
                replay_fence(stream)
            else:
                stream.synchronize()
        def read_fetch_queues():
            # The timed Fetch path publishes transport cursors without enabling Post tracing.
            length = fetch_cores * fetch_jettys * 64
            buffer = ctypes.create_string_buffer(length)
            rc = copy(buffer, length, resources["device_queue_state"], length, 2)
            if rc:
                raise RuntimeError(f"Unable to read the AIV transport queues ({rc})")
            return [struct.unpack_from("<IIQQQQQ", buffer, offset) for offset in range(0, length, 64)]

        previous_queues = read_fetch_queues() if probe is not None and (hybrid or not export_plan) else None
        if hybrid:
            before_issues = round_ready[:, 16].cpu().tolist()
            hybrid_proof = {}
        headers_before = read_post_headers(copy, post_leases, ccu_workers, stripe_block) if paired else None
        aiv_posted = 0

        def check_probe_step(step, inspector=probe):
            nonlocal previous_queues, aiv_posted, before_issues
            completed = None
            check_ccu_leases()
            counts = check_status("retained replay" if step is None else f"probe replay {step + 1}")
            ccu_posted = 0
            if hybrid:
                from b16_hybrid_audit import inspect_split
                stamps = round_ready.cpu().tolist()
                split = inspect_split(counts, hybrid, fetch.fifo[:, 0].cpu().tolist(), stamps, before_issues,
                                      [int(plan.columns[3].item()) for plan in gather_plans],
                                      config.iterations if step is not None else 1)
                before_issues = [stamp[16] for stamp in stamps]
                ccu_posted = split["ccu_posted"]
                if step is not None:
                    hybrid_proof.update(split)
                elif ccu_posted:
                    raise AssertionError("CCU posted reads during all-hit replay")
            if previous_queues is not None:
                current_queues = read_fetch_queues()
                if official and step is not None:
                    aiv_posted = _official_aiv_posted(previous_queues, current_queues, sum(counts), config.iterations,
                                                       ccu_posted=ccu_posted)
                else:
                    probe.check_fetch_queues(previous_queues, current_queues, sum(counts))
                completed = sum(row[3] - old[3] for row, old in zip(current_queues, previous_queues))
                previous_queues = current_queues
            if hybrid:
                from b16_ccu_probe import check_post_headers
                headers = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                from b16_hybrid_audit import ccu_counts
                selected_counts = ccu_counts(split["ticket_counts"], hybrid)
                previous = probe.post_headers[-1] if probe.post_headers else None
                check_post_headers(headers, previous, selected_counts, False, ccu_workers, stripe_block)
                probe.post_headers.append(headers)
            elif export_plan:
                validate_gather(counts)
                if post_leases is not None:
                    from b16_ccu_probe import check_post_headers
                    published_headers = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                    previous = probe.post_headers[-1] if probe.post_headers else None
                    check_post_headers(published_headers, previous, counts, post_aligned, ccu_workers, stripe_block)
                    probe.post_headers.append(published_headers)
                published = post_state[:, 26, 1:4].cpu().numpy()
                for plan in gather_plans:
                    probe.check_row_publication(published[plan.begin:plan.end], counts[plan.begin:plan.end],
                                                unordered=probe.unordered_rows)
            ordered = output_rows.long() if service_output else None
            picked = logical_out.cpu()[ordered].reshape(batch, QUERIES, TOPK) if service_output else selected.cpu()
            placed = lru_out.cpu()[ordered].reshape(batch, QUERIES, TOPK) if service_output else slots.cpu()
            if not official:  # The synthetic score-multiset oracle runs below, after graph timing.
                replay.validate_topk(picked.numpy())
            inspector.check_replay(step, picked, placed, mapping, inverse, output, counts,
                                   payload, physical_slots, torch, resident)
            return completed

        step_index = 0

        def restore_for_sample():
            nonlocal step_index
            step_index += 1
            reset()
            if getattr(probe, "hybrid_suite", False) and step_index == config.iterations:
                # Both arms clear the free suffix outside the final event pair.
                # Otherwise missing GETs can inherit correct bytes from warmup.
                output.view(batch, output_stride, TOKEN_BYTES)[:, max_seeded_slots:].zero_()

        times = replay_graph_samples(torch, graph, stream, restore_for_sample, config.iterations,
                                     validate_step=check_probe_step if probe is not None and not official else None,
                                     replay_fence=replay_fence)

        counts = check_status("measured replay")
        if official:
            if counts != first_counts:
                raise AssertionError("Eager and measured synthetic miss counts differ")
            check_probe_step(0)
        else:
            validate_gather(counts)
        if stateful:
            # A stale replay of the previous CCU list would otherwise rewrite the
            # same bytes. GET is the only writer of this buffer. Inverting it on
            # both sides makes any such write visible to the original byte oracle.
            if probe is not None:
                output.bitwise_not_()
            graph.replay()
            if replay_fence:
                replay_fence(stream)
            else:
                stream.synchronize()
            if probe is not None:
                output.bitwise_not_()
            retained = check_status("retained-cache replay")
            if any(retained):
                raise AssertionError("V2 fetched tokens again after committing the first replay")
            if probe is not None:
                check_probe_step(None)
            else:
                validate_gather(retained)
        # Keep the primary ten samples and the all-hit replay untouched. Only
        # the extra control varies credits, then restores the original binding.
        if getattr(probe, "stream_suite", False) and not export_plan and not fast_suite:
            from b16_transport_probe import measure_aiv_budgets
            limited = fetch.bind(torch, resources, output, 896, config.fetch_pipeline_depth,
                                 config.fetch_submit_gap_ticks)
            probe.aiv_budgets = measure_aiv_budgets(
                torch, graph, stream, reset, fetch_binding, limited, probe, check_probe_step)
        collect_diagnostics = getattr(probe, "collect_diagnostics", False)
        if collect_diagnostics:
            graph.reset()
            graph = None
            if export_plan:
                # KVAF fixes the profiling mode when a graph lease is prepared.
                # In the Post comparison the isolated producer must still write
                # the same descriptor lists. Keep its clean graph allocations
                # alive until that control finishes, without scheduling any GET.
                isolate_producer = probe.root_cause and not fast_suite
                isolated_mix = mix_ccu and getattr(probe, "post_suite", False) and isolate_producer
                if not isolated_mix:
                    end_ccu_leases(discard_result=True)
                if isolate_producer:
                    # Isolate score, Post and descriptor publication using the exact
                    # launch topology. No GET is issued in this separate control.
                    reset()
                    stream.synchronize()
                    graph = torch.npu.NPUGraph()
                    with torch.npu.graph(graph, stream=capture):
                        if isolated_mix:
                            reset_mix_gates(capture)
                        elif persistent:
                            round_ready.zero_()
                        for index in range(len(mix_ranges)):
                            produce(index, capture, embedded=isolated_mix)
                    capture.synchronize()
                    for _ in range(config.warmup):
                        reset()
                        graph.replay()
                        stream.synchronize()

                    def check_producer_step(step):
                        if isolated_mix:
                            check_ccu_leases()
                        producer_counts = check_status(f"producer-only replay {step + 1}")
                        if producer_counts != counts:
                            raise AssertionError("Producer-only replay generated different per-row misses")
                        validate_gather(producer_counts)
                        for plan in gather_plans:
                            probe.check_row_publication(post_state[plan.begin:plan.end, 26, 1:4].cpu().numpy(),
                                                        producer_counts[plan.begin:plan.end],
                                                        unordered=probe.unordered_rows)

                    producer_times = replay_graph_samples(torch, graph, stream, reset, config.iterations,
                                                          validate_step=check_producer_step)
                    probe.producer_only = dict(timing=timing_summary(producer_times))
                    if getattr(probe, "post_suite", False):
                        probe.producer_only["embedded_descriptors"] = isolated_mix
                    graph.reset()
                    graph = None
                    if getattr(probe, "prefilled", False):
                        from b16_transport_probe import freeze_post, load_post_columns, measure_prefilled_post
                        frozen = freeze_post(torch, expanded, output, gather_plans, counts, payload, pages,
                                             probe.post_ledger)
                    if isolated_mix:
                        end_ccu_leases(discard_result=True)
                    if getattr(probe, "prefilled", False):
                        # Only the independent-worker graph can use one lease.
                        # Keep its full SDK capacity, including unused entries.
                        gate_control = (torch.zeros(16, dtype=torch.int64, device=device)
                                        if gate_experiment else None)

                        def clear_frozen_gates():
                            if gate_experiment and prefill_clear(capture.npu_stream, mix_args.data_ptr(),
                                                                round_ready.data_ptr(), 5):
                                raise RuntimeError("CCU gate control reset launch failed")

                        def release_frozen_gates(on_stream):
                            if gate_experiment and release_gates(on_stream.npu_stream, mix_args.data_ptr(),
                                                                 gate_control.data_ptr()):
                                raise RuntimeError("CCU gate control release launch failed")

                        layouts = post_prefill_layouts(counts, gate_experiment=gate_experiment,
                                                       prefill_whole=probe.prefill_whole,
                                                       post_alignment=post_alignment)
                        for layout, lengths in layouts.items():
                            groups = len(lengths)
                            plans = gather_plans[:groups]
                            begin_ccu_leases(plans)
                            graph = torch.npu.NPUGraph()
                            with torch.npu.graph(graph, stream=capture):
                                pipeline.submit_persistent(capture, clear_frozen_gates, release_frozen_gates,
                                                           consume, ready_addresses[:groups])
                            capture.synchronize()
                            install_mix_args(profiling=False, plans=plans)
                            reset()
                            load_post_columns(torch, plans, lengths, frozen[0])
                            # Only touch the active leases. The remaining slots
                            # may still hold stale pointers from the last graph.
                            rc = prefill_clear(stream.npu_stream, mix_args.data_ptr(), round_ready.data_ptr(), groups)
                            if not rc:
                                rc = prefill_post(stream.npu_stream, mix_args.data_ptr(), groups)
                            if rc:
                                raise RuntimeError(f"CCU prefill launch failed ({rc}), groups={groups}")
                            stream.synchronize()
                            check_ccu_leases()
                            if stripe_block is not None:
                                from b16_ccu_probe import check_post_headers
                                frozen_headers = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                                check_post_headers(frozen_headers, None, counts, post_aligned, ccu_workers, stripe_block)
                            control = measure_prefilled_post(
                                torch, graph, stream, output, lengths, counts, frozen, check_ccu_leases,
                                config.warmup, config.iterations, gate_control=gate_control,
                                replay_fence=pipeline.synchronize_replay if direct_join else None)
                            if gate_experiment or layout == "rows":
                                probe.transport_probe = control
                            else:
                                probe.transport_probe[layout] = control
                            graph.reset()
                            graph = None
                            end_ccu_leases(discard_result=True)
                        del frozen

        def profiled_replays():
            """Capture a separate trace graph. The SDK fixes profile mode when allocating a lease."""
            nonlocal graph
            from b16_stage_diagnostics import diagnostic_report, print_diagnostic

            if export_plan:
                runtime.start_batch_get_kernel_profile(execution=get)
                begin_ccu_leases()
            post_trace = torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device)
            binding[POST_TRACE_WORD] = post_trace.data_ptr()
            reset()
            stream.synchronize()
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph, stream=capture):
                submit_prepared(capture)
            capture.synchronize()
            if mix_ccu:
                install_mix_args(profiling=True)
            profile_headers = None
            include_stages = official_profile or probe.root_cause
            for _ in range(3 if official_profile else 5 if probe.root_cause else 1):
                reset()
                stream.synchronize()
                start, finish = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
                start.record(stream)
                graph.replay()
                finish.record(stream)
                if direct_join:
                    pipeline.synchronize_replay(stream)
                else:
                    finish.synchronize()
                graph_us = start.elapsed_time(finish) * 1000
                profiled_counts = check_status("profiled graph", diagnostic=not export_plan)
                if profiled_counts != counts:
                    raise AssertionError("Profiled graph request counts differ from clean replay")
                profiles, fetch_stamps = [], None
                if export_plan:
                    check_ccu_leases()
                    validate_gather(profiled_counts)
                    for begin, end, node_lease in ccu_profile_nodes():
                        probe.check_row_publication(post_state[begin:end, 26, 1:4].cpu().numpy(),
                                                    profiled_counts[begin:end], unordered=probe.unordered_rows)
                        profiles.append((begin, end, runtime.batch_get_kernel_profile(
                            execution=get, graph_lease=node_lease)))
                else:
                    fetch_stamps = fetch.trace.cpu().numpy(), fetch.completion.cpu().numpy()
                # Validate the diagnostic outputs independently; legal physical slot
                # reassignment between captures must not change any logical KV record.
                if service_output:
                    ordered = output_rows.long()
                    diag_tokens = logical_out.cpu()[ordered].reshape(batch, QUERIES, TOPK)
                    diag_slots = lru_out.cpu()[ordered].reshape(batch, QUERIES, TOPK)
                else:
                    diag_tokens, diag_slots = bound_selected.cpu(), bound_slots.cpu()
                if not official_profile:
                    replay.validate_topk(diag_tokens.numpy())
                observed = type(probe)(probe.arm)
                observed.check_replay(0, diag_tokens, diag_slots, mapping, inverse, bound_output, profiled_counts,
                                      payload, physical_slots, torch, resident)
                if observed.cache_evidence[0] != probe.cache_evidence[-1] or any(
                        query[key] != reference[key]
                        for actual, expected in zip(observed.query_evidence[0], probe.query_evidence[-1])
                        for query, reference in zip(actual, expected)
                        for key in ("selected_sha256", "logical_kv_sha256")):
                    raise AssertionError("Profiled graph logical results differ from clean replay")
                fields = {}
                if include_stages:
                    fields["score_shards"] = ready.cpu().numpy()
                    if export_plan:
                        fields["gather_stamps"] = post_state[:, 1, 8:12].cpu().numpy().copy().view(np.int64)
                        if post_prefetch:
                            fields.update(fast_post_evidence(post_state, paired=paired))
                    if persistent:
                        fields["round_release_ticks"] = round_ready[:, 1].cpu().tolist()
                        fields["resolver_lookahead"] = lookahead
                        fields["mix_ccu"] = mix_ccu
                        fields["post_ccu"] = post_ccu
                        fields["post_stripe"] = post_stripe
                        fields["post_chain"] = post_chain
                        fields["post_aligned"] = post_aligned
                        if (post_aligned or paired) and ccu_workers == 7:
                            fields["post_alignment"] = post_alignment
                            fields["post_prefetch"] = post_prefetch
                        fields["ccu_workers"] = ccu_workers
                        fields["worker_lookahead"] = independent_workers
                        fields["early_resolver_wait"] = early
                        if early:
                            fields["resolver_wait_cycles"] = round_ready[:, 16:18].cpu().tolist()
                report = diagnostic_report(post_trace.cpu().numpy(), profiled_counts, size,
                                           graph_us, ccu_profiles=profiles, fetch=fetch_stamps, paired=paired, **fields)
                if post_chain and getattr(probe, "scale_suite", False):
                    report["worker_finish_bound_ticks"] = read_worker_bounds(
                        copy, post_leases[-1], ccu_workers, report["origin_cycle"])
                if paired:
                    headers = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                    _attach_paired_headers(report, headers, profile_headers, counts, stripe_block)
                    profile_headers = headers
                if include_stages:
                    probe.diagnostic_samples.append(report)
                else:
                    probe.diagnostic = report
                    print_diagnostic(probe.arm, report)
            graph.reset()
            graph = None
            binding[POST_TRACE_WORD] = 0
            if export_plan:
                # Preserve the final profiled lease's snapshot for the SDK stop call.
                end_ccu_leases(discard_result=False)
                runtime.stop_batch_get_kernel_profile(execution=get)
                if probe.frozen_ledger is not None:
                    from b16_transport_probe import run_frozen_transport_probe
                    stream.synchronize()
                    probe.transport_probe = run_frozen_transport_probe(
                        torch, kvaf, runtime, expanded, bound_output, gather_plans, counts, payload, pages, stream,
                        ledger_path=probe.frozen_ledger, reuse_ledger=probe.arm in ("ccu-wave32", "ccu-rolling4"),
                        ccu_rows_only=getattr(probe, "rolling_control", False))

        if collect_diagnostics:
            profiled_replays()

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
                first_bad = torch.where(wrong)[0][:8]
                bad_items = list(zip(token[first_bad].tolist(), slot[first_bad].tolist()))
                raise AssertionError(
                    f"row {row} fetched KV differs for {int(wrong.sum())}/{token.numel()} entries; "
                    f"sample (token, slot)={bad_items}; expected_misses={expected_misses}"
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
        if official:
            probe.official_evidence = dict(input_sha256=input_hash, initial_sha256=initial_hash,
                **_official_results(probe, initial_map.numpy(), selected.numpy(), counts, config.iterations,
                                    aiv_posted, headers_before))
            if hybrid:
                probe.official_evidence.update(hybrid_proof)
        fused = timing_summary(times)
        publish_v2(fused, counts)
        if getattr(probe, "hybrid_confirm", False):
            from b16_hybrid_audit import confirm_trace
            # Only the new hybrid policies require CCU stamps. KVAF freezes
            # these at capture, so retire the measured graph and its CCU
            # leases first. Keep the AIV queues pinned on the original stream.
            profile_chain = hybrid >= 4
            if profile_chain:
                graph.reset()
                graph = None
                end_ccu_leases()
                runtime.start_batch_get_kernel_profile(execution=get)
                begin_ccu_leases()
            debug = torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device)
            binding[POST_TRACE_WORD] = debug.data_ptr()
            reset()
            stream.synchronize()
            if profile_chain:
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=capture):
                    submit_prepared(capture)
                capture.synchronize()
                install_mix_args(profiling=True)
            graph.replay()
            if profile_chain:
                # replay_fence is bound to the already retired pipeline.
                pipeline.synchronize_replay(stream)
            elif replay_fence:
                replay_fence(stream)
            else:
                stream.synchronize()
            check_ccu_leases()
            if check_status("hybrid confirmation trace") != counts:
                raise AssertionError("Confirmation trace changed the miss counts")
            cc = round_ready[:, 4].cpu().tolist() if hybrid else []
            probe.confirm_trace = confirm_trace(debug.cpu().numpy(), ready.cpu().numpy(), fetch.trace.cpu().numpy(),
                                                fetch.completion.cpu().numpy(), sum(counts), cc)
            if profile_chain:
                from b16_pipeline_trace import attach_hybrid_bounds
                origin = probe.confirm_trace["origin_cycle"]
                bounds = read_worker_bounds(copy, post_leases[-1], ccu_workers, origin)
                tail = runtime.batch_get_kernel_profile(execution=get, graph_lease=pipeline.leases[-1])
                attach_hybrid_bounds(probe.confirm_trace, bounds, tail)

                # Do not mix snapshots with the first diagnostic timeline.
                # The observer reads but never waits for a delivery. Arm it
                # only on a second replay, after clearing the free slots.
                from b16_delivery import parse_delivery
                from b16_hybrid_audit import inspect_split, verify_delivery_targets
                samples = torch.zeros((2, batch // 4, 8, 48), dtype=torch.int64, device=device)
                prior = round_ready[:, 16].cpu().tolist()
                prior_aiv = read_fetch_queues()
                debug.zero_()
                reset()
                bound_output.view(batch, output_stride, TOKEN_BYTES)[:, max_seeded_slots:].zero_()
                # Bit zero opts in to the following-ticket plane. The
                # original aligned witness ABI only writes the prefix.
                hybrid_binding[2] = samples.data_ptr() | 1
                stream.synchronize()
                graph.replay()
                pipeline.synchronize_replay(stream)
                check_ccu_leases()
                if check_status("hybrid delivery observation") != counts:
                    raise AssertionError("Delivery diagnostic changed the miss counts")
                split = inspect_split(counts, hybrid, fetch.fifo[:, 0].cpu().tolist(), round_ready.cpu().tolist(),
                                      prior, [int(plan.columns[3].item()) for plan in gather_plans], 1)
                _official_aiv_posted(prior_aiv, read_fetch_queues(), sum(counts), 1, ccu_posted=split["ccu_posted"])
                verify_delivery_targets(fetch.slots.cpu().numpy(), sum(counts), max_seeded_slots, output_stride,
                                        inverse.cpu().numpy(), raw_payload.numpy(),
                                        bound_output[:, :8].contiguous().cpu().numpy())
                origin = int(debug.cpu().numpy()[:, :, 7].min())
                probe.delivery_probe = parse_delivery(hybrid, split["ticket_counts"], samples.cpu().numpy(), origin)
                hybrid_binding[2] = 0
                graph.reset()
                graph = None
                end_ccu_leases(discard_result=False)
                runtime.stop_batch_get_kernel_profile(execution=get)
            binding[POST_TRACE_WORD] = 0
        if graph is not None:
            graph.reset()
            graph = None
        if official_profile:
            # Only after the clean timing, all-hit replay and full synthetic
            # oracle are complete. Reuse the original NPU buffers, not host
            # snapshots. Release the latter before allocating new readbacks.
            del raw_output, flat_output
            output = bound_output
            if paired:
                # Reuse the already bound, quiescent descriptor memory. Capture
                # just the reset and identical MIX producer, with no CCU worker
                # fork, GET or join. The clean graph and oracle are finished.
                from b16_ccu_probe import check_post_headers
                graph = torch.npu.NPUGraph()
                with torch.npu.graph(graph, stream=capture):
                    reset_mix_gates(capture)
                    produce(0, capture, embedded=True)
                capture.synchronize()
                for _ in range(config.warmup):
                    reset()
                    graph.replay()
                    stream.synchronize()
                before = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                producer_times = replay_graph_samples(torch, graph, stream, reset, config.iterations)
                check_ccu_leases()
                producer_counts = check_status("official producer only")
                if producer_counts != counts:
                    raise AssertionError("Producer-only per-row reads differ from the timed graph")
                validate_gather(producer_counts)
                after = read_post_headers(copy, post_leases, ccu_workers, stripe_block)
                check_post_headers(after, None, counts, post_aligned, ccu_workers, stripe_block)
                if any(b["sequence"] - a["sequence"] != config.iterations
                       for a, b in zip(before, after, strict=True)):
                    raise AssertionError("Producer-only header sequence did not advance on every replay")
                probe.producer_only = dict(timing=timing_summary(producer_times), embedded_descriptors=True,
                                           post_headers=after, captured_gets=0)
                graph.reset()
                graph = None
            end_ccu_leases(discard_result=True)
            profiled_replays()
        if diagnostic_folder is not None:
            trace = torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device)
            # The measured graph has been destroyed. Enable trace only for this extra replay.
            binding[POST_TRACE_WORD] = trace.data_ptr()
            def replay_trace():
                reset()
                submit(stream)
                stream.synchronize()

            replay_trace()
            trace_counts = check_status("diagnostic replay", diagnostic=True)
            detail = v2_timeline(trace.cpu().tolist(), visible.tolist(), trace_counts, size, groups)
            first_fetch_aiv = 2 * (config.aic_count - (fetch_cores + 1) // 2)
            attach_fetch_timeline(detail, fetch.trace.cpu().tolist(),
                                  fetch.completion[:, :4].cpu().tolist(), first_fetch_aiv)
            if gather_plans:
                stamps = post_state[:, 1, 8:12].cpu().numpy()
                stamps = np.ascontiguousarray(stamps).view(np.int64)
                origin = min(q[7] for row in detail["raw"] for q in row)
                last_wqe = max((origin + task["end"] for task in detail["fetch_tasks"]
                                if task["phase"] == 2), default=None)
                last_cq = max((origin + task["end"] for task in detail["fetch_tasks"]
                               if task["phase"] == 3),
                              default=max(q[5] for row in detail["raw"] for q in row))
                detail["follower_gather"] = dict(
                    group_ticks=[
                        sum(int(end - start) for row, (start, end) in enumerate(stamps)
                            if row % groups == group)
                        for group in range(min(groups, batch))
                    ],
                    wqe_to_gather_done_ticks=(int(stamps[:, 1].max()) - last_wqe
                                              if last_wqe is not None else None),
                    cq_to_gather_done_ticks=int(stamps[:, 1].max()) - last_cq,
                )
            if config.level == 3:
                origin = min(q[7] for row in detail["raw"] for q in row)
                # Read the same replay as the post timeline, before reset replaces the flags.
                flags = ready[:, :, :5].cpu().tolist()
                detail["score_aics"] = config.aic_count
                detail["score_producers"] = [
                    dict(request=row + 1, aiv=lane, start_at=begin - origin,
                         published_at=end - origin, tile_begin=tile_begin, tile_end=tile_end)
                    for row, values in enumerate(flags)
                    for lane, (published, begin, end, tile_begin, tile_end) in enumerate(values)
                    if published and origin <= begin <= end
                ]
                timeline = diagnostic_folder / "v2_core_timeline.html"
                write_v2_core_timeline(timeline, detail)
                print(f"V2 per-core timeline: {timeline}", flush=True)
                trace[:, :, 15].fill_(1)
                replay_trace()
                check_status("TopK diagnostic replay", diagnostic=True)
                detail["topk_detail_ticks"] = [
                    [q[9:13] for q in row] for row in trace.cpu().tolist()
                ]
            atomic_json(diagnostic_folder / "v2_timeline.json", detail)
        end_ccu_leases()
        if hybrid_fetch is not None:
            hybrid_fetch.close()
        if lease is not None:  # Embedded Fetch owns its AIV lease until all work completes.
            runtime.end_get_graph(lease, lease_stream, discard_result=True)
            lease = None
        if getattr(probe, "post_suite", False) and not export_plan and not fast_suite:
            from b16_transport_probe import measure_aiv_whole
            if slot_step != 1 or owners != list(range(batch)) or fetch_cores != 4:
                raise ValueError("Expected four AIV Fetch workers with dense row ownership")
            probe.transport_probe = measure_aiv_whole(
                torch, runtime, get, expanded, bound_output, flat_output, stream, counts, tokens, destinations,
                physical_slots, payload, pages, probe.post_ledger)
        runtime.release_access_table(table)
        table = None
        finished_runtime, runtime = runtime, None
        finished_runtime.shutdown()
        # These cases validate V2 against an explicit slot layout or candidate list.
        if probe is not None or mixed or slot_case in {"candidate_hit", "extend_candidates", "owner_stride", "owner_interleaved", "abc_without_ddr", "short_decode"}:
            return None, None
        runtime = create_runtime(fused=False)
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
            original_error = sys.exception()
            try:
                stream.synchronize()
                if pipeline is not None:
                    pipeline.close(graph)
                    graph = pipeline = None
                if graph is not None:
                    graph.reset()
                if lease is not None:
                    runtime.end_get_graph(lease, lease_stream, discard_result=True)
                if hybrid_fetch is not None:
                    hybrid_fetch.close()
                if table is not None:
                    runtime.release_access_table(table)
                if runtime is not None:
                    runtime.shutdown()
            except Exception as cleanup_error:
                if original_error is None:
                    raise
                print(f"LIFetchV2 cleanup failed: {cleanup_error}", file=sys.stderr)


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
        case = SimpleNamespace(**{**vars(config), **values, "aic_count": aics, "library": library})
        report = dict(batch=case.batch, miss_percent=case.miss_percent, operator="lifetchv2", input=case.input,
                      history=case.history, resident=case.resident, post_aiv_count=case.post_aiv_count,
                      fetch_aiv_count=case.fetch_aiv_count, fetch_jettys_per_core=case.fetch_jettys_per_core,
                      fetch_inflight_total=case.fetch_inflight_total, fetch_pipeline_depth=case.fetch_pipeline_depth,
                      fetch_submit_gap_ticks=case.fetch_submit_gap_ticks,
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
                                            diagnostic_folder=folder if config.mode == "diagnose" else None)
        except Exception as error:
            record_case_failure(folder, error)
            raise
        if serial is not None:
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
