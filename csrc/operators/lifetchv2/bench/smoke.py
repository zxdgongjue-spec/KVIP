"""Exercise the independent V2 score, LIDU and URMA path on an Ascend device."""

import argparse
import ctypes
import hashlib
import json
import os
import re
import struct
import sys
from contextlib import contextmanager
from functools import partial
from pathlib import Path
from statistics import mean, median


QUERIES = 4
HEADS = 32
DIM = 128
TOPK = 2048
TOKEN_BYTES = 656
PAGE = 128
ENTITY_BYTES = 192
QUEUE_BYTES = 64


@contextmanager
def native_log(path):
    """Save Python and native runtime output while keeping a console stream."""
    libc = ctypes.CDLL(None)
    sys.stdout.flush()
    sys.stderr.flush()
    libc.fflush(None)
    with path.open("w", buffering=1) as log, os.fdopen(os.dup(1), "w", buffering=1) as console:
        stderr = os.dup(2)
        try:
            os.dup2(log.fileno(), 1)
            os.dup2(log.fileno(), 2)
            yield partial(print, file=console)
        finally:
            libc.fflush(None)
            sys.stdout.flush()
            sys.stderr.flush()
            os.dup2(console.fileno(), 1)
            os.dup2(stderr, 2)
            os.close(stderr)


def report_profile(path, calls, report):
    trace = json.loads(path.read_text())
    events = trace["traceEvents"] if isinstance(trace, dict) else trace
    kernels = {"lifetch_v2_reset_ready": [], "lifetch_v2": []}
    for event in events:
        if event.get("ph") != "X" or not isinstance(event.get("dur"), (int, float)):
            continue
        category = (event.get("cat") or "").lower()
        if category and "kernel" not in category:
            continue
        name = re.fullmatch(r"(lifetch_v2_reset_ready|lifetch_v2)(?:_[0-9]+)*", event.get("name", ""))
        if name is None or not isinstance(event.get("ts"), (int, float)):
            continue
        kernels[name[1]].append((event["ts"], event["ts"] + event["dur"]))

    resets, fused = (sorted(kernels[name]) for name in kernels)
    if len(resets) != calls or len(fused) != calls:
        raise RuntimeError(f"Profiler expected {calls} reset and fused kernels, found "
                           f"{len(resets)} and {len(fused)}; inspect {path}")

    samples = []
    for index, ((reset_start, reset_end), (fused_start, fused_end)) in enumerate(zip(resets, fused)):
        if not reset_start <= reset_end <= fused_start <= fused_end or (
            index and reset_start < fused[index - 1][1]
        ):
            raise RuntimeError(f"Profiler found unexpected kernel order; inspect {path}")
        samples.append((reset_end - reset_start, fused_end - fused_start,
                        fused_start - reset_end, fused_end - reset_start))
    report(f"Device profiler (us), N={calls}: {path}")
    for label, values in zip(("Ready reset", "LIFetchV2 kernel", "Reset-to-V2 gap",
                              "Reset start to V2 end"), zip(*samples)):
        report(f"{label}: mean={mean(values):.2f} p50={median(values):.2f} "
               f"samples={', '.join(f'{value:.2f}' for value in values)}")


def run(config, report, *, serial_benchmark=None):
    import kvaf
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(config.device)
    torch.manual_seed(43)
    device = torch.device(f"npu:{config.device}")
    stream = torch.npu.current_stream(device)
    batch, history, size = config.batch, config.history, config.batch_per_round
    lanes = config.post_aiv_count
    round_size = min(batch, size)
    groups = lanes // QUERIES
    resident = config.resident or history
    pages = history // PAGE
    block_bytes = PAGE * TOKEN_BYTES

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

    def upload_pages(runtime, source, keys):
        runtime.link_to(config.kvaf_server)
        runtime.initialize((pages + 2) * block_bytes, block_bytes)
        for first in range(0, pages, 128):
            chunk = keys[first:first + 128]
            runtime.batch_put(chunk, source, [k * block_bytes for k in chunk], [block_bytes] * len(chunk))
            stream.synchronize()
        return runtime.prepare_access_table(keys)

    runtime = create_runtime()
    if not callable(getattr(runtime, "get_graph_urma_resources", None)):
        raise RuntimeError("Use the KVAF build with KVIP's URMA graph-resource binding")
    lease = table = graph = None
    cleanup_safe = True
    try:
        payload = torch.randint(0, 256, (history, TOKEN_BYTES), dtype=torch.uint8)
        source = payload.to(device)
        keys = list(range(pages))
        table = upload_pages(runtime, source, keys)
        view = runtime.access_table_view(table, device="npu")
        offsets = torch.arange(PAGE, dtype=torch.int64, device=device) * TOKEN_BYTES
        addresses = (view.addresses[:pages].to(torch.int64).reshape(-1, 1) + offsets).reshape(1, history)
        addresses = addresses.expand(batch, history).contiguous()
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
        jetty_fields, terminal_fields, template_bytes = [], [], bytearray()
        for lane in range(lanes):
            entity = struct.unpack_from("<24Q", snapshot, lane * ENTITY_BYTES)
            delta = entity[17] - entity[1] if entity[17] else 0
            entity_address = entities + lane * ENTITY_BYTES
            queue_address = queues + lane * QUEUE_BYTES
            jetty_fields.extend([entity_address, queue_address, delta])
            terminal_fields.extend([entity_address, queue_address, entity[4]])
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
        terminal_args = words(terminal_fields)
        templates = torch.frombuffer(template_bytes, dtype=torch.int32).to(device)
        inactive_routes = words([0] * (32 * 2))
        routes = words([0] * 20 + [inactive_routes.data_ptr()] * 2)
        terminal_posts = scratch((batch, QUERIES, 32))

        def fp8(*shape):
            raw = torch.rand(shape).to(torch.float8_e4m3fn).view(torch.uint8)
            return raw.to(device).view(torch.float8_e4m3fn)

        query = fp8(batch, QUERIES, HEADS, DIM)
        key = fp8(pages, PAGE, 1, DIM)
        weights = torch.ones((batch, QUERIES, HEADS), dtype=torch.bfloat16, device=device)
        qscale = torch.ones(weights.shape, dtype=torch.float32, device=device)
        kscale = torch.ones((pages, PAGE, 1), dtype=torch.float32, device=device)
        qlength = scratch((batch,), QUERIES)
        klength = scratch((batch,), history)
        page_table = torch.arange(pages, dtype=torch.int32, device=device).expand(batch, pages).contiguous()
        scores = torch.empty((batch, QUERIES, history), dtype=torch.int16, device=device)
        ready = torch.empty((batch, 2 * (config.aic_count - lanes // 2), 16),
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
        if config.miss_percent < 100:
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
                ids = ids[:count].long()
                initial_map[row, ids] = torch.arange(count, dtype=torch.int32)
                initial_inverse[row, :count] = ids.to(torch.int32)
                max_seeded_slots = max(max_seeded_slots, count)
                output[row * resident:row * resident + count].copy_(payload[ids].to(device))
        # All rows seed a prefix of slots. Give the V1 packer the free
        # suffix directly, with no holes and no occupied slots.
        lru_count = resident - max_seeded_slots
        lru = torch.arange(max_seeded_slots, resident, dtype=torch.int32).repeat(batch, 1).to(device)
        initial_map_device = initial_map.to(device)
        initial_inverse_device = initial_inverse.to(device)

        inputs = (query, key, weights, qscale, kscale, qlength, klength, page_table, scores, ready, selected)
        work = (mapping, lru, pending, tokens, destinations, slots, status, misses, addresses, inverse, jettys)
        post_trace = torch.zeros((batch, QUERIES, 16), dtype=torch.int64, device=device) if config.post_trace else None
        if config.topk_detail:
            post_trace[:, :, 15].fill_(1)
        binding = words([*(tensor.data_ptr() for tensor in inputs), 0,
                         *(tensor.data_ptr() for tensor in work),
                         post_trace.data_ptr() if post_trace is not None else 0,
                         post_state.data_ptr(), terminal_args.data_ptr(), templates.data_ptr(),
                         terminal_posts.data_ptr(), routes.data_ptr(),
                         TOKEN_BYTES | (resident << 32), resident | (lru_count << 32)])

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
                posts = terminal_posts[:, :, :8].cpu().tolist()
                details = []
                for row, value in enumerate(states):
                    if not value:
                        continue
                    _, local = divmod(row, round_size)
                    group = local % groups
                    for q, (error, count, cq_error) in enumerate(lanes_state[row]):
                        if error or (count and cq_error):
                            record = posts[row][q]
                            head = ((record[7] & 0xffffffff) << 32) | (record[6] & 0xffffffff)
                            details.append(dict(request=row + 1, q=q + 1, jetty=group * QUERIES + q,
                                                post_error=error, posted=count, sq_head=head if count else None,
                                                cq_error=cq_error))
                report(f"LIFetchV2 {phase} failure. First failed lanes: {details[:16]}")
                print(f"LIFetchV2 {phase} failure. All failed lanes: {details}")
                raise RuntimeError(f"LIFetchV2 {phase} row status={states}, misses={counts}")
            return counts

        if serial_benchmark is not None:
            with config.library.open("rb") as library:
                digest = hashlib.file_digest(library, "sha256").hexdigest()
            report(f"Running LIFetchV2 first, library={config.library.resolve()}, sha256={digest}, "
                   f"BS={batch}, score AICs={config.aic_count - lanes // 2}, post AIVs={lanes}")
        for iteration in range(1 if serial_benchmark is not None else config.warmup):
            reset()
            submit(stream)
            if iteration == 0:
                stream.synchronize()
                check_status("first warmup")
        stream.synchronize()
        graph = None
        if config.graph:
            capture = torch.npu.Stream(device=device)
            graph = torch.npu.NPUGraph()
            if serial_benchmark is not None:
                reset()
                stream.synchronize()
            with torch.npu.graph(graph, stream=capture):
                if serial_benchmark is None:
                    reset()
                submit(capture)
            capture.synchronize()
            if config.warmup:
                check_status("graph capture")

        if serial_benchmark is not None:
            for _ in range(config.warmup):
                reset()
                graph.replay()
                stream.synchronize()

        events = []
        for _ in range(config.iterations):
            if graph is None or serial_benchmark is not None:
                reset()
                if serial_benchmark is not None:
                    stream.synchronize()
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record(stream)
            if graph is None:
                submit(stream)
            else:
                graph.replay()
            end.record(stream)
            events.append((begin, end))
        stream.synchronize()

        counts = check_status("measured replay")
        selected = selected.cpu()
        slots = slots.cpu()
        output = output.cpu().reshape(batch, resident, TOKEN_BYTES)
        final_map = mapping.cpu()
        final_inverse = inverse.cpu()
        # LIv2 writes sortable unsigned keys. Compare score multisets to accept
        # any token at a tied cutoff while rejecting duplicate or lower ranks.
        sortable_scores = scores.cpu().to(torch.int32).bitwise_and(0xffff)
        if config.dump_topk_scores is not None:
            score_dump = sortable_scores[0].short().contiguous().numpy().astype("<i2", copy=False)
            config.dump_topk_scores.write_bytes(score_dump.tobytes())
            report(f"TopK scores from request 0: {config.dump_topk_scores.resolve()}")
        unique_demand = 0
        for row in range(batch):
            active = selected[row] >= 0
            token = selected[row][active].long()
            unique_demand += token.unique().numel()
            if not torch.all((selected[row] == -1) | ((selected[row] >= 0) & (selected[row] < history))):
                raise AssertionError(f"row {row} contains an invalid token ID")
            for query_index, ids in enumerate(selected[row]):
                ids = ids[ids >= 0].long()
                expected = sortable_scores[row, query_index].topk(min(history, TOPK)).values
                actual = sortable_scores[row, query_index][ids].sort(descending=True).values
                if ids.unique().numel() != expected.numel() or not torch.equal(expected, actual):
                    raise AssertionError(f"row {row}, Q{query_index + 1} did not select the top scores")
            slot = slots[row][active].long()
            if not torch.all(slots[row][~active] == -1):
                raise AssertionError(f"row {row} contains a slot for a padded TopK entry")
            if (token.numel() != QUERIES * min(history, TOPK) or not torch.all(token < history)
                    or not torch.all((slot >= 0) & (slot < resident))
                    or counts[row] != token[initial_map[row][token] < 0].unique().numel()
                    or not torch.equal(output[row][slot], payload[token])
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
        times = [start.elapsed_time(end) * 1000 for start, end in events]
        print(f"{'Graph' if config.graph else 'Eager'} latency mean={mean(times):.2f} us "
              f"p50={median(times):.2f} us N={len(times)}, samples={times}")
        report(f"{'Graph' if config.graph else 'Eager'} latency mean={mean(times):.2f} us "
               f"p50={median(times):.2f} us N={len(times)} first={times[0]:.2f} us")
        if len(times) > 1:
            report(f"After first sample: mean={mean(times[1:]):.2f} us N={len(times) - 1}")
        if post_trace is not None:
            values = post_trace.cpu().tolist()
            clock = config.clock_mhz
            unit = "us" if clock else "ticks"

            def scaled(ticks):
                return f"{ticks / clock:.2f}" if clock else str(ticks)

            origin = min(q[7] for row in values for q in row)
            report(f"Final invocation ({unit}), per-request milestones across four AIVs")
            report("Round | Request | Service | LI span | Score ready at | Service start at | Queue wait | "
                   "TopK + write | LIDU | Verify + post | Service to post | WQE published at")
            previous_post = [0] * groups
            for row, queries in enumerate(values):
                round_id, local = divmod(row, round_size)
                group = local % groups
                for q, t in enumerate(queries):
                    ready, start, topk, lidu, post, cq, commit, score_begin, score_end = t[:9]
                    if not 0 < score_begin <= score_end == ready <= start <= topk <= lidu <= post <= cq <= commit:
                        raise AssertionError(f"request {row + 1} Q{q + 1} invalid phase order: {t[:9]}")
                    print(f"request={row + 1} Q{q + 1} AIV={group * QUERIES + q} ticks={t[:9]}")
                    if config.topk_detail:
                        print(f"  TopK detail ticks load={t[9]} select={t[10]} merge={t[11]} write={t[12]}")
                ready = max(q[0] for q in queries)
                start = min(q[1] for q in queries)
                topk = max(q[2] for q in queries)
                lidu = max(q[3] for q in queries)
                post = max(q[4] for q in queries)
                if start < previous_post[group]:
                    raise AssertionError(f"service {group + 1} started before its previous WQE publish")
                previous_post[group] = post
                fields = (ready - min(q[7] for q in queries), ready - origin, start - origin,
                          start - ready, topk - start, lidu - topk, post - lidu, post - start, post - origin)
                report(f"{round_id + 1} | {row + 1} | {group + 1} | " + " | ".join(map(scaled, fields)))
            spans = []
            for first in range(0, batch, round_size):
                queries = [q for row in values[first:first + round_size] for q in row]
                spans.append(scaled(max(q[8] for q in queries) - min(q[7] for q in queries)))
            report(f"LI score span per round ({unit}): " + ", ".join(spans))
            last_post = max(q[4] for row in values for q in row)
            last_cq = max(q[5] for row in values for q in row)
            if min(q[5] for row in values for q in row) < last_post:
                raise AssertionError("CQ drain completed before all WQEs were published")
            report(f"All WQEs published to last CQ: {scaled(last_cq - last_post)} {unit}")
            worst = max(max(q[4] for q in row) - max(q[0] for q in row) for row in values)
            report(f"Score ready to WQE published max={scaled(worst)} {unit}")
            if config.post_limit_us is not None and worst / clock > config.post_limit_us:
                raise AssertionError(f"max ready-to-post {scaled(worst)} us exceeds {config.post_limit_us:.2f} us")
        if config.profile_dir is not None:
            config.profile_dir.mkdir(parents=True, exist_ok=True)
            path = (config.profile_dir / "trace.json").resolve()
            profiler = torch_npu.profiler.profile(
                activities=[torch_npu.profiler.ProfilerActivity.CPU,
                            torch_npu.profiler.ProfilerActivity.NPU],
                record_shapes=False, profile_memory=False, with_stack=False,
            )
            with profiler:
                for _ in range(config.profile_iterations):
                    if serial_benchmark is not None:
                        reset()
                    graph.replay()
                stream.synchronize()
                if hasattr(graph, "completed"):
                    graph.completed()
            profiler.export_chrome_trace(str(path))
            report_profile(path, config.profile_iterations, report)
        report(f"PASS BS={batch} batch_per_round={size} Jettys={lanes} misses={counts} "
              f"unique_miss_percent={100 * sum(counts) / unique_demand:.2f}%")
        if serial_benchmark is not None:
            # Finish the fused replay and release its exclusive queues before
            # native BatchGet prepares its graph resources on this runtime.
            if graph is not None:
                graph.reset()
                graph = None
            runtime.end_get_graph(lease, stream, discard_result=True)
            lease = None
            runtime.release_access_table(table)
            table = None
            runtime.shutdown()
            runtime = None
            report("Running native LI + LIDU + BatchGet with independent KVAF queues")
            runtime = create_runtime()
            table = upload_pages(runtime, source, keys)
            view = runtime.access_table_view(table, device="npu")
            serial = serial_benchmark(
                config, torch, torch_npu, runtime, view, device, payload,
                (query, key, weights, qscale, kscale, qlength, klength, page_table),
                initial_map_device, initial_inverse_device, max_seeded_slots, resident,
            )
            serial.report(report, times, counts)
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


def main(argv=None, *, serial_benchmark=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=Path, required=True)
    parser.add_argument("--kvaf-root", type=Path, required=True)
    parser.add_argument("--kvaf-server", required=True)
    parser.add_argument("--device", type=int, default=4)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--batch-per-round", type=int, default=8)
    parser.add_argument("--post-aiv-count", type=int, default=8, help="Post AIVs in groups of four")
    parser.add_argument("--aic-count", type=int, default=32)
    parser.add_argument("--history", type=int, default=256)
    parser.add_argument("--resident", type=int, default=0, help="Resident slot count, defaults to history")
    parser.add_argument("--miss-percent", type=float, default=100,
                        help="Target unique miss percentage when seeding from native LI")
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--post-trace", action="store_true", help="Print final invocation phase timing")
    parser.add_argument("--topk-detail", action="store_true", help="Save per-Q TopK stage ticks in the detailed log")
    parser.add_argument("--dump-topk-scores", type=Path, help="Save request 0 sortable scores for the TopK AB")
    parser.add_argument("--clock-mhz", type=float, help="Calibrated GetSystemCycle MHz for trace conversion")
    parser.add_argument("--post-limit-us", type=float, help="Check the maximum ready-to-post time over rows")
    parser.add_argument("--graph", action="store_true", help="Capture and replay the reset and V2 launch")
    parser.add_argument("--native-log", type=Path, help="File for KVAF, CANN and detailed trace output")
    parser.add_argument("--profile-dir", type=Path, help="Export a separate warmed graph profiler trace")
    parser.add_argument("--profile-iterations", type=int, default=3)
    config = parser.parse_args(argv)
    if config.topk_detail:
        config.post_trace = True
    if not (1 <= config.batch <= 32 and config.batch_per_round > 0
            and 4 <= config.post_aiv_count < 2 * config.aic_count <= 64
            and config.post_aiv_count % 4 == 0
            and PAGE <= config.history <= 524288 and config.history % PAGE == 0
            and 1 <= (config.resident or config.history) <= min(config.history, 65536)
            and 0 <= config.miss_percent <= 100
            and config.warmup >= 0 and config.iterations > 0
            and (config.clock_mhz is None or config.clock_mhz > 0)):
        parser.error("invalid batch, device geometry, history or iteration count")
    if config.post_limit_us is not None and (
        config.post_limit_us <= 0 or not config.post_trace or config.clock_mhz is None
    ):
        parser.error("--post-limit-us requires a positive limit, --post-trace and --clock-mhz")
    if config.profile_dir is not None and (not config.graph or config.profile_iterations < 1):
        parser.error("--profile-dir requires --graph and positive --profile-iterations")
    if serial_benchmark is not None and (
        not config.graph or config.history < TOPK or (config.resident or config.history) % PAGE
    ):
        parser.error("serial comparison requires --graph, history >= 2048 and page-aligned resident capacity")
    mode = "graph" if config.graph else "eager"
    log = config.native_log or Path(f"lifetchv2-{mode}-{os.getpid()}.log")
    print(f"Detailed log: {log.resolve()}", flush=True)
    with native_log(log) as report:
        run(config, report, serial_benchmark=serial_benchmark)


if __name__ == "__main__":
    main()
