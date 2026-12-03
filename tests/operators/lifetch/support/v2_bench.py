# SPDX-License-Identifier: Apache-2.0
"""V2 synthetic cases for the unified LIFetch benchmark worker."""

import ctypes
import hashlib
import struct
import sys
from functools import partial
from types import SimpleNamespace

from reporting import atomic_json, record_case_failure, timing_summary
from workloads import BLOCK as PAGE, QUERIES, ROOT, TOKEN_BYTES, TOPK

HEADS = 32
DIM = 128
ENTITY_BYTES = 192
QUEUE_BYTES = 64


def measure_v2_case(config, publish_v2):
    import kvaf
    import torch
    import torch_npu  # noqa: F401

    torch.npu.set_device(config.device)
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
        binding = words([*(tensor.data_ptr() for tensor in inputs), 0,
                         *(tensor.data_ptr() for tensor in work),
                         0,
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

        events = []
        for _ in range(config.iterations):
            reset()
            stream.synchronize()
            begin, end = torch.npu.Event(enable_timing=True), torch.npu.Event(enable_timing=True)
            begin.record(stream)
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
        for row in range(batch):
            active = selected[row] >= 0
            token = selected[row][active].long()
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
        fused = timing_summary(times)
        publish_v2(fused, counts)
        graph.reset()
        graph = None
        runtime.end_get_graph(lease, stream, discard_result=True)
        lease = None
        runtime.release_access_table(table)
        table = None
        runtime.shutdown()
        runtime = None
        runtime = create_runtime()
        table = upload_pages(runtime, source, keys)
        view = runtime.access_table_view(table, device="npu")
        serial = serial_benchmark(
            config, torch, torch_npu, runtime, view, device, payload,
            (query, key, weights, qscale, kscale, qlength, klength, page_table),
            initial_map_device, initial_inverse_device, max_seeded_slots, resident,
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


def serial_benchmark(config, torch, torch_npu, runtime, view, device, payload,
                     inputs, initial_map, initial_inverse, seeded, resident):
    from execution import (
        NativeMtp, Registration, capture_native_get, native_li, prepare_native_bitmap, seed_native_bitmap,
    )
    from kvip.cache.lru import SlotLRU
    from performance import measure_graph

    Registration.require_a5_dsa_registration(("lidu_fused_batch_get_prepare_mtp_out",))
    query, key, weights, qscale, kscale, qlength, klength, page_table = inputs
    fixture = dict(
        query=query, key=key, block_table=page_table, actual_key=klength, li_query_lengths=qlength,
        actual_query=torch.arange(1, config.batch + 1, dtype=torch.int32, device=device) * QUERIES,
        native_inputs=dict(weights=weights, query_scale=qscale, key_scale=kscale),
    )
    # Native LIDU indexes request-major logical pages. Every request in this
    # fixture references the same registered physical pages as V2.
    pages = config.history // PAGE
    table = SimpleNamespace(addresses=view.addresses[:pages].repeat(config.batch),
                            valid=view.valid[:pages].repeat(config.batch))
    session = SimpleNamespace(runtime=runtime, device_table=table, batch_get_attempted=False,
                              cpu_payload=payload.unsqueeze(0).expand(config.batch, -1, -1))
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

    def validate():
        nonlocal counts
        try:
            counts = native.verify(selected)[:-1]
        except ValueError as error:
            if not str(error).startswith("native_mtp_payload_mismatch:"):
                raise
            total = int(native.total.cpu().item())
            row = int(str(error).rsplit("=", 1)[1])
            forward = native.forward[row].cpu().long()
            ids = selected.reshape(config.batch, -1)[row].cpu().long().unique()
            output = native.output.reshape(config.batch, resident, TOKEN_BYTES)[row].cpu()
            mismatched = ids[(output[forward[ids]] != payload[ids]).any(dim=1)][:4]
            destinations = native.outputs[:total].cpu()
            indices = native.indices[:total].cpu()
            offsets = native.offsets[:total].cpu()
            details = []
            for token in mismatched.tolist():
                slot = int(forward[token])
                matches = (destinations == row * resident + slot).nonzero().flatten()
                descriptors = [(int(indices[i]), int(offsets[i])) for i in matches[:4]]
                details.append(dict(token=token, slot=slot, initial_slot=int(initial_cpu[row, token]),
                                    expected_source=(row * pages + token // PAGE, token % PAGE * TOKEN_BYTES),
                                    descriptors=descriptors, actual_first_bytes=output[slot, :8].tolist(),
                                    expected_first_bytes=payload[token, :8].tolist()))
            raise ValueError(f"{error}; total={total}; first mismatches={details}") from error
        rows = selected.cpu().reshape(config.batch, -1).long()
        demand = [ids[initial_cpu[row, ids] < 0].unique().numel() for row, ids in enumerate(rows)]
        if counts != demand:
            raise AssertionError(f"serial miss counts {counts} != unique demand {demand}")

    result = measure_graph(torch, call, native.reset, validate, warmup=config.warmup,
                           iterations=config.iterations, validate_each=False,
                           capture_scope=partial(capture_native_get, runtime))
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
    misses = config.miss_percent if isinstance(config.miss_percent, list) else [config.miss_percent]
    for miss in misses:
        for batch in config.batches:
            folder = directory / f"miss{miss:g}" / f"case-b{batch}"
            progress(directory, f"LIFetchV2 BS{batch} miss={miss:g}")
            case = SimpleNamespace(**{**vars(config), "batch": batch, "miss_percent": miss,
                                      "aic_count": aics, "library": library})
            report = dict(batch=batch, miss_percent=miss, operator="lifetchv2", input="synthetic",
                          post_aiv_count=config.post_aiv_count, batch_per_round=config.batch_per_round,
                          execution="INCOMPLETE", correctness="NOT_RUN", timing={})

            def publish_v2(timing, counts):
                report["timing"]["prototype_with_update"] = timing
                report["v2_misses"] = counts
                atomic_json(folder / "completed_timings.json", report)

            try:
                serial, counts = measure_v2_case(case, publish_v2)
            except Exception as error:
                record_case_failure(folder, error)
                raise
            report["timing"]["native_chain"] = serial
            report.update(execution="COMPLETED", correctness="PASS", serial_misses=counts)
            atomic_json(folder / "report.json", report)
    return 0
