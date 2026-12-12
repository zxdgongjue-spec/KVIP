# SPDX-License-Identifier: Apache-2.0
"""Replay the fused model's published GET list on both KVAF direct transports."""
import ctypes
import hashlib
import math
import os
import struct
import sys
import tempfile
from contextlib import contextmanager
from pathlib import Path
from statistics import mean, median

import numpy as np

from b16_ccu_pipeline import CcuPipeline
from performance import replay_graph_samples
from workloads import BLOCK, TOKEN_BYTES


def _digest(*arrays):
    h = hashlib.sha256()
    for array in arrays:
        h.update(np.ascontiguousarray(array).tobytes())
    return h.hexdigest()


def _published(plans, counts):
    chunks, next_row = [], 0
    for plan in plans:
        if plan.begin != next_row or not plan.begin < plan.end <= len(counts):
            raise ValueError("Published plans do not cover consecutive request rows")
        indices, offsets, destinations, count = plan.columns
        n = int(count.item())
        if n != sum(counts[plan.begin:plan.end]) or any(n > t.numel() for t in plan.columns[:3]):
            raise ValueError(f"Published GET count differs at rows [{plan.begin},{plan.end})")
        chunks.append(np.stack([t[:n].detach().cpu().numpy() for t in (indices, offsets, destinations)], axis=1))
        next_row = plan.end
    if next_row != len(counts):
        raise ValueError("Incomplete frozen GET plan")
    return np.concatenate(chunks)


def _freeze(torch, expanded, output, plans, counts, payload, pages, path, reuse):
    counts = np.asarray(counts, dtype=np.int32)
    if counts.ndim != 1 or np.any(counts < 0) or not counts.sum() or pages <= 0:
        raise ValueError("Invalid frozen GET geometry")
    if output.ndim != 2 or output.shape[1] != TOKEN_BYTES or output.dtype != torch.uint8:
        raise ValueError(f"Frozen GET needs packed {TOKEN_BYTES}-byte HBM slots")
    geometry = np.array([len(counts), pages, BLOCK, output.shape[0], TOKEN_BYTES], dtype=np.int64)
    if reuse:
        with np.load(path, allow_pickle=False) as f:
            if not np.array_equal(f['geometry'], geometry) or not np.array_equal(f['row_counts'], counts):
                raise ValueError("Saved frozen GET row counts or geometry differ")
            descriptors = f['descriptors']
            saved_oracle = str(f['oracle_sha256'].item())
            saved_ledger = str(f['ledger_sha256'].item())
    else:
        descriptors = _published(plans, counts)
    if descriptors.dtype != np.int32 or descriptors.shape != (int(counts.sum()), 3):
        raise ValueError("Invalid serial GET descriptor columns or length")
    index, offset, dst = descriptors.T
    valid = expanded.valid.detach().cpu().reshape(-1).numpy()
    addresses = expanded.addresses.detach().cpu().reshape(-1).numpy()
    if (len(addresses) != pages * len(counts) or valid.shape != addresses.shape or
            np.any(index < 0) or np.any(index >= len(valid)) or
            np.any(valid[index] == 0) or np.any(addresses[index] == 0)):
        raise ValueError("Frozen GET references an unpublished source page")
    if (np.any(offset < 0) or np.any(offset >= BLOCK * TOKEN_BYTES) or np.any(offset % TOKEN_BYTES) or
            np.any(dst < 0) or np.any(dst >= output.shape[0]) or len(np.unique(dst)) != len(dst)):
        raise ValueError("Frozen GET has an invalid offset, colliding or out-of-range output slot")
    if not np.array_equal(index // pages, np.repeat(np.arange(len(counts)), counts)):
        raise ValueError("Frozen GET source owners do not match published request row ranges")
    logical = (index % pages).astype(np.int64) * BLOCK + offset // TOKEN_BYTES
    expected = torch.empty((len(index), TOKEN_BYTES), dtype=torch.uint8, device='cpu')
    start = 0
    for row, count in enumerate(counts.tolist()):
        if count:
            ids = torch.from_numpy(logical[start:start + count])
            expected[start:start + count].copy_(payload[row, ids])
        start += count
    ledger_sha = _digest(geometry.astype('<i8'), counts.astype('<i4'), descriptors.astype('<i4'))
    oracle_sha = _digest(expected.numpy())
    if reuse:
        if ledger_sha != saved_ledger or oracle_sha != saved_oracle:
            raise ValueError("Frozen GET ledger or logical KV byte oracle differs from original capture")
    elif path is not None:
        path = Path(path)
        with tempfile.NamedTemporaryFile(dir=path.parent, prefix=path.name + '.', delete=False) as temp:
            try:
                np.savez(temp, descriptors=descriptors, row_counts=counts, geometry=geometry,
                         ledger_sha256=ledger_sha, oracle_sha256=oracle_sha)
                temp.close()
                os.replace(temp.name, path)
            finally:
                Path(temp.name).unlink(missing_ok=True)
    return descriptors, expected, ledger_sha, oracle_sha


def measure_prefilled_post(torch, graph, stream, expanded, output, plans, counts, payload,
                           pages, check_leases, warmup, iterations):
    """Replay just the gated Post consumers. No descriptor or gate changes inside this graph."""
    from reporting import timing_summary

    ledger, records, ledger_sha, oracle_sha = _freeze(
        torch, expanded, output, plans, counts, payload, pages, None, False)
    dst = torch.from_numpy(ledger[:, 2].astype(np.int64))
    # Keep a single host mirror. Transfer a poisoned copy before restoring
    # the oracle and bound temporary D2H storage during the full comparison.
    expected = output.detach().to("cpu", copy=True)
    expected[dst] = torch.bitwise_not(records)
    device_copy = expected.to(output.device, copy=True)
    expected[dst] = records

    def restore():
        output.copy_(device_copy)

    def verify(step):
        check_leases()
        for first in range(0, len(output), 16384):
            span = slice(first, first + 16384)
            if not torch.equal(output[span].cpu(), expected[span]):
                raise AssertionError(f"Prefilled Post GET missed payload bytes or changed unrelated slots at {step}")

    for _ in range(warmup):
        restore()
        graph.replay()
        stream.synchronize()
    times = replay_graph_samples(torch, graph, stream, restore, iterations, validate_step=verify)
    return dict(reads=len(ledger), payload_bytes=len(ledger) * TOKEN_BYTES, row_counts=list(counts),
                ledger_sha256=ledger_sha, source_sha256=_digest(ledger[:, :2].astype("<i4")),
                oracle_sha256=oracle_sha, timing=timing_summary(times), checked=len(times),
                gates_open=len(plans), correctness="PASS")


def _device_requests(torch, descriptors, counts, rows_per_chunk, device):
    nodes, start = [], 0
    for begin in range(0, len(counts), rows_per_chunk):
        end = min(begin + rows_per_chunk, len(counts))
        n = sum(counts[begin:end])
        # Aligned allocations preserve the sequence even for odd chunk starts.
        # Empty chunks retain an inactive descriptor and a device count of zero.
        rows = descriptors[start:start + n] if n else np.full((1, 3), -1, dtype=np.int32)
        columns = tuple(torch.from_numpy(rows[:, i].copy()).to(device) for i in range(3))
        count = torch.tensor([n], device=device, dtype=torch.int32)
        nodes.append((begin, end, n, *columns, count))
        start += n
    return nodes


def _profile(backend, snapshots, nodes):
    records = []
    for snapshot, (begin, end, n, *_) in zip(snapshots, nodes, strict=True):
        if sum(int(p['active_requests']) for p in snapshot) != n:
            raise ValueError(f"Profile accounted for different {backend} reads at rows [{begin},{end})")
        record = dict(begin_row=begin, end_row=end, reads=n)
        if backend == 'ccu':
            p, = snapshot
            c = p['ccu']
            if c['used_host_table'] or int(c['reads']) != n:
                raise ValueError("CCU did not use the frozen device descriptor plan")
            start, done, resolve = int(p['kernel_start_cycle']), int(p['kernel_finish_cycle']), int(c['resolve_cycles'])
            valid = 0 < start <= start + resolve < done and done - start - resolve == int(c['device_ccu_cycles'])
            bounds = dict(resolver_entry_tick=start, stage1_end_tick=start + resolve, join_stamp_tick=done,
                          resolver_ticks=resolve, stage1_end_to_join_ticks=done - start - resolve)
        else:
            active = [p for p in snapshot if p['active_requests']]
            if len(snapshot) != 4:
                raise ValueError(f"AIV-direct expected four configured worker status records, got {len(snapshot)}")
            record.update(configured_workers=len(snapshot), active_workers=len(active))
            valid = bool(active) and all(0 < int(p['kernel_start_cycle']) <= int(p['first_doorbell_cycle'])
                                         <= int(p['completion_done_cycle']) <= int(p['kernel_finish_cycle'])
                                         for p in active)
            bounds = {}
            if valid:
                start = min(int(p['kernel_start_cycle']) for p in active)
                first = min(int(p['first_doorbell_cycle']) for p in active)
                last = max(int(p['completion_done_cycle']) for p in active)
                done = max(int(p['kernel_finish_cycle']) for p in active)
                bounds = dict(first_worker_entry_tick=start, first_doorbell_tick=first,
                              last_cq_observed_tick=last, last_worker_finish_tick=done,
                              entry_to_first_doorbell_ticks=first - start, first_doorbell_to_last_cq_ticks=last - first)
        record['clock_status'] = 'observed' if valid else 'unavailable'
        if valid:
            record.update(bounds)
        records.append(record)
    return dict(replays=1, clock='GetSystemCycle', unit='device ticks', nodes=records,
                bounds=('stage1 end is a lower bound for first payload GET; the stage2 join stamp bounds final '
                        'completion from above' if backend == 'ccu' else
                        'device software timestamps after the first doorbell submission and after the last worker finishes '
                        'CQ draining and queue bookkeeping'))


@contextmanager
def _cleanup_preserving_failure():
    prior = sys.exc_info()[1]
    try:
        yield
    except Exception as error:
        if prior is None:
            raise
        message = f"Transport GET cleanup also failed: {error}"
        if hasattr(prior, "add_note"):
            prior.add_note(message)
        else:
            print(message, file=sys.stderr, flush=True)


# KVAF 612aac36, access_operator/algorithms/get/direct/urma_aiv/include/batch_get_abi.h.
# Each leased node has its own KvafBatchGetCoreStatus[worker_count]. Only the
# first cache line is written on clean replays; the optional profile follows it.
_AIV_STATUS_BYTES = 1216
_AIV_STATUS_MAGIC = 0x4B5641464247444F
_AIV_STATUS_HEADER = struct.Struct("<8Q")


def _aiv_replay_status(runtime, leases, nodes):
    memcpy = ctypes.CDLL("libascendcl.so").aclrtMemcpy
    memcpy.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
    memcpy.restype = ctypes.c_int
    reports = []
    for lease, (begin, end, reads, *_) in zip(leases, nodes, strict=True):
        resources = runtime.get_graph_urma_resources(lease)
        workers, address = int(resources["worker_count"]), int(resources["device_core_status"])
        if workers != 4 or not address:
            raise ValueError(f"AIV-direct status unavailable for rows [{begin},{end}): workers={workers}")
        reports.append((begin, end, reads, address))
    if len({address for _, _, _, address in reports}) != len(reports):
        raise ValueError("AIV-direct graph leases share a core status buffer")
    buffer = ctypes.create_string_buffer(4 * _AIV_STATUS_BYTES)

    def check():
        for begin, end, reads, address in reports:
            rc = memcpy(buffer, len(buffer), address, len(buffer), 2)  # ACL_MEMCPY_DEVICE_TO_HOST
            if rc:
                raise RuntimeError(f"aclrtMemcpy(AIV-direct status) failed at rows [{begin},{end}): {rc}")
            processed = 0
            for worker in range(4):
                magic, n, result, _, _, _, failed, _ = _AIV_STATUS_HEADER.unpack_from(buffer, worker * _AIV_STATUS_BYTES)
                if magic != _AIV_STATUS_MAGIC or result:
                    raise RuntimeError(f"AIV-direct rows [{begin},{end}) worker {worker}: magic={magic:#x}, "
                                       f"result={result}, processed={n}, failed_request_index={failed}")
                processed += n
            if processed != reads:
                raise ValueError(f"AIV-direct rows [{begin},{end}) processed {processed} of {reads} frozen GETs")
    return check


def _capture_samples(torch, runtime, execution, backend, expanded, output, nodes, stream,
                     reset, verify, *, instrumented):
    capture = torch.npu.Stream(device=output.device)
    graph = None
    lease_group = CcuPipeline(runtime, execution, output, capture, [max(1, node[2]) for node in nodes], serial=True)
    successful_profile = False
    if instrumented:
        runtime.start_batch_get_kernel_profile(execution=execution)
    try:
        lease_group.prepare()
        leases = lease_group.leases
        aiv_status = _aiv_replay_status(runtime, leases, nodes) if backend == 'aiv' else None
        stream.synchronize()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=capture):
            for i, (_, _, _, indices, offsets, destinations, count) in enumerate(nodes):
                runtime.batch_get(expanded.addresses, expanded.valid, indices, offsets, count, destinations,
                                  output, stream=capture, synchronize=False, execution=execution, graph_lease=leases[i])
        capture.synchronize()

        def validate(step):
            # The replay stream/event has completed. CCU implements the SDK
            # status call; AIV Direct publishes its status in each node's HBM.
            if aiv_status is not None:
                aiv_status()
            else:
                for lease in leases:
                    runtime.check_batch_get_status(capture, execution=execution, graph_lease=lease)
            verify(step)

        if not instrumented:
            for step in range(2):
                reset()
                graph.replay()
                stream.synchronize()
                validate(-step - 1)
            return replay_graph_samples(torch, graph, stream, reset, 10, validate_step=validate)
        samples = replay_graph_samples(torch, graph, stream, reset, 1, validate_step=validate)
        snapshots = [runtime.batch_get_kernel_profile(execution=execution, graph_lease=leases[i])
                     for i in range(len(nodes))]
        result = _profile(backend, snapshots, nodes)
        result['event_us'] = samples[0]
        successful_profile = True
        return result
    finally:
        with _cleanup_preserving_failure():
            try:
                stream.synchronize()
                capture.synchronize()
                lease_group.close(graph, discard_result=not successful_profile)
            finally:
                # The SDK stop call reads the last completed profile. Preserve
                # the replay/cleanup failure if there is no snapshot to read.
                if instrumented:
                    with _cleanup_preserving_failure():
                        runtime.stop_batch_get_kernel_profile(execution=execution)


def run_frozen_transport_probe(torch, kvaf, runtime, expanded, bound_output, gather_plans,
                               first_counts, payload, pages, stream, *, ledger_path, reuse_ledger=False, ccu_rows_only=False):
    """Run after the fresh profiled fused graph completed and released its leases."""
    counts = list(map(int, first_counts))
    if len(counts) != 20 or sum(counts) != 14499:
        raise ValueError(f"Expected the G7 BS20 14499-miss replay, got BS={len(counts)} reads={sum(counts)}")
    ledger, expected, ledger_sha, oracle_sha = _freeze(torch, expanded, bound_output, gather_plans,
                                                       counts, payload, pages, ledger_path, reuse_ledger)
    original = bound_output.detach().cpu().clone()
    dst = torch.from_numpy(ledger[:, 2].astype(np.int64))
    if not reuse_ledger and not torch.equal(original[dst], expected):
        raise AssertionError("Published fused GET data differs from the logical token payload oracle")
    expected_output = original.clone()
    expected_output[dst] = expected
    poisoned = expected_output.clone()
    poisoned[dst] = torch.bitwise_not(expected)
    poison_device = poisoned.to(bound_output.device)
    del poisoned

    def reset():
        bound_output.copy_(poison_device)

    def verify(step):
        if not torch.equal(bound_output.cpu(), expected_output):
            raise AssertionError(f"Frozen transport changed an unrelated slot or missed requested bytes on replay {step}")

    reads = len(ledger)
    payload_bytes = reads * TOKEN_BYTES
    measurements = {}
    try:
        widths = [len(counts)] if reuse_ledger else [len(counts), 4]
        if ccu_rows_only:
            widths = [4]
        backends = ['ccu'] if ccu_rows_only or reuse_ledger else ['aiv', 'ccu']
        for width in widths:
            nodes = _device_requests(torch, ledger, counts, width, bound_output.device)
            for backend in backends:
                execution = kvaf.GetExecutionConfig('urma', backend, 'direct')
                key = backend + ('_whole' if width == len(counts) else '_rows4')
                args = (torch, runtime, execution, backend, expanded, bound_output, nodes, stream, reset, verify)
                samples = _capture_samples(*args, instrumented=False)
                if len(samples) != 10 or not all(math.isfinite(v) and v > 0 for v in samples):
                    raise ValueError(f"Invalid {key} clean replay samples")
                profile = _capture_samples(*args, instrumented=True)
                average, p50 = mean(samples), median(samples)
                effective = payload_bytes / (average * 1000)
                measurements[key] = dict(samples_us=samples, mean_us=average, p50_us=p50, effective_GBps=effective,
                                         chunks=[dict(begin_row=n[0], end_row=n[1], reads=n[2]) for n in nodes],
                                         profile=profile, correctness='PASS')
                print(f"TRANSPORT backend={key} ledger={ledger_sha} reads={reads} bytes={payload_bytes} "
                      f"warmup_replays=2 measured_replays=10 mean_us={average:.2f} p50_us={p50:.2f} effective_GBps={effective:.3f} "
                      f"correctness=PASS", flush=True)
                for record in profile['nodes']:
                    print(f"TRANSPORT_PROFILE backend={key} " + ' '.join(f'{k}={v}' for k, v in record.items()), flush=True)
    finally:
        with _cleanup_preserving_failure():
            bound_output.copy_(original)
            stream.synchronize()
    return dict(ledger_sha256=ledger_sha, oracle_sha256=oracle_sha, ledger_mode='reused' if reuse_ledger else 'captured',
                same_order=True, row_counts=counts, reads=reads, payload_bytes=payload_bytes, measurements=measurements,
                bandwidth_definition='requested payload bytes / mean whole GET-only graph event duration, decimal GB/s')
