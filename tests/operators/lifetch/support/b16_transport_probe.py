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
from types import SimpleNamespace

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


def freeze_post(torch, expanded, output, plans, counts, payload, pages, path):
    """Match a validated Post replay against the common AIV-derived ledger."""
    if path is None or len(counts) != 20 or [(p.begin, p.end) for p in plans] != [(i, i+4) for i in range(0, 20, 4)]:
        raise ValueError("Expected five ordered Post lists and a run-local ledger")
    frozen = _freeze(torch, expanded, output, plans, counts, payload, pages, path, True)
    # Q lanes reserve slots by arrival. The packed order and assigned
    # destinations may change, but the per-owner miss multiset must not.
    def source_keys(rows):
        return np.sort(rows[:, 0].astype(np.int64) * (BLOCK * TOKEN_BYTES) + rows[:, 1])
    if not np.array_equal(source_keys(_published(plans, counts)), source_keys(frozen[0])):
        raise ValueError("Local Post sources differ from the frozen per-owner misses")
    return frozen


def load_post_columns(torch, plans, lengths, ledger):
    """Install in the live consumer leases, then read back the three ordered columns."""
    if (len(lengths) != len(plans) or len(plans) not in (1, 5) or ledger.dtype != np.int32
            or min(lengths) < 0 or ledger.shape != (sum(lengths), 3)):
        raise ValueError("Invalid Post prefill geometry")
    start = 0
    for plan, n in zip(plans, lengths):
        *columns, count = plan.columns
        if (len(columns) != 3 or count.numel() != 1 or count.dtype != torch.int32 or
                any(c.numel() < n or c.dtype != torch.int32 or not c.is_contiguous() for c in columns)):
            raise ValueError("Invalid Post prefill column capacity or dtype")
        for column, values in zip(columns, ledger[start:start+n].T):
            column[:n].copy_(torch.from_numpy(values.copy()))
        count.fill_(n)
        start += n
    chunks = [SimpleNamespace(begin=i, end=i+1, columns=p.columns) for i, p in enumerate(plans)]
    if not np.array_equal(_published(chunks, lengths), ledger):
        raise ValueError("Post prefill readback differs from the frozen ledger")


def _post_payload_check(torch, output, frozen, *, validated_output=None):
    ledger, records, _, _ = frozen
    dst = torch.from_numpy(ledger[:, 2].astype(np.int64))
    # Keep a single host mirror. Transfer a poisoned copy before restoring
    # the oracle and bound temporary D2H storage during the full comparison.
    expected = validated_output
    if expected is None:
        expected = output.detach().to("cpu", copy=True)
    elif expected.shape != output.shape or not torch.equal(expected[dst], records):
        raise AssertionError("AIV miss list disagrees with the final validated payload")
    expected[dst] = torch.bitwise_not(records)
    device_copy = expected.to(output.device, copy=True)
    expected[dst] = records

    def restore():
        output.copy_(device_copy)

    def verify(step):
        for first in range(0, len(output), 16384):
            span = slice(first, first + 16384)
            if not torch.equal(output[span].cpu(), expected[span]):
                raise AssertionError(f"Prefilled Post GET missed payload bytes or changed unrelated slots at {step}")
    return restore, verify


def _post_evidence(frozen, counts, lengths, times, *, capture=False):
    from reporting import timing_summary
    ledger, _, ledger_sha, oracle_sha = frozen
    return dict(reads=len(ledger), payload_bytes=len(ledger) * TOKEN_BYTES, row_counts=list(counts),
                ledger_sha256=ledger_sha, source_sha256=_digest(ledger[:, :2].astype("<i4")),
                oracle_sha256=oracle_sha, timing=timing_summary(times), checked=len(times),
                ledger_mode="captured" if capture else "reused", group_reads=lengths,
                gates_open=0 if capture else len(lengths), correctness="PASS")


def measure_aiv_whole(torch, runtime, get, expanded, output, validated_output, stream, counts, tokens, slots,
                      physical_slots, payload, pages, path):
    """After the fused AIV lease retires, replay the final miss list in row order."""
    batch = len(counts)
    tokens, slots = (v.detach().cpu().reshape(batch, -1) for v in (tokens, slots))
    parts = []
    for row, n in enumerate(counts):
        ids = tokens[row, :n]
        dst = physical_slots(row, slots[row, :n].long()).to(torch.int32)
        parts.append(torch.stack((row * pages + ids // BLOCK, (ids % BLOCK) * TOKEN_BYTES, dst), dim=1))
    columns = (*torch.cat(parts).T, torch.tensor([sum(counts)], dtype=torch.int32))
    plan = SimpleNamespace(begin=0, end=batch, columns=columns)
    frozen = _freeze(torch, expanded, output, [plan], counts, payload, pages, path, False)
    restore, verify = _post_payload_check(torch, output, frozen, validated_output=validated_output)
    nodes = _device_requests(torch, frozen[0], counts, batch, output.device)
    times = _capture_samples(torch, runtime, get, "aiv", expanded, output, nodes, stream, restore, verify,
                             instrumented=False)
    return _post_evidence(frozen, counts, [sum(counts)], times, capture=True)


# Relative to the first gate. Median fastchain header intervals from hKTzvv.
GATE_DELAY_TICKS = (0, 53801, 108004, 157542, 209415)
GATE_ORDER = "ABBA" * 5


def measure_aiv_budgets(torch, graph, stream, reset, binding, limited, probe, check):
    """Measure sensitivity to the configured Fetch limit on the original AIV graph."""
    from b16_ccu_probe import CALLS, compare_outputs
    from reporting import timing_summary

    # FetchBindings packs the jetty count and credit budget in word 11.
    # Reject a change to any other field, especially a queue pointer or depth.
    original = binding.clone()
    full, small = original.cpu().tolist(), limited.cpu().tolist()
    if (len(full) != 13 or full[11] != ((1280 << 32) | 1) or full[12] >> 32 != 4 or
            small != full[:11] + [(896 << 32) | 1] + full[12:] or not probe.retained):
        raise ValueError("AIV budget control requires the checked 1280-credit Fetch graph")
    observed = {key: type(probe)("aiv") for key in "AB"}
    checkpoints = []

    def prepare():
        reset()
        binding.copy_(original if GATE_ORDER[len(checkpoints)] == "A" else limited)

    def validate(step):
        inspector = observed[GATE_ORDER[step]]
        checkpoints.append(check(len(inspector.checks), inspector))

    try:
        times = replay_graph_samples(torch, graph, stream, prepare, len(GATE_ORDER), validate_step=validate)
    finally:
        binding.copy_(original)
        stream.synchronize()
    if len(times) != len(GATE_ORDER) or len(checkpoints) != len(times):
        raise ValueError("Incomplete AIV budget control")

    def evidence(p):
        return dict(arm="aiv", checked=p.checks, query_evidence=p.query_evidence, cache_evidence=p.cache_evidence)

    result = dict(order=GATE_ORDER)
    for key, budget in (("A", 1280), ("B", 896)):
        inspector = observed[key]
        if len(inspector.checks) != CALLS or any(c["counts"] != probe.checks[0]["counts"] for c in inspector.checks):
            raise AssertionError("AIV budget changed the GET list counts")
        compare_outputs(evidence(probe), evidence(inspector))
        indices = [i for i, mode in enumerate(GATE_ORDER) if mode == key]
        result[key] = dict(limit=budget, checked=CALLS, cq_completed=[checkpoints[i] for i in indices],
                           **timing_summary([times[i] for i in indices]))
    return result


def check_gate_stamps(ticks, first_done, delayed):
    """Bound issue times using the completion of the first uncached write."""
    if (not isinstance(ticks, list) or len(ticks) != 5 or type(delayed) is not bool or
            any(type(t) is not int or not 0 < t < 1 << 63 for t in [*ticks, first_done]) or
            any(a >= b for a, b in zip(ticks, ticks[1:])) or not ticks[0] <= first_done < ticks[1]):
        raise ValueError(f"Invalid Post gate stamps {ticks}, first completion {first_done}")
    for i in range(1, 5):
        target = GATE_DELAY_TICKS[i] if delayed else 0
        # Less than half the shortest interval. Reject late releases that
        # would make the nominal schedules indistinguishable.
        if not target <= ticks[i] - first_done <= target + 24000:
            raise ValueError(f"Post gate {i} issued at {ticks[i] - first_done} ticks, target {target}")


def _measure_post_gates(torch, graph, stream, control, restore, check, warmup, replay_fence=None):
    warm = "AB" * warmup
    schedule = warm + GATE_ORDER
    # Refresh the mode and poison the report outside every event pair. The
    # same graph, input tensor, leases and five descriptor lists stay alive.
    requests = torch.tensor([
        [*(GATE_DELAY_TICKS if mode == "B" else (0,) * 5), i + 1, 0, 0, *([-1] * 8)]
        for i, mode in enumerate(schedule)
    ], dtype=torch.int64, device="cpu")
    reports = []

    def prepare():
        restore()
        control.copy_(requests[len(reports)])

    def validate(step):
        check(step)
        index = len(reports)
        words = control.cpu().tolist()
        ticks, first_done, error, replay_id = words[8:13], *words[13:16]
        if error or replay_id != index + 1 or words[:8] != requests[index, :8].tolist():
            raise ValueError(f"Invalid Post gate replay {index + 1}, control={words}")
        check_gate_stamps(ticks, first_done, schedule[index] == "B")
        if reports and ticks[0] <= reports[-1][0][-1]:
            raise ValueError("Post gate clocks did not advance across replays")
        reports.append((ticks, first_done))

    for i in range(len(warm)):
        prepare()
        stream.synchronize()
        graph.replay()
        if replay_fence:
            replay_fence(stream)
        else:
            stream.synchronize()
        validate(i)
    times = replay_graph_samples(torch, graph, stream, prepare, len(GATE_ORDER), validate_step=validate,
                                 replay_fence=replay_fence)
    if len(times) != len(GATE_ORDER) or len(reports) != len(schedule):
        raise ValueError("Incomplete Post gate experiment")
    return times, reports[len(warm):]


def measure_prefilled_post(torch, graph, stream, output, lengths, counts, frozen,
                           check_leases, warmup, iterations, *, gate_control=None, replay_fence=None):
    """Replay the same prefilled consumers, optionally with controlled launch gates."""
    restore, verify = _post_payload_check(torch, output, frozen)

    def check(step):
        check_leases()
        verify(step)

    if gate_control is not None:
        if (len(lengths) != 5 or iterations != 10 or warmup < 0 or gate_control.shape != (16,) or
                gate_control.dtype != torch.int64 or gate_control.device != output.device or
                not gate_control.is_contiguous() or gate_control.data_ptr() % 64):
            raise ValueError("Expected five Post leases, ten samples per arm and aligned int64[16] control")
        times, reports = _measure_post_gates(torch, graph, stream, gate_control, restore, check, warmup, replay_fence)
        result = dict(order=GATE_ORDER, delayed_ticks=list(GATE_DELAY_TICKS))
        for mode, key in (("A", "open"), ("B", "delayed")):
            selected = [i for i, arm in enumerate(GATE_ORDER) if arm == mode]
            evidence = _post_evidence(frozen, counts, lengths, [times[i] for i in selected])
            evidence.update(gates_open=0, release_ticks=[reports[i][0] for i in selected],
                            first_done_ticks=[reports[i][1] for i in selected])
            result[key] = evidence
        return result

    for _ in range(warmup):
        restore()
        graph.replay()
        stream.synchronize()
        check_leases()
    times = replay_graph_samples(torch, graph, stream, restore, iterations, validate_step=check)
    return _post_evidence(frozen, counts, lengths, times)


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
