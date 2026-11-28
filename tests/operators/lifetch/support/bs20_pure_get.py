# SPDX-License-Identifier: Apache-2.0
"""Replay final GETs in the resident diagnostic lease, using only prepared SQs, private CQs and row handoff."""
import ctypes
import fcntl
import hashlib
import math
from pathlib import Path
import struct
import subprocess
import tempfile

import numpy as np


def load_library(state, repo):
    from kvip.runtime.build import build_failure, kvaf_build_paths

    _, normal, sdk, soc, _ = state.large_window_build_args
    cann, headers = kvaf_build_paths(sdk)
    src = Path(__file__).with_name("pure_get_native")
    h = hashlib.sha256(str(normal).encode())
    for file in sorted(src.iterdir()):
        if file.is_file():
            h.update(file.read_bytes())
    root = normal.parent / ("bs20-pure-get-" + h.hexdigest()[:16])
    root.mkdir(exist_ok=True)
    lib = root / "libpure_get_bridge.so"
    with (root / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.is_file():
            with tempfile.TemporaryDirectory(dir=root) as build, (root / "build.log").open("w") as log:
                op = Path(repo) / "csrc/operators/lightning_indexer_with_fetch"
                for cmd in (["cmake", "-S", str(src), "-B", build, f"-DOP={op}", f"-DSOC_VERSION={soc}",
                             f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}"],
                            ["cmake", "--build", build, "--target", "pure_get_bridge", "--parallel", "2"]):
                    result = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT)
                    if result.returncode:
                        log.flush()
                        raise build_failure(root / "build.log", "same-queue pure GET", result.returncode)
                (Path(build)/lib.name).replace(lib)
    library = ctypes.CDLL(str(lib))
    launch = library.kvip_pure_get
    launch.argtypes, launch.restype = [ctypes.c_void_p] * 2, ctypes.c_uint32
    return launch


def routes(assignments):
    """Resolve the exact 16 team chains from the preceding ten-state graph's receipts."""
    if len(assignments) != 20 or sorted(x["row"] for x in assignments) != list(range(20)):
        raise ValueError("Missing unique row assignments")
    order = np.full(36, 20, dtype="<i4")
    for a in assignments:
        predecessor = a["predecessor"]
        if not 0 <= a["team"] < 16 or (predecessor is not None and not 0 <= predecessor < 20):
            raise ValueError("Invalid predecessor")
        ix = a["team"] if predecessor is None else 16 + predecessor
        if order[ix] != 20:
            raise ValueError("Duplicated first or successor row")
        order[ix] = a["row"]
    seen = set()
    claim = {a["row"]: a["team"] for a in assignments}
    for team, first in enumerate(order[:16]):
        if first == 20:
            raise ValueError("Missing primary row")
        row = first
        while row != 20:
            if row in seen or claim[row] != team:
                raise ValueError("Cross-team or cyclic handoff")
            seen.add(row)
            row = order[16+row]
    if len(seen) != 20:
        raise ValueError("Disconnected row")
    return order


def prepare(state, journal, tail, failed):
    torch = state.torch
    decoded = tail["decoded"]
    observed = {(v["row"], v["query"]-1): v for v in decoded["qs"]}
    route = routes(decoded["team_assignments"])
    terminal = state.forward.terminal
    owners = state.workspace.inputs.row_owners.cpu().tolist()
    if (state.batch != 20 or state.token_bytes != 656 or len(owners) != 20
            or len(terminal.bindings) != 80 or len(set(terminal.queue_views)) != 80):
        raise ValueError("Unexpected pure GET geometry or shared private queue")
    plan = np.zeros((80, 8), dtype="<u4")
    words, slots, expected, identities = [], [], [], []
    count = 0
    for i, binding in enumerate(terminal.bindings):
        r, q = divmod(i, 4)
        events = journal[f"r{r}_q{q}"]
        ends = [b["prefix_end"] for b in observed[r,q]["batches"]]
        if (len(ends)>4 or ends!=sorted(set(ends)) or any(e<=0 for e in ends)
                or (ends[-1] if ends else 0)!=len(events) or len(events)>=binding.template[17]
                or binding.row != r or binding.query != q or binding.view != terminal.queue_views[i]
                or binding.output_address != state.output.data_ptr()
                or not 0 <= owners[r] < state.output.shape[0]):
            raise ValueError(f"Invalid journal prefix, lease or output for R{r} Q{q+1}")
        plan[i, :3+len(ends)] = [count, len(events), len(ends), *ends]
        identities.append((binding.queue_address, binding.entity_address))
        if not len(events):
            continue
        pos, token, page, offset, slot = events.T
        if (np.any(pos < 0) or np.any(pos >= state.history) or np.any(token < 0) or np.any(token>=state.history)
                or np.any(slot < 0) or np.any(slot>=state.resident)
                or not np.array_equal(state.pages.page_indices[r, token//128], page)
                or not np.array_equal(token%128*656, offset)):
            raise ValueError("GET tuple out of registered bounds")
        remote = state.logical_addresses[r,token].astype("<u8")
        flat = owners[r] * state.stride + slot.astype(np.int64)
        local = np.uint64(binding.output_address) + flat.astype("<u8") * np.uint64(656)
        if not remote.all():
            raise ValueError("Unregistered source")
        w = np.tile(np.array(binding.template[:16], dtype="<u4"), (len(events),1))
        w[:,10:12] = remote.reshape(-1,1).view("<u4")
        w[:,14:16] = local.reshape(-1,1).view("<u4")
        words.append(w)
        slots.append(flat)
        expected.append(state.pages.token_payload(r, token))
        count += len(events)
    if not count:
        raise ValueError("Pure GET requires a nonempty final workload")
    flat = np.concatenate(slots)
    expected = np.concatenate(expected)
    if len(set(flat.tolist())) != count or expected.shape != (count,656):
        raise ValueError("Reused HBM destination or incomplete payload")
    def upload(data):
        return torch.from_numpy(np.ascontiguousarray(data)).to(state.device)
    indices = upload(flat)
    hot = state.output.view(-1,656)
    if not np.array_equal(hot.index_select(0,indices).cpu().numpy(), expected):
        raise ValueError("Diagnostic bytes and replay payload differ at selected HBM destinations")
    image = np.concatenate(words)
    receipts = torch.zeros((80,32),dtype=torch.int64,device=state.device)
    arrays = [terminal.args, upload(image.view("<i4")), upload(plan.view("<i4")), upload(route),
              receipts, torch.zeros((20,32),dtype=torch.int32,device=state.device), failed]
    ptrs = struct.pack("<7Q", *(t.data_ptr() for t in arrays))
    binding = torch.tensor(list(ptrs),dtype=torch.uint8,device=state.device)
    # Keep prepared bindings and all buffers live through graph destruction and readback.
    return dict(binding=binding, arrays=arrays, indices=indices, hot=hot, expected=expected,
                poison=upload(np.bitwise_not(expected)), plan=plan, receipts=receipts,
                identities=identities, digest=hashlib.sha256(image.tobytes()+plan.tobytes()+route.tobytes()).hexdigest())


def read_call(call, ordinal, mhz):
    clocks = call["receipts"].cpu().numpy().view("<u8")
    begins, posted, ends = [], [], []
    per_q = []
    nbytes = 0
    for i, plan in enumerate(call["plan"]):
        c = [int(t) for t in clocks[i]]
        own, n = int(plan[1]), int(plan[2])
        if (tuple(c[2:4]) != call["identities"][i] or c[4]-c[0] != own
                or c[5]-c[1] != n or c[6] != n or c[7]):
            raise RuntimeError(f"Pure GET private SQ/CQ deltas or live entity mismatch in state {ordinal} Q{i}")
        batches = []
        for b in range(n):
            start, post_end, cq = c[8+b*3:11+b*3]
            if not 0 < start <= post_end <= cq or (b and start < batches[-1][-1]):
                raise ValueError("Pure GET counter chronology invalid")
            batches.append([start,post_end,cq])
            begins.append(start)
            posted.append(post_end)
            ends.append(cq)
        per_q.append(dict(row=i//4, query=i%4+1, tokens=own, prefix_ends=plan[3:3+n].tolist(),
                          post_begin_post_end_cq_cycles=batches))
        nbytes += own*656
    elapsed = (max(ends)-min(begins))/mhz
    if elapsed <= 0:
        raise ValueError("Empty transfer interval")
    if not np.array_equal(call["hot"].index_select(0,call["indices"]).cpu().numpy(), call["expected"]):
        raise ValueError(f"Pure GET destination payload mismatch in state {ordinal}")
    return dict(ordinal=ordinal, bytes=nbytes, first_post_to_last_cq_us=elapsed,
                first_post_end_to_last_cq_us=(max(ends)-min(posted))/mhz,
                gb_per_s=nbytes/(elapsed*1000), private_cqes=len(ends),
                private_queues_checked=80, overwritten_tokens=nbytes//656,
                live_address_queue_plan_sha256=call["digest"], per_q=per_q)


def measure(torch, states, journals, tails, mhz, repo, quarantine):
    """One separate ten-state graph after validating the ten fused calls; only final Q reads are issued."""
    if len(states)!=10 or len(journals)!=10 or len(tails)!=10 or not math.isfinite(mhz) or mhz<=0:
        raise ValueError("Ten fused journals and calibrated counter required")
    if len({id(s.lease) for s in states})!=1 or len({s.output.data_ptr() for s in states})!=10:
        raise ValueError("Missing original lease or per-state HBM allocations")
    launch = load_library(states[0],repo)
    stream = torch.npu.current_stream(states[0].device)
    failed = torch.zeros(32,dtype=torch.int32,device=states[0].device)
    calls = [prepare(s,j,t,failed) for s,j,t in zip(states,journals,tails,strict=True)]
    graph = torch.npu.NPUGraph()
    capture = torch.npu.Stream()
    stream.synchronize()
    pending = False
    try:
        with states[0].lease.capture_scope(), torch.npu.stream(capture):
            pending = True
            with torch.npu.graph(graph,stream=capture):
                for c in calls:
                    rc = launch(capture.npu_stream,c["binding"].data_ptr())
                    if rc:
                        raise RuntimeError(f"Pure GET capture launch failed ({rc})")
            capture.synchronize()
        if int(failed[0].item()):
            raise RuntimeError("Pure GET capture failed to retire a private queue")
        pending = False
        for c in calls:
            c["hot"].index_copy_(0,c["indices"],c["poison"])
        stream.synchronize()
        pending = True
        graph.replay()
        stream.synchronize()
        if int(failed[0].item()):
            raise RuntimeError("Pure GET SQ/CQ failure")
        results = [read_call(c,i,mhz) for i,c in enumerate(calls)]
        pending = False
        return dict(correctness="PASS", calls=results, clock_mhz=mhz, graph_submissions=1,
                    stage="prepared private SQ / first Post begin through last software-observed CQ",
                    inherited="live queue bindings, DDR and HBM addresses, Q order, per-Q cuts, 16-team row routes",
                    excludes="LI, prefetch, TopK, Index, WQE preparation, HBM poisoning and payload readback")
    except BaseException as error:
        if pending:
            quarantine("pure_get_completion_uncertain",error)
        raise
    finally:
        if not pending:
            graph.reset()
            stream.synchronize()
