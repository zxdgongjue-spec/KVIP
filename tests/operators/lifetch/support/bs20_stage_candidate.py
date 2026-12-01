# SPDX-License-Identifier: Apache-2.0
"""Bind an isolated fixed-batch Q4 tail to the timed graph; LI and transport leases stay resident."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from terminal_two_row_native.lease_guard import checked_workspace

BATCHES = (20, 24, 28, 32)
ARMS = {"row_order": 0, "stage_order": 1, "fine_order": 2}


def build(timed_repo, normal, sdk_build, soc, arm, batch=20, *, flow=False, clocks=False,
          visibility=False, ready_prefix=False, final_batches=4, final_shape="original", post_cores=0,
          row_owned_prefetch=False, private_progress=False, private_token_cap=0, private_pipeline=False):
    from kvip.runtime.build import build_failure, kvaf_build_paths

    cann, headers = kvaf_build_paths(sdk_build)
    op = Path(timed_repo).resolve() / "csrc/operators/lightning_indexer_with_fetch"
    support = Path(__file__).resolve().parent
    owned = support / "bs20_stage_native"
    sources = [owned / n for n in ("kernel.cpp","bridge.cpp","CMakeLists.txt","prepare_stages.py",
                                   "route.h","run_rows.h","fine_index.py","fine_progress.h","pair_index.h","pair_pack.h",
                                   "retained_top.h", "window_gate.h")]
    sources += [support / "bs20_overlap_native" / n for n in ("near_row.h","ahead.h")]
    sources += [support / "terminal_two_row_native" / n for n in ("resume.h","device.h","binding_guard.h")]
    if private_pipeline and (not row_owned_prefetch or private_progress or private_token_cap):
        raise ValueError("Private pipeline requires the ordinary-order eight-owner tail without a shared cap")
    if private_token_cap:
        if private_token_cap != 128 or not row_owned_prefetch or private_progress:
            raise ValueError("Private token credit requires the eight-owner, ordinary-order row-prefetch tail")
        sources.append(owned / "fixed_token_credit.h")
    if private_progress and not row_owned_prefetch:
        raise ValueError("Ready-pair retirement requires row-owned prefetch")
    if row_owned_prefetch and post_cores != 8:
        raise ValueError("Row-owned prefetch requires eight private Post/CQ workers")
    if post_cores:
        if (post_cores not in (4, 8, 16) or batch != 32 or arm != "fine_order" or
                flow or clocks or visibility or ready_prefix or final_batches != 4 or final_shape != "original"):
            raise ValueError("Dedicated Post/CQ requires the BS32 original four-prefix plan")
        sources.extend([owned / "fixed_transport.h", owned / "fixed_index.h"])
    if ready_prefix:
        if batch != 32 or arm != "fine_order" or clocks or visibility or flow:
            raise ValueError("Prefix retirement requires the fixed BS32 fine-order tail")
        sources.append(owned / "ready_prefix_tail.py")
    if clocks:
        if arm != "fine_order" or flow or batch not in BATCHES:
            raise ValueError("Staged clocks require a supported fixed-Q4 fine-order tail")
        sources += [owned / "clock_overlay.py", owned / "stage_clock.cmake",
                    support / "terminal_batch_clock_native" / "device-clock.patch"]
    if visibility:
        if not clocks:
            raise ValueError("First-wave visibility requires the staged clock ABI")
        sources += [owned / "visibility_overlay.py", owned / "visibility.h"]
    if final_batches not in (1, 2, 3, 4) or (final_batches != 4 and (arm != "fine_order" or flow or ready_prefix)):
        raise ValueError("Alternative final batch plans require the unmodified fine-order schedule")
    if final_shape not in ("original", "quarter") or (final_shape == "quarter" and final_batches != 3):
        raise ValueError("The quarter first Post requires the three-batch final GET plan")
    key = hashlib.sha256()
    if post_cores:
        key.update(f"dedicated-post-cores={post_cores}\0".encode())
    if row_owned_prefetch:
        key.update(b"row-owned-prefetch\0")
    if private_pipeline:
        key.update(b"private-two-batch-pipeline\0")
    if private_token_cap:
        key.update(f"private-token-cap={private_token_cap}\0".encode())
    if private_progress:
        key.update(b"ready-pair-retirement\0")
    if final_batches != 4:
        key.update(f"long-row-final-batches={final_batches}\0".encode())
    if final_shape != "original":
        key.update(f"long-row-final-shape={final_shape}\0".encode())
    for item in (str(normal), str(cann), str(headers), str(soc), arm, str(batch), str(int(flow))):
        key.update(item.encode() + b"\0")
    for source in (*sources, *sorted(p for p in op.rglob("*") if p.is_file())):
        key.update(source.relative_to(op if source.is_relative_to(op) else support).as_posix().encode() + b"\0")
        key.update(hashlib.sha256(source.read_bytes()).digest())
    identity = key.hexdigest()
    cache = Path(normal).parent / ("bs20-stage-" + identity[:20])
    cache.mkdir(exist_ok=True)
    lib = cache / "libbs20_stages.so"
    log = cache / "build.log"
    with (cache / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp, log.open("w") as output:
                stage = Path(tmp)
                for source in sources:
                    name = "stage_batch_clock.patch" if source.name == "device-clock.patch" else source.name
                    shutil.copyfile(source, stage / name)
                if ready_prefix:
                    with (stage / "CMakeLists.txt").open("a") as cmake:
                        cmake.write('\nexecute_process(COMMAND ${Python3_EXECUTABLE} '
                                    '"${CMAKE_CURRENT_SOURCE_DIR}/ready_prefix_tail.py" '
                                    '"${OP}/op_kernel" "${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" '
                                    'COMMAND_ERROR_IS_FATAL ANY)\n')
                if clocks:
                    with (stage / "CMakeLists.txt").open("a") as cmake:
                        cmake.write('\ninclude("${CMAKE_CURRENT_SOURCE_DIR}/stage_clock.cmake")\n')
                        if visibility:
                            cmake.write('execute_process(COMMAND ${Python3_EXECUTABLE} '
                                        '"${CMAKE_CURRENT_SOURCE_DIR}/visibility_overlay.py" '
                                        '"${CMAKE_CURRENT_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}" '
                                        'COMMAND_ERROR_IS_FATAL ANY)\n')
                for cmd in (
                    ["cmake", "-S", ".", "-B", "build", f"-DOP={op}", f"-DSOC_VERSION={soc}",
                     f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}",
                     f"-DKVIP_STAGE_ORDER={ARMS[arm]}", f"-DKVIP_STAGE_BATCH={batch}",
                     f"-DKVIP_STAGE_FLOW={int(flow)}", f"-DKVIP_STAGE_FINAL_BATCHES={final_batches}",
                     f"-DKVIP_STAGE_FINAL_SHAPE={final_shape}",
                     f"-DKVIP_FIXED_POST_CORES={post_cores}",
                     *(["-DKVIP_FIXED_ROW_PREFETCH=1"] if row_owned_prefetch else []),
                     *(["-DKVIP_FIXED_PRIVATE_PIPE=1"] if private_pipeline else []),
                     *([f"-DKVIP_FIXED_PRIVATE_TOKEN_CAP={private_token_cap}"] if private_token_cap else []),
                     *(["-DKVIP_FIXED_READY_PAIR=1"] if private_progress else []),
                     *(["-DKVIP_STAGE_CLOCKS=1"] if clocks else [])],
                    ["cmake", "--build", "build", "--target", "bs20_stages", "--parallel", "2"],
                ):
                    status = subprocess.run(cmd, cwd=stage, stdout=output, stderr=subprocess.STDOUT)
                    if status.returncode:
                        output.flush()
                        raise build_failure(log, f"BS{batch} paired stages", status.returncode)
                (stage / "build" / lib.name).replace(lib)
    return ctypes.CDLL(str(lib)), identity


def expected_table(values, batch=20):
    counts = np.asarray(values)
    if batch not in BATCHES or counts.shape != (batch,4) or counts.dtype.kind not in "iu" or np.any(counts<0) or np.any(counts>2048):
        raise ValueError(f"Expected {batch} rows with four valid final GET counts")
    table = np.zeros((batch,4,4),dtype=np.int32)
    table[:,:,0] = counts
    table[:,1:,1] = np.cumsum(counts[:,:3],axis=1)
    return table


def attach(states,timed_repo,arm,final_counts=None, *, index_workers=None, flow=None, ready_prefix=False, post_cores=0,
           row_owned_prefetch=False, private_progress=False, private_token_cap=0, private_pipeline=False):
    batch=states[0].batch if states else 0
    if arm not in ARMS or batch not in BATCHES or any(s.batch!=batch or s.large_window_launch.window_policy!="four-ranks"
                         or s.large_window_launch.trace_only for s in states):
        raise ValueError("Expected fixed large-batch Q4 four-window candidate or matched-pair control")
    if index_workers is not None and (arm != "fine_order" or index_workers not in (2,4)):
        raise ValueError("Paired Index needs two or four workers on the fine-order arm")
    if flow is not None and (type(flow) is not bool or batch != 20 or arm != "fine_order" or index_workers is not None):
        raise ValueError("The BS20 first-Post pair requires strict stages and the default Index policy")
    if final_counts is not None and len(final_counts)!=len(states):
        raise ValueError("Missing per-state guarded GET counts")
    _, normal, sdk, soc, _ = states[0].large_window_build_args
    if ready_prefix and ((final_counts is None and not getattr(states[0].large_window_launch, "window_flow", False))
                         or index_workers is not None):
        raise ValueError("The prefix pair needs captured GET counts and the default Index ownership")
    three_batches = os.environ.get("KVIP_LARGE_MATRIX_THREE_BATCH", "0")
    if three_batches not in ("0", "1"):
        raise ValueError("KVIP_LARGE_MATRIX_THREE_BATCH must be 0 or 1")
    batches = os.environ.get("KVIP_LARGE_MATRIX_FINAL_BATCHES", "3" if three_batches == "1" else "4")
    if batches not in ("1", "2", "3", "4") or (three_batches == "1" and batches != "3"):
        raise ValueError("Expected a consistent one- to four-batch final GET policy")
    final_batches = int(batches)
    final_shape = os.environ.get("KVIP_LARGE_MATRIX_FINAL_SHAPE", "original")
    options = {"ready_prefix": True} if ready_prefix else {}
    if row_owned_prefetch:
        if post_cores != 8:
            raise ValueError("Row-owned prefetch requires eight private Post/CQ workers")
        options["row_owned_prefetch"] = True
    if private_pipeline:
        options["private_pipeline"] = True
    if private_token_cap:
        if private_token_cap != 128 or not row_owned_prefetch or private_progress:
            raise ValueError("Private token credit requires the eight-owner, ordinary-order row-prefetch tail")
        options["private_token_cap"] = private_token_cap
    if private_progress:
        if not row_owned_prefetch:
            raise ValueError("Ready-pair retirement requires row-owned prefetch")
        options["private_progress"] = True
    if post_cores:
        if index_workers is not None or flow is not None or ready_prefix:
            raise ValueError("Dedicated Post has exclusive use of binding reserved[7]")
        options["post_cores"] = post_cores
    if final_shape != "original":
        options["final_shape"] = final_shape
    if final_batches != 4:
        options["final_batches"] = final_batches
    lib, identity = build(timed_repo,normal,sdk,soc,arm,batch,flow=flow is not None,**options)
    tail = ctypes.cast(lib.kvip_bs20_tail,ctypes.c_void_p)
    for idx,state in enumerate(states):
        state._dedicated_ready_pair = private_progress
        state._dedicated_private_token_cap = private_token_cap
        state._dedicated_private_pipeline = private_pipeline
        state.terminal_long_row_batches = final_batches
        state.terminal_final_shape = final_shape
        torch=state.torch
        target=state.forward.terminal.workspace.view(torch.int64)
        prior=getattr(state,"_bs20_stage_guard",None)
        if target.numel()!=16 or int(target[15].item())!=(prior.data_ptr() if prior is not None else 0):
            raise ValueError("Terminal binding reserved[8] is occupied")
        checked_workspace(state.forward,batch=batch,validate_only=True)
        if ready_prefix:
            # Binding.reserved[6] is unoccupied on the fixed BS32 paired-tail path.
            tick = getattr(state, "_bs32_first_private_tick", None)
            if int(target[13].item()) != (tick.data_ptr() if tick is not None else 0):
                raise ValueError("First-private-CQ measurement requires unused binding reserved[6]")
            if tick is None:
                tick = torch.zeros((batch,4,16),dtype=torch.int64,device=state.device)
            state._bs32_first_private_tick = tick
            target[13] = tick.data_ptr()
        prior_probe = getattr(state, "_bs20_index_probe", None)
        prior_flow = getattr(state, "_bs20_flow", None)
        prior_policy = prior_flow if prior_flow is not None else prior_probe
        fixed = getattr(state, "_dedicated_scratch", None)
        if fixed is not None:
            if prior_policy is not None or not post_cores:
                raise ValueError("Dedicated workspace already bound to another terminal policy")
            prior_policy = fixed
        if arm == "fine_order" and int(target[14].item()) != (prior_policy.data_ptr() if prior_policy is not None else 0):
            raise ValueError("Terminal binding reserved[7] is occupied")
        if post_cores:
            from dedicated_post_worker import SCRATCH_LINES
            lines = SCRATCH_LINES + (batch if row_owned_prefetch else 0)
            if private_token_cap:
                lines += post_cores
            if fixed is not None and tuple(fixed.shape) != (lines, 16):
                raise ValueError("Rebound dedicated tail requests a different row-clock workspace")
            if fixed is None:
                if prior_policy is not None:
                    raise ValueError("Binding reserved[7] is already in use")
                fixed = torch.zeros((lines, 16), dtype=torch.int64, device=state.device)
                if fixed.data_ptr() % 128:
                    raise ValueError("Dedicated Post workspace requires 128-byte alignment")
                state._dedicated_scratch = fixed
                target[14] = fixed.data_ptr()
        elif flow is not None:
            if prior_flow is None:
                prior_flow = torch.zeros((1 + batch*4, 16), dtype=torch.int64, device=state.device)
            prior_flow[0, 0] = int(flow)
            target[14] = prior_flow.data_ptr()
            state._bs20_flow = prior_flow
            state._bs20_index_probe = None
        elif index_workers is not None or prior_probe is not None or prior_flow is not None:
            state._bs20_flow = None
            if index_workers is None:
                target[14] = 0
                state._bs20_index_probe = None
            else:
                probe = prior_probe
                if probe is None:
                    probe = torch.zeros(16*(1 + 4*batch), dtype=torch.int64, device=state.device)
                else:
                    probe.zero_()
                probe[0] = index_workers
                target[14] = probe.data_ptr()
                state._bs20_index_probe = probe
        if final_counts is None:
            guard=None
        else:
            guard=torch.tensor(expected_table(final_counts[idx],batch),device=state.device)
        target[15] = guard.data_ptr() if guard is not None else 0
        state._bs20_stage_guard = guard
        keep=getattr(state,"_bs20_stage_libraries",None)
        if keep is None:
            keep=state._bs20_stage_libraries=[]
        keep.append(lib)
        hot=ctypes.cast(state.rotating.library.aclrtlaunch_v9_li_large_hot,ctypes.c_void_p)
        launch=state.large_window_launch
        state.forward.terminal_function=lambda a,b,s,shape,launch=launch,hot=hot:launch(a,b,s,shape,hot,tail)
    return f"v9_parallel_terminal_large_bs{batch}_{arm}",identity


def decode_schedule(raw,arm,batch=20):
    if arm not in ARMS or batch not in BATCHES or len(raw)!=128:
        raise ValueError("Unknown paired terminal schedule")
    meta,order,done,successor=(raw[i:i+32] for i in range(0,128,32))
    if meta[0]!=0 or meta[2]!=16 or meta[19]!=1 or sorted(order[:batch])!=list(range(batch)):
        raise ValueError("Unretired team, non-direct route, or invalid row permutation")
    if done[:batch]!=[15]*batch or any(done[batch:]):
        raise ValueError("Missing a member of a completed four-Q team")
    pairs=[]; singles=[]
    for team in range(16):
        first=order[team]
        child=order[31-team] if team>=32-batch else batch
        staged=team>=32-batch and ARMS[arm]
        if successor[first]!=child+1 or meta[3+team]!=1+first+32*(child+1)+1024*int(staged):
            raise ValueError(f"Team {team} took the wrong row or stage path")
        if child<batch:
            if successor[child]!=0:
                raise ValueError("Second request was also a first request")
            pairs.append([first,child])
        else:
            singles.append(first)
    return dict(pairs=pairs,singles=singles,retired_queries=sum(x.bit_count() for x in done),
                staged_pairs=(batch-16)*bool(ARMS[arm]),direct_owners_and_public_outputs=True)


def read_schedule(state,arm):
    return decode_schedule(state.forward.terminal.row_schedule.cpu().reshape(-1).tolist(),arm,state.batch)
