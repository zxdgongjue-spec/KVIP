# SPDX-License-Identifier: Apache-2.0
"""Bind an isolated BS20 tail to the timed graph; LI and transport leases stay resident."""
import ctypes
import fcntl
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np

from terminal_two_row_native.lease_guard import checked_workspace

ARMS = {"row_order": 0, "stage_order": 1, "fine_order": 2}


def build(timed_repo, normal, sdk_build, soc, arm):
    from kvip.runtime.build import build_failure, kvaf_build_paths

    cann, headers = kvaf_build_paths(sdk_build)
    op = Path(timed_repo).resolve() / "csrc/operators/lightning_indexer_with_fetch"
    support = Path(__file__).resolve().parent
    owned = support / "bs20_stage_native"
    sources = [owned / n for n in ("kernel.cpp","bridge.cpp","CMakeLists.txt","prepare_stages.py",
                                   "route.h","run_rows.h","fine_index.py","fine_progress.h","pair_index.h","pair_pack.h")]
    sources += [support / "bs20_overlap_native" / n for n in ("near_row.h","ahead.h")]
    sources += [support / "terminal_two_row_native" / n for n in ("resume.h","device.h","binding_guard.h")]
    key = hashlib.sha256()
    for item in (str(normal), str(cann), str(headers), str(soc), arm):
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
                    shutil.copyfile(source, stage / source.name)
                for cmd in (
                    ["cmake", "-S", ".", "-B", "build", f"-DOP={op}", f"-DSOC_VERSION={soc}",
                     f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}",
                     f"-DKVIP_STAGE_ORDER={ARMS[arm]}"],
                    ["cmake", "--build", "build", "--target", "bs20_stages", "--parallel", "2"],
                ):
                    status = subprocess.run(cmd, cwd=stage, stdout=output, stderr=subprocess.STDOUT)
                    if status.returncode:
                        output.flush()
                        raise build_failure(log, "BS20 paired stages", status.returncode)
                (stage / "build" / lib.name).replace(lib)
    return ctypes.CDLL(str(lib)), identity


def expected_table(values):
    counts = np.asarray(values)
    if counts.shape != (20,4) or counts.dtype.kind not in "iu" or np.any(counts<0) or np.any(counts>2048):
        raise ValueError("Expected twenty rows with four valid final GET counts")
    table = np.zeros((20,4,4),dtype=np.int32)
    table[:,:,0] = counts
    table[:,1:,1] = np.cumsum(counts[:,:3],axis=1)
    return table


def attach(states,timed_repo,arm,final_counts=None):
    if arm not in ARMS or not states or any(s.batch!=20 or s.large_window_launch.window_policy!="four-ranks"
                         or s.large_window_launch.trace_only for s in states):
        raise ValueError("Expected BS20 Q4 four-window candidate or matched-pair control")
    if final_counts is not None and len(final_counts)!=len(states):
        raise ValueError("Missing per-state guarded GET counts")
    _, normal, sdk, soc, _ = states[0].large_window_build_args
    lib, identity = build(timed_repo,normal,sdk,soc,arm)
    tail = ctypes.cast(lib.kvip_bs20_tail,ctypes.c_void_p)
    for idx,state in enumerate(states):
        torch=state.torch
        target=state.forward.terminal.workspace.view(torch.int64)
        prior=getattr(state,"_bs20_stage_guard",None)
        if target.numel()!=16 or int(target[15].item())!=(prior.data_ptr() if prior is not None else 0):
            raise ValueError("Terminal binding reserved[8] is occupied")
        checked_workspace(state.forward,batch=20,validate_only=True)
        if final_counts is None:
            guard=None
        else:
            guard=torch.tensor(expected_table(final_counts[idx]),device=state.device)
        target[15] = guard.data_ptr() if guard is not None else 0
        state._bs20_stage_guard = guard
        keep=getattr(state,"_bs20_stage_libraries",None)
        if keep is None:
            keep=state._bs20_stage_libraries=[]
        keep.append(lib)
        hot=ctypes.cast(state.rotating.library.aclrtlaunch_v9_li_large_hot,ctypes.c_void_p)
        launch=state.large_window_launch
        state.forward.terminal_function=lambda a,b,s,shape,launch=launch,hot=hot:launch(a,b,s,shape,hot,tail)
    return "v9_parallel_terminal_large_bs20_"+arm,identity


def decode_schedule(raw,arm):
    if arm not in ARMS or len(raw)!=128:
        raise ValueError("Unknown paired terminal schedule")
    meta,order,done,successor=(raw[i:i+32] for i in range(0,128,32))
    if meta[0]!=0 or meta[2]!=16 or meta[19]!=1 or sorted(order[:20])!=list(range(20)):
        raise ValueError("Unretired team, non-direct route, or invalid row permutation")
    if done[:20]!=[15]*20 or any(done[20:]):
        raise ValueError("Missing a member of a completed four-Q team")
    pairs=[]; singles=[]
    for team in range(16):
        first=order[team]
        child=order[31-team] if team>=12 else 20
        staged=team>=12 and ARMS[arm]
        if successor[first]!=child+1 or meta[3+team]!=1+first+32*(child+1)+1024*int(staged):
            raise ValueError(f"Team {team} took the wrong row or stage path")
        if child<20:
            if successor[child]!=0:
                raise ValueError("Second request was also a first request")
            pairs.append([first,child])
        else:
            singles.append(first)
    return dict(pairs=pairs,singles=singles,retired_queries=sum(x.bit_count() for x in done),
                staged_pairs=4*bool(ARMS[arm]),direct_owners_and_public_outputs=True)


def read_schedule(state,arm):
    return decode_schedule(state.forward.terminal.row_schedule.cpu().reshape(-1).tolist(),arm)
