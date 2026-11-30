# SPDX-License-Identifier: Apache-2.0
"""Insert one read-only URMA completion probe between the installed four-window LI and tail."""
import ctypes
import fcntl
import hashlib
from pathlib import Path
import subprocess
import tempfile

SYMBOL = "v9_last_window_ready_gate"
STATUSES = {1: "empty", 2: "retired", 3: "pending", 4: "visible",
            5: "invalid metadata", 6: "failed CQE", 7: "poll timeout"}


def build(repo, normal, sdk, soc):
    from kvip.runtime.build import build_failure, kvaf_build_paths

    cann, headers = kvaf_build_paths(sdk)
    src = Path(__file__).with_name("last_window_gate_native")
    op = Path(repo) / "csrc/operators/lightning_indexer_with_fetch"
    sources = [*sorted(src.iterdir()), op/"include/context.h", op/"include/runtime_shape.h",
               op/"op_kernel/pipeline_types.h", op/"op_kernel/terminal/terminal_runtime_abi.h",
               op/"op_kernel/staged_fetch_worker.h",
               op.parent/"common/lifetch/sequence_schedule.h",
               *(Path(headers)/name for name in ("batch_get_abi.h","batch_get_schedule.h","kvaf_batch_get_device.h"))]
    key = hashlib.sha256()
    for item in (str(normal), str(cann), str(soc)):
        key.update(item.encode() + b"\0")
    for source in sources:
        key.update(source.name.encode() + b"\0" + hashlib.sha256(source.read_bytes()).digest())
    folder = Path(normal).parent / ("last-window-gate-" + key.hexdigest()[:20])
    folder.mkdir(exist_ok=True)
    lib = folder / "liblast_window_gate.so"
    with (folder/"build.lock").open("w") as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        if not lib.is_file():
            log=folder/"build.log"
            with tempfile.TemporaryDirectory(dir=folder) as tmp, log.open("w") as output:
                for cmd in (["cmake","-S",str(src),"-B",tmp,f"-DOP={op}",f"-DSOC_VERSION={soc}",
                             f"-DASCEND_CANN_PACKAGE_PATH={cann}",f"-DKVAF_INCLUDE={headers}"],
                            ["cmake","--build",tmp,"--target","last_window_gate","--parallel","2"]):
                    proc = subprocess.run(cmd,stdout=output,stderr=subprocess.STDOUT)
                    if proc.returncode:
                        output.flush()
                        raise build_failure(log, "last-window readiness gate", proc.returncode)
                (Path(tmp)/lib.name).replace(lib)
    return ctypes.CDLL(str(lib))


def decode(raw, enabled):
    if len(raw) != 16:
        raise ValueError("Invalid last-window receipt layout")
    begin,end,mode,code,pending,last,cursor,seq,polls,first,word,depth,*counts = raw
    status=STATUSES.get(code, "unknown completion status")
    if (begin <= 0 or end < begin or mode != int(enabled) or code not in (1,2,3,4)
            or min(counts) < 0 or pending < 0 or pending > sum(n > 0 for n in counts)
            or last != max((i for i,n in enumerate(counts, 1) if n), default=0)):
        raise ValueError(f"Invalid last-window receipt ({status}), mode={mode}, "
                         f"pending={pending}, counts={counts}, raw_cqe={word:#x}, polls={polls}")
    if code in (1,2):
        valid = (code == 1) == (last == 0) and pending == polls == first == 0
    else:
        valid = bool(last and pending and depth > pending and seq == cursor+pending-1
                     and 0 < polls <= 200000 and (enabled or polls == 1))
        if valid:
            fresh = (word >> 2 & 1) != (seq//depth & 1)
            if code == 3:
                valid = not enabled and not first and not fresh
            else:
                valid = fresh and (word >> 16) == 0 and first == int(polls == 1)
    if not valid:
        raise ValueError(f"Inconsistent last-window status ({status}): {raw}")
    return dict(enabled=bool(mode),status=status,gate_begin_tick=begin,gate_end_tick=end,window_counts=counts,
                pending_cq=pending,last_window=last,cursor=cursor,sequence=seq,polls=polls,first_visible=bool(first),
                raw_cqe=word,depth=depth)


class Gate:
    def __init__(self, lib, control, outputs, decoder=decode):
        self.decoder = decoder
        self.library = lib
        self.binary_sha256 = hashlib.sha256(Path(lib._name).read_bytes()).hexdigest()
        self.control = control
        self.outputs = outputs
        self.enabled = False

    def set_enabled(self, enabled):
        if type(enabled) is not bool:
            raise ValueError("Gate mode must be bool")
        self.enabled = enabled
        self.control.fill_(int(enabled))

    def reset(self):
        self.outputs.zero_()

    def records(self):
        return [[self.decoder(row,self.enabled) for row in call] for call in self.outputs.cpu().tolist()]


def attach(states,timed_repo,launch=None, *, host_symbol="kvip_last_window_forward", receipt_words=16, decoder=decode):
    first=states[0]
    launch=first.large_window_launch if launch is None else launch
    if (first.batch != 32 or launch.window_policy != "four-ranks" or launch.trace_only
            or any(s.batch != first.batch or s.device != first.device or
                   not getattr(s,"_bs20_stage_libraries",None) for s in states)):
        raise ValueError("Expected BS32 four-window LI and the installed ordinary staged tail")
    _, normal, sdk, soc, _ = first.large_window_build_args
    lib=build(timed_repo,normal,sdk,soc)
    wrapper=getattr(lib, host_symbol)
    wrapper.restype=ctypes.c_uint32
    wrapper.argtypes=[ctypes.c_void_p]*9
    torch=first.torch
    gate=Gate(lib, torch.zeros(1,dtype=torch.int64,device=first.device),
              torch.zeros((len(states),first.batch,receipt_words),dtype=torch.int64,device=first.device), decoder=decoder)
    for i,state in enumerate(states):
        hot=ctypes.cast(state.rotating.library.aclrtlaunch_v9_li_large_hot,ctypes.c_void_p)
        tail=ctypes.cast(state._bs20_stage_libraries[-1].kvip_bs20_tail,ctypes.c_void_p)
        output=gate.outputs[i].data_ptr()
        def forward(a,b,stream,shape,hot=hot,tail=tail,output=output):
            return wrapper(a,b,stream,shape,hot,tail,launch,gate.control.data_ptr(),output)
        state.forward.terminal_function=forward
    return gate
