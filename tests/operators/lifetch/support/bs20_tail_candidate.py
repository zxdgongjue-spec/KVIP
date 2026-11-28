"""Bind the candidate tail to the original packed graph's hot, LI and live KVAF lease."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from terminal_two_row_native.lease_guard import checked_workspace

SYMBOL = "v9_parallel_terminal_large_bs20_overlap"
MODES = {"both": (1, 1), "short": (1, 0), "long": (0, 1)}


def build(timed_repo, normal, sdk_build, soc, mode):
    from kvip.runtime.build import build_failure, kvaf_build_paths

    cann, headers = kvaf_build_paths(sdk_build)
    op = Path(timed_repo).resolve() / "csrc/operators/lightning_indexer_with_fetch"
    support = Path(__file__).resolve().parent
    owned = support / "bs20_overlap_native"
    shared = support / "terminal_two_row_native"
    sources = [owned / name for name in ("ahead.h", "near_row.h", "kernel.cpp", "bridge.cpp", "prepare.py", "CMakeLists.txt")]
    sources += [shared / name for name in ("device.h", "resume.h", "binding_guard.h")]
    key = hashlib.sha256()
    for item in (str(normal), str(cann), str(headers), str(soc), mode):
        key.update(item.encode() + b"\0")
    for source in (*sources, *sorted(p for p in op.rglob("*") if p.is_file())):
        key.update(source.relative_to(op if source.is_relative_to(op) else support).as_posix().encode() + b"\0")
        key.update(hashlib.sha256(source.read_bytes()).digest())
    identity = key.hexdigest()
    cache = Path(normal).parent / ("bs20-overlap-" + identity[:20])
    cache.mkdir(exist_ok=True)
    lib = cache / "libbs20_overlap.so"
    log = cache / "build.log"
    with (cache / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not lib.is_file():
            with tempfile.TemporaryDirectory(dir=cache) as tmp, log.open("w") as output:
                stage = Path(tmp)
                for source in sources:
                    shutil.copyfile(source, stage / source.name)
                pair, credit = MODES[mode]
                for cmd in (
                    ["cmake", "-S", ".", "-B", "build", f"-DOP={op}", f"-DSOC_VERSION={soc}",
                     f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}",
                     f"-DKVIP_BS20_PAIR={pair}", f"-DKVIP_BS20_CREDIT={credit}"],
                    ["cmake", "--build", "build", "--target", "bs20_overlap", "--parallel", "2"],
                ):
                    status = subprocess.run(cmd, cwd=stage, stdout=output, stderr=subprocess.STDOUT)
                    if status.returncode:
                        output.flush()
                        raise build_failure(log, "BS20 overlap tail", status.returncode)
                (stage / "build" / lib.name).replace(lib)
    return ctypes.CDLL(str(lib)), identity


def attach(states, timed_repo):
    mode = os.environ.get("PEER_BS20_TAIL_MODE", "both")
    if mode not in MODES:
        raise ValueError("PEER_BS20_TAIL_MODE must be both, short or long")
    if not states or any(s.batch != 20 or s.large_window_launch.window_policy != "four-ranks"
                         or s.large_window_launch.trace_only for s in states):
        raise ValueError("Expected the BS20 timed four-window operator")
    _, normal, sdk, soc, _ = states[0].large_window_build_args
    lib, identity = build(timed_repo, normal, sdk, soc, mode)
    tail = ctypes.cast(lib.kvip_bs20_tail, ctypes.c_void_p)
    for state in states:
        # Fail before capture on overlapping queue storage, private cursors, or
        # cross-row output aliases. The device checks live routing on EACH call.
        if MODES[mode][0]:
            checked_workspace(state.forward, batch=20, validate_only=True)
        hot = ctypes.cast(state.rotating.library.aclrtlaunch_v9_li_large_hot, ctypes.c_void_p)
        launch = state.large_window_launch
        state._bs20_overlap_keepalive = (lib, state.forward.terminal_function)
        state.forward.terminal_function = lambda a,b,s,shape,launch=launch,hot=hot: launch(a,b,s,shape,hot,tail)
    return SYMBOL, identity
