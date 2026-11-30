"""Build isolated cold kernels for the fixed-Q4 large-batch replay."""
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import tempfile
import weakref

from kvip.runtime.build import build_failure
from kvip.runtime.build import kvaf_build_paths


SPLIT_ROLE_POLICIES = ("split-role", "shared-final")
FOUR_WINDOW_RANKS = (1024, 1568, 1792, 2048)
WINDOW_GRANTS = {"two-cold": (256, 384, 384),
                 **{p: (256,) * 4 for p in (*SPLIT_ROLE_POLICIES, "four-ranks")}}
COLD_SYMBOL = {"two-cold": "v9_li_large_two_cold", "split-role": "v9_li_large_bs32_split_role",
               "shared-final": "v9_li_large_bs32_shared_final", "four-ranks": "v9_li_large_four_ranks"}


MATRIX_SYMBOL = "v9_li_large_matrix"


def stage_natural_w2(source, tree, step_ticks, *, selective=False):
    """Change only the second window's nonempty BS32 doorbells in this private build."""
    from four_rank_controlled import stage_li_source

    if type(step_ticks) is not int or not 1 <= step_ticks <= 10000:
        raise ValueError("Expected a calibrated two-microsecond interval in device ticks")
    copied, header = stage_li_source(source, tree)
    text = header.read_text()
    doorbell = "            st_dev(uint32_t(head),reinterpret_cast<__gm__ uint32_t*>(db),0);"
    if text.count(doorbell) != 1:
        raise ValueError("Expected exactly one hardware doorbell for batched prefetch")
    wait = Path(__file__).with_name("natural_w2_delay.inc").read_text()
    if selective:
        # input[64] is the row's final WQE count, after all four Qs deduplicate.
        before = "rt_batch == 32 && epoch == 1"
        if wait.count(before) != 1:
            raise ValueError("Missing original W2 guard")
        wait = wait.replace(before, "rt_batch >= 24 && epoch == 1 && input.GetValue(64) >= 128")
        # Keep the diagnostic Post timestamp next to the real doorbell, after the intentional delay.
        anchor = "            if(captureIo && !firstDoorbell)firstDoorbell=GetSystemCycle();\n#if V9_SIMULATION"
        if text.count(anchor) != 1:
            raise ValueError("Expected one prefetch doorbell timing point")
        wait = "#if !V9_SIMULATION\n" + wait + "#endif\n"
    else:
        anchor = doorbell
    text = text.replace(anchor, wait.replace("W2_STEP_TICKS", str(step_ticks)) + anchor)
    header.write_text(text)
    # build() keys private headers through a file in the compiled source directory.
    (copied / "natural_w2_post.sha256").write_bytes(hashlib.sha256(text.encode()).digest())
    return copied


def build_natural_w2(build_args, step_ticks, *, selective=False):
    source, normal_library, sdk_build, soc, policy = build_args
    if policy != "four-ranks" or os.environ.get("KVIP_LARGE_MATRIX_LI") != "1":
        raise ValueError("BS32 W2 timing requires the natural four-rank matrix LI")
    with tempfile.TemporaryDirectory(prefix="kvip-natural-w2-") as tmp:
        copied = stage_natural_w2(source, Path(tmp), step_ticks, selective=selective)
        launch = build(copied, normal_library, sdk_build, soc, policy)
    launch.natural_w2_step_ticks = step_ticks
    launch.natural_w2_min_tokens = 128 if selective else 1
    return launch


def validate_matrix_inputs(inputs):
    import numpy as np
    g = inputs.geometry
    ends = np.asarray(inputs.query_ends)
    if (g["batch"] not in (20, 24, 28, 32) or ends.shape != (g["batch"], 4)
            or g["resident"] != 16384 or g["history"] != 131328 or g["token_bytes"] != 656):
        raise ValueError("Expected 128K fixed-length BS20/24/28/32 Q4 inputs")
    tiles = (ends.max(axis=1).astype(np.int64) + 127) // 128
    if (np.any(ends <= 0) or np.any(ends > g["history"]) or not np.all(tiles == tiles[0])
            or tiles[0] - g["resident"] // 128 < 24):
        raise ValueError("The matrix scorer requires all rows to have the same number of cold pages")


def build(experiment_source, normal_library, sdk_build, soc, policy="two-cold", *, trace_sibling=False):
    if policy not in WINDOW_GRANTS:
        raise ValueError(f"Unknown large-batch window policy {policy!r}")
    cann, headers = kvaf_build_paths(sdk_build)
    # The normal build ID covers CANN, compiler, KVAF and all included operator sources.
    digest = hashlib.sha256()
    digest.update(f"{policy}:{soc}:trace_sibling={int(trace_sibling)}".encode())
    arm = os.environ.get("BS20_ROSTER_ARM")
    guarded = bool(os.environ.get("BS20_ROSTER_FIXED_ROOT"))
    stream_arm = os.environ.get("BS32_STREAM_ARM")
    stream_guard = bool(os.environ.get("BS32_STREAM_FIXED_ROOT"))
    matrix = os.environ.get("KVIP_LARGE_MATRIX_LI") == "1"
    if matrix:
        if policy != "four-ranks" or arm or stream_arm or stream_guard or guarded:
            raise ValueError("Matrix LI requires original four-window owners and natural GETs")
        digest.update(b":fixed-matrix-score")
    if stream_guard and not stream_arm:
        raise ValueError("A BS32 ordered control requires an explicit fixed or stream arm")
    if stream_arm is not None:
        if stream_arm not in ("fixed", "stream") or arm or guarded or policy != "four-ranks":
            raise ValueError("BS32 stream rank requires unmixed four-rank arms")
        if stream_arm == "stream":
            digest.update(b":bs32-stream-rank")
        if stream_guard:
            guard = experiment_source.parent / "four_rank_guarded_jobs.inc"
            digest.update(b":bs32-ordered-control:" + guard.read_bytes())
    if arm is not None:
        if arm not in ("fixed", "team", "global", "rolling") or policy != "four-ranks":
            raise ValueError("BS20 rotation requires the fixed four-rank experiment")
        rotate = arm in ("team", "global")
        digest.update(f":bs20:rotated={rotate}:guarded={guarded}".encode())
        if arm == "rolling":
            digest.update(b":bs20:rolling-score-helpers")
        if trace_sibling:
            digest.update(b":bs20-clock-layout=producer-duty-v2")
        if guarded:
            guard = experiment_source.parent / "four_rank_guarded_jobs.inc"
            digest.update(guard.read_bytes())
    elif guarded:
        raise ValueError("A frozen duty journal requires an explicit BS20 arm")
    if policy == "four-ranks":
        digest.update(repr(FOUR_WINDOW_RANKS).encode())
    if policy in SPLIT_ROLE_POLICIES:
        source = (experiment_source.resolve().parents[4] / "csrc/operators/lightning_indexer_with_fetch"
                  / "op_kernel/indexer_large_dualrole.cpp")
        if not source.is_file():
            raise FileNotFoundError(f"Missing split-role device implementation: {source}")
        # The isolated TU also consumes the regular Cube, vector and score scheduling code.
        for path in (source, source.with_name("indexer_large.cpp"), source.parent / "indexer/indexer_cube.h",
                     source.parent / "indexer/indexer_vector.h", source.parent / "indexer/large_bs_split_owner.h",
                     source.parent / "indexer/large_window_pair.h"):
            digest.update(path.name.encode())
            digest.update(path.read_bytes())
    for source in sorted(experiment_source.iterdir()):
        if source.is_file():
            digest.update(source.name.encode())
            digest.update(source.read_bytes())
    build_id = digest.hexdigest()
    folder = normal_library.parent / (policy + "-" + build_id[:16])
    folder.mkdir(exist_ok=True)
    library = folder / "libtwo_cold_bridge.so"
    log = folder / "build.log"
    with (folder / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            # CANN's nested build cannot resume a failed intermediate device link.
            with tempfile.TemporaryDirectory(dir=folder, prefix="compile-") as tmp, log.open("w") as output:
                configure = ["cmake", "-S", str(experiment_source), "-B", tmp,
                             f"-DSOC_VERSION={soc}", f"-DASCEND_CANN_PACKAGE_PATH={cann}",
                             f"-DKVIP_EXPERIMENT_SPLIT_ROLE={'ON' if policy in SPLIT_ROLE_POLICIES else 'OFF'}",
                             f"-DKVIP_BS32_SHARE_FINAL={'ON' if policy == 'shared-final' else 'OFF'}",
                             f"-DTRACE_SIBLING={'ON' if trace_sibling else 'OFF'}",
                             f"-DKVAF_INCLUDE={headers}"]
                if policy == "four-ranks":
                    configure.extend([f"-DKVIP_TEST_WINDOW_RANK1={FOUR_WINDOW_RANKS[1]}",
                                      f"-DKVIP_TEST_WINDOW_RANK2={FOUR_WINDOW_RANKS[2]}"])
                if matrix:
                    configure.append("-DKVIP_LARGE_MATRIX_LI=ON")
                if stream_arm == "stream":
                    configure.append("-DKVIP_BS32_STREAM_RANK=ON")
                if stream_guard:
                    configure.append("-DKVIP_BS32_GUARD_ORDER=ON")
                if arm is not None:
                    if arm == "rolling":
                        configure.append("-DKVIP_EXPERIMENT_BS20_ROLL=ON")
                    configure.extend([f"-DKVIP_BS20_COLD_ROSTER={'ON' if rotate else 'OFF'}",
                                      f"-DKVIP_BS20_READY_CLOCKS={'ON' if trace_sibling else 'OFF'}",
                                      f"-DKVIP_BS20_GUARD_ORDER={'ON' if guarded else 'OFF'}"])
                compile_kernel = ["cmake", "--build", tmp, "--target", "two_cold_bridge", "--parallel", "2"]
                for command in (configure, compile_kernel):
                    result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
                    if result.returncode:
                        output.flush()
                        raise build_failure(log, f"large-batch {policy} kernel", result.returncode)
                (Path(tmp) / library.name).replace(library)
    experimental = ctypes.CDLL(str(library))
    launch = (experimental.kvip_test_four_ranks_forward if policy == "four-ranks"
              else experimental.kvip_test_bs32_split_role_forward if policy in SPLIT_ROLE_POLICIES
              else experimental.kvip_test_two_cold_forward)
    launch.argtypes = [ctypes.c_void_p] * 6
    launch.restype = ctypes.c_uint32
    launch.matrix_li = matrix
    if matrix:
        launch.matrix_scorer = "current"
        launch.matrix_library = str(library.resolve())
    launch.trace_only = trace_sibling
    launch.window_policy = policy
    launch.window_limit = max(WINDOW_GRANTS[policy])
    launch.source_fingerprint = f"{normal_library.parent.name}/{build_id}"
    if stream_arm:
        launch.stream_rank_arm = stream_arm
        if stream_guard:
            launch.frozen_guard_sha256 = hashlib.sha256(guard.read_bytes()).hexdigest()
    if arm is not None:
        launch.bs20_arm = arm
        if guarded:
            launch.frozen_guard_sha256 = hashlib.sha256(guard.read_bytes()).hexdigest()
    return launch


def attach(state, launch):
    if getattr(launch, "matrix_li", False):
        validate_matrix_inputs(state.initial)
    regular = state.rotating.library
    if state.forward.terminal is None:
        raise ValueError("Large-batch window experiment requires the four-Q private terminal path")
    hot = ctypes.cast(regular.aclrtlaunch_v9_li_large_hot, ctypes.c_void_p)
    tail = ctypes.cast(regular.aclrtlaunch_v9_parallel_terminal_large, ctypes.c_void_p)
    owner = weakref.ref(state.forward)

    def forward(a, b, stream, shape):
        if launch.window_policy == "shared-final" and owner().diagnostics_enabled != launch.trace_only:
            raise ValueError("Select the dedicated shared-final cold image matching the diagnostic flag")
        return launch(a, b, stream, shape, hot, tail)

    forward.timing_only = launch.window_policy == "shared-final" and not launch.trace_only
    state.forward.terminal_function = forward
    state.large_window_launch = launch
