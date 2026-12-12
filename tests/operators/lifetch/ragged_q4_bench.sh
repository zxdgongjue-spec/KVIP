#!/usr/bin/env bash
# Run in the target CANN environment. Inputs, test runner and production source are pinned.
set -eo pipefail
repo=${1:?KVIP checkout}
launcher=${2:?test revision}
card=${3:?physical NPU 0..7}
[[ $card =~ ^[0-7]$ ]] || { echo "Invalid physical NPU: $card"; exit 2; }
mode=${4:-ragged}
subset_suffix=
case "$mode" in
    s53-b12-57|s53-remaining) first_fixture=43; mode=s53-remaining ;;
    s53-after-45) first_fixture=46; mode=s53-remaining ;;
    s53-after-45-fast) first_fixture=46; mode=s53-remaining; subset_suffix=-fast ;;
esac
case "$mode" in
    ragged) study=ragged-q4-ten ;;
    pilot|full) study=microbatch-q4-ten ;;
    direction) study=de-direction-q4-ten ;;
    direction-mixed) study=mixed-direction-q4-ten ;;
    s53-figure|s53-pilot|s53-full|s53-remaining) study=section53-q4-ten ;;
    *) echo "Unknown replay mode: $mode" >&2; exit 2 ;;
esac
# An optional card pair uses the same measurement checkout as a single-card run.
cards=${5:-}
repo=$(cd "$repo" && pwd)
native=1ad360fc8460334e1f1ffc28825ac84d9060f848
sdk_rev=cd93420bf68ac229aeee98d908a6f8ceddb6f0f8
launcher=$(git -C "$repo" rev-parse --verify "$launcher^{commit}")
controller=$launcher
if [[ $mode == s53-remaining ]]; then
    [[ $card == 4 ]] || { echo "Fixtures $first_fixture–99 require physical NPU4" >&2; exit 2; }
    # Keep B16's measurement checkout, native artifacts and receipt identity.
    # Only the controller selecting the remaining global fixture indices changes.
    launcher=ed43259d8b1ef4e87ab3099228d81bd3bb486232
    git -C "$repo" cat-file -e "$launcher^{commit}"
fi
section53_original=afeb4d302a615d6458c46c38dc9b70baf759e142
if [[ -n "$cards" ]]; then
    [[ $mode == s53-full || $mode == s53-pilot ]] && [[ $cards =~ ^([0-7]),([0-7])$ ]] || {
        echo "A split run requires s53-pilot or s53-full and two physical cards, e.g. 0,4" >&2; exit 2; }
    first=${cards%,*}
    second=${cards#*,}
    [[ $first != "$second" && ( $card == "$first" || $card == "$second" ) ]] || {
        echo "Selected NPU$card must be one of two distinct cards in $cards" >&2; exit 2; }
fi
git -C "$repo" diff --exit-code "$native" "$launcher" -- csrc python scripts
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
mkdir -p "$work/fused-scan-sources" "$work/peer-baseline"
work=$(cd "$work" && pwd)
area=$work/fused-scan-sources
boot=$(</proc/sys/kernel/random/boot_id)
out="$work/peer-baseline/${study}-${launcher}-npu$card-$boot"
mkdir -p "$out"
exec 9>"$area/largebs-$boot-npu$card.lock"
if [[ -n "$cards" ]]; then
    echo "ACQUIRING_REPLAY_LOCK physical_NPU=$card"
    flock 9
else
    flock -n 9 || { echo "NPU$card is running another replay; choose another card or resume later." >&2; exit 1; }
fi
log=$out/run.log
if [[ $mode == s53-remaining ]]; then
    log="$out/s53-$first_fixture-99$subset_suffix-run.log"
elif [[ -n "$cards" ]]; then
    log="$out/$mode-cards-$cards-run.log"
fi
printf 'RESULT_ROOT=%s\nRUN_LOG=%s\n' "$out" "$log"
exec > >(tee -a "$log") 2>&1
server=
cleanup() {
    local rc=$?
    if [[ -n $server ]]; then kill "$server" 2>/dev/null || true; wait "$server" 2>/dev/null || true; fi
    if ((rc)); then echo "FAILED rc=$rc LOG=$log"; fi
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
unset PR55_BOOST_ARCHIVE
export PEER_LOCAL_ONLY=1 PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
unset PEER_RANKED_INPUT PEER_RANKED_HASH_FILE PEER_G2_INPUT
export ASCEND_RT_VISIBLE_DEVICES="$card" PEER_PHYSICAL_NPU="$card" ASCEND_LAUNCH_BLOCKING=0
for envfile in /usr/local/Ascend/cann-9.2.0/set_env.sh /usr/local/Ascend/ascend-toolkit/set_env.sh /usr/local/Ascend/cann/set_env.sh; do
    if [[ -r $envfile ]]; then source "$envfile"; break; fi
done
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
export ASCEND_RT_VISIBLE_DEVICES="$card" TASK_QUEUE_ENABLE=0
set -u
for cann in "${ASCEND_CANN_PACKAGE_PATH:-}" "${ASCEND_HOME_PATH:-}" /usr/local/Ascend/cann-9.2.0 /usr/local/Ascend/ascend-toolkit/latest /usr/local/Ascend/cann; do
    [[ -f "$cann/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake" ]] && break
done
[[ -f "$cann/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake" ]] || { echo "CANN development kit missing"; exit 1; }
export ASCEND_HOME_PATH="$cann" ASCEND_CANN_PACKAGE_PATH="$cann"
py=
for interpreter in "${PEER_REPLAY_PYTHON:-}" "$work/peer-baseline/python-da318bdb/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" python3 python3.12 /usr/local/python3.12.13/bin/python3; do
    [[ -n $interpreter ]] || continue
    path=$(command -v "$interpreter") || continue
    if "$path" -B -c 'import acl,torch,torch_npu,numpy,sys; assert sys.version_info >= (3,12)' >/dev/null 2>&1; then py=$path; break; fi
done
[[ -n $py ]] || { echo "Serving Python with torch_npu, acl and Python 3.12+ not found. Set PEER_REPLAY_PYTHON."; exit 1; }
probe_card() {
    "$py" -B - "$card" "$1" <<'PY'
import ctypes
import sys
import acl

target, mode = int(sys.argv[1]), sys.argv[2]
lib = ctypes.CDLL("libascendcl.so")
def mapping(name):
    fn = getattr(lib, name, None)
    if fn is None:
        return None
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    fn.restype = ctypes.c_int
    def resolve(index):
        physical = ctypes.c_int32(-1)
        return physical.value if fn(index, ctypes.byref(physical)) == 0 else -1
    return resolve

rc = acl.init()
if rc:
    raise RuntimeError(f"acl.init: {rc}")
try:
    # Exactly the C symbol used by this pinned KVAF for URMA EID discovery.
    logical = mapping("aclrtGetPhyDevIdByLogicDevId")
    user = mapping("aclrtGetPhyDevIdByUserDevId")
    if logical is None:
        raise RuntimeError("KVAF physical-device lookup unavailable")
    if user is None:
        if mode == "singleton":
            print("Cannot confirm the singleton user-device mapping", file=sys.stderr)
            sys.exit(41)
        # In ordinary visibility CANN uses the logical ID for aclrtSetDevice.
        user = logical
    count, rc = acl.rt.get_device_count()
    if rc:
        raise RuntimeError(f"acl.rt.get_device_count: {rc}")
    indices = range(min(count, 1)) if mode == "singleton" else range(count)
    by_index = [(i, user(i), logical(i)) for i in indices]
    candidates = [i for i, user_phy, kvaf_phy in by_index if user_phy == kvaf_phy == target]
    if len(candidates) != 1:
        print(f"NPU_MAP mode={mode} requested={target} (index,user,kvaf)={by_index}", file=sys.stderr)
        sys.exit(41)
    index = candidates[0]
    rc = acl.rt.set_device(index)
    if rc:
        raise RuntimeError(f"set_device: {rc}")
    free, total, rc = acl.rt.get_mem_info(1)
    if rc:
        raise RuntimeError(f"get_mem_info: {rc}")
    print(f"NPU_MAP mode={mode} index={index} physical={target} kvaf_physical={logical(index)} "
          f"free_GiB={free/2**30:.2f} total_GiB={total/2**30:.2f}", file=sys.stderr)
    print(index, acl.get_soc_name())
finally:
    acl.finalize()
PY
}
if selected=$(probe_card singleton); then
    :
else
    rc=$?
    ((rc == 41)) || exit "$rc"
    unset ASCEND_RT_VISIBLE_DEVICES
    selected=$(probe_card ordinary)
fi
read -r RAGGED_DEVICE soc <<< "$selected"
[[ $RAGGED_DEVICE =~ ^[0-9]+$ ]] || { echo "Invalid ACL device index: $RAGGED_DEVICE"; exit 1; }
export RAGGED_DEVICE
[[ $soc == Ascend950* ]] || { echo "Expected Ascend950, found '$soc'"; exit 1; }
export SOC_VERSION=$soc
abi=$("$py" -c 'import hashlib,sys,torch,torch_npu; print(hashlib.sha256(repr((sys.executable,sys.version,torch.__version__,torch_npu.__version__,sys.argv[1])).encode()).hexdigest()[:12])' "$cann")
guarded=d12162ac0ae01bbb30802863d641c607e5eb6f04
scored=fa0f44b50bf480702331177a887d34171601e6f8
original=4bee2640d08e0f4ef25cad4ae781a6f929b3e36c
root="$area/ragged-q4-${launcher:0:12}-$soc-$abi"
reader=$root
runtime=$launcher
unset RAGGED_GUARDED_ORIGIN RAGGED_SERIAL_ORIGIN RAGGED_REPLAY_ORIGIN RAGGED_S53_SERIAL_ORIGIN
# CMake, venv and custom OPP bind absolute paths. Reuse the matching native
# checkout, including when the scored reader already reused the original build.
for previous in "$section53_original" "$scored" "$original" "$guarded" 1732f6e51a634feedeed448c0e87b11a5f04a43c 4aaedb896380997033d2329545160e8eb8265c3f; do
    prior_root="$area/ragged-q4-${previous:0:12}-$soc-$abi"
    if [[ -s "$prior_root/build/dependencies.json" && $(git -C "$prior_root" rev-parse HEAD) == "$previous" ]] &&
       git -C "$repo" diff --quiet "$previous" "$launcher" -- csrc python scripts \
           tests/operators/lifetch/support/{build_native_li_v2.py,native_li_v2.cpp,ragged_build.py,ragged_fetch_markers.patch}; then
        root=$prior_root
        runtime=$previous
        break
    fi
done
# The setup PUT can change without changing a measured GET. Compare the
# entire shared fixture module except the body of register_pages. Keep its
# signature, row/slot/payload generators and the worker's launch parameters.
measurement_setup_signature() {
    "$py" -B - "$repo" "$1" <<'PYCODE'
import ast
import hashlib
import subprocess
import sys

def source(module):
    spec = sys.argv[2] + ":tests/operators/lifetch/support/" + module + ".py"
    return ast.parse(subprocess.check_output(["git", "-C", sys.argv[1], "show", spec]))

common = source("ragged_common")
register, = [n for n in common.body if isinstance(n, ast.FunctionDef) and n.name == "register_pages"]
register.body = [ast.Pass()]
worker, = [n for n in source("ragged_matrix").body if isinstance(n, ast.FunctionDef) and n.name == "worker"]
geometry, = [n for n in worker.body if isinstance(n, ast.Assign) and
             any(isinstance(t, ast.Name) and t.id == "cfg" for t in n.targets)]
print(hashlib.sha256((ast.dump(common) + ast.dump(geometry)).encode()).hexdigest())
PYCODE
}
geometry=$(measurement_setup_signature "$launcher")
same_measurement=(csrc python scripts tests/operators/lifetch/support/{ragged_inputs,ragged_serial.py,native_li_v2.py,qli_v2_profile.py,performance.py,reporting.py,execution.py,workloads.py,build_native_li_v2.py,native_li_v2.cpp,ragged_build.py,ragged_fetch_markers.patch})
for previous in "$guarded" "$scored"; do
    prior_run="$work/peer-baseline/${study}-${previous}-npu$card-$boot"
    if [[ -d $prior_run && $(measurement_setup_signature "$previous") == "$geometry" ]] &&
       git -C "$repo" diff --quiet "$previous" "$launcher" -- "${same_measurement[@]}" \
           tests/operators/lifetch/support/{ragged_fused.py,ragged_clocks.py,v2_bench.py}; then
        if [[ $previous == "$guarded" ]]; then
            export RAGGED_GUARDED_ORIGIN=$prior_run
        else
            export RAGGED_REPLAY_ORIGIN=$prior_run
        fi
    fi
done
prior_run="$work/peer-baseline/${study}-${original}-npu$card-$boot"
if [[ -d $prior_run && $(measurement_setup_signature "$original") == "$geometry" ]] &&
   git -C "$repo" diff --quiet "$original" "$launcher" -- "${same_measurement[@]}"; then
    export RAGGED_SERIAL_ORIGIN=$prior_run
fi
if [[ $mode == s53-* ]]; then
    prior_run="$work/peer-baseline/${study}-${section53_original}-npu$card-$boot"
    # The serial worker and device code must be identical. The measurement
    # reader also compares the actual fixture, graph geometry and loaded products.
    if [[ -f $prior_run/section53_session.json ]] &&
       git -C "$repo" diff --quiet "$section53_original" "$launcher" -- "${same_measurement[@]}" \
           tests/operators/lifetch/support/{ragged_common,ragged_matrix,ragged_hbm,ragged_seed,microbatch_inputs,microbatch_matrix,section53_inputs}.py; then
        export RAGGED_S53_SERIAL_ORIGIN=$prior_run
    fi
fi
exec 8>"$root.lock"
flock 8
if [[ ! -e $reader ]]; then git -C "$repo" worktree add -q --detach "$reader" "$launcher"; fi
[[ $(git -C "$reader" rev-parse HEAD) == "$launcher" && $(git -C "$root" rev-parse HEAD) == "$runtime" ]]
git -C "$reader" diff --exit-code HEAD -- tests/operators/lifetch
printf 'REPLAY_SOURCE=%s NATIVE_BUILD_SOURCE=%s\n' "$reader" "$root"
git -C "$root" diff --exit-code HEAD -- csrc python scripts tests/operators/lifetch
cd "$root"
# Import the chosen Python's packages without executing its foreign KVIP
# registrations. The order also applies to the build script's python - check.
venv=$root/build/isolated-replay-venv
lidu=$root/csrc/operators/lidu/torch_extension
if [[ ! -x $venv/bin/python ]]; then "$py" -m venv "$venv"; fi
packages=$("$py" -B - <<'PY'
import site, sysconfig
paths = [sysconfig.get_path(k) for k in ("purelib", "platlib")] + site.getsitepackages()
if site.ENABLE_USER_SITE:
    paths.append(site.getusersitepackages())
print("\n".join(dict.fromkeys(paths)))
PY
)
export PYTHONNOUSERSITE=1
export PYTHONPATH="$lidu:$root/python${PYTHONPATH:+:$PYTHONPATH}"
"$venv/bin/python" -I - "$packages" <<'PY'
import sys, sysconfig
from pathlib import Path
lib = Path(sysconfig.get_path("purelib"))
if sys.prefix == sys.base_prefix or not lib.is_relative_to(sys.prefix):
    raise RuntimeError("The private replay venv is inactive")
paths = [p for p in sys.argv[1].splitlines() if Path(p).is_absolute() and Path(p).is_dir()]
config = lib / "main_li_v2_serving.pth"
contents = "\n".join(paths) + "\n"
if not config.exists() or config.read_text() != contents:
    staged = config.with_suffix(".tmp")
    staged.write_text(contents)
    staged.replace(config)
PY
export PYTHON="$venv/bin/python" PATH="$venv/bin:$PATH"
"$PYTHON" -B -P - "$py" "$lidu" <<'PY'
from importlib.util import find_spec
from pathlib import Path
import subprocess, sys
import torch, torch_npu
code = "import torch,torch_npu; print(torch.__file__,torch_npu.__file__)"
expected = subprocess.check_output([sys.argv[1], "-c", code], text=True).strip().splitlines()[-1]
if expected != f"{torch.__file__} {torch_npu.__file__}":
    raise RuntimeError(f"Replay and build Torch installations differ: {expected} vs {torch.__file__} {torch_npu.__file__}")
spec = find_spec("nanovllm_dsa_lidu_fused_batch_get_prepare_mtp")
if spec is None or not Path(spec.origin).resolve().is_relative_to(Path(sys.argv[2]).resolve()):
    raise ImportError(f"Foreign LIDU package before build: {spec!r}")
print(f"BUILD_IMPORT torch={torch.__version__} torch_npu={torch_npu.__version__} lidu={spec.origin}")
PY
check_lidu() {
    "$PYTHON" -B -P - "$lidu" <<'PY'
from pathlib import Path
import sys
import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp as mod
import torch
ext = Path(sys.argv[1]).resolve()
package = ext / mod.__name__
for module in (mod, mod._C):
    if Path(module.__file__).resolve().parent != package:
        raise ImportError(f"Foreign LIDU registration: {module.__file__}")
libs = list((ext.parent / "_custom_opp/vendors").glob("*/op_api/lib/libcust_opapi.so"))
if len(libs) != 1 or mod._OPAPI.resolve(strict=True) != libs[0].resolve(strict=True):
    raise ImportError(f"Unexpected LIDU OpAPI: {mod._OPAPI}")
if not callable(torch.ops.nanovllm_dsa.lidu_fused_batch_get_prepare_mtp_out):
    raise RuntimeError("Missing native LIDU registration")
print(f"LIDU_IMPORT=PASS extension={mod._C.__file__} opapi={mod._OPAPI}")
PY
}
export OMP_NUM_THREADS=1 NANOVLLM_A5_OPS_PYTHON="$PYTHON"
# Keep the isolated replay Python first among interpreters. A pip "cmake"
# entry point may depend on user site-packages that the replay must not load.
# Reuse CMake's own absolute executable, including for nested AscendC builds.
select_replay_cmake() {
    local tools="$out/native-tools" probe candidate cache tool build magic
    local -a choices=()
    mkdir -p "$tools"
    probe=$(mktemp -d "$tools/check.XXXXXX")
    for cache in "$root"/third_party/KVAF/build-{npu,cpu}/CMakeCache.txt; do
        if [[ -r $cache ]]; then
            choices+=("$(sed -n 's/^CMAKE_COMMAND:INTERNAL=//p' "$cache")")
        fi
    done
    while IFS= read -r candidate; do choices+=("$candidate"); done < <(type -aP cmake || true)
    choices+=("$HOME"/.local/lib/python*/site-packages/cmake/data/bin/cmake
              /usr/local/lib{,64}/python*/{site,dist}-packages/cmake/data/bin/cmake
              "${py%/bin/*}"/lib/python*/site-packages/cmake/data/bin/cmake
              /usr/bin/cmake /bin/cmake)
    cat >"$probe/CMakeLists.txt" <<'CMAKE'
cmake_minimum_required(VERSION 3.18)
project(verify_cmake LANGUAGES NONE)
add_custom_target(check ALL COMMAND "${CMAKE_COMMAND}" -E echo "CMAKE_CHILD_OK")
CMAKE
    export PATH="$tools:$PATH"
    for candidate in "${choices[@]}"; do
        [[ $candidate == /* && -f $candidate && -x $candidate ]] || continue
        candidate=$(readlink -f "$candidate") || continue
        LC_ALL=C read -r -N 4 magic <"$candidate" || continue
        [[ $magic == $'\177ELF' ]] || continue
        ln -sfn "$candidate" "$tools/cmake"
        hash -r
        build=$(mktemp -d "$probe/build.XXXXXX")
        if cmake -S "$probe" -B "$build" >"$build/check.log" 2>&1 &&
           cmake --build "$build" >>"$build/check.log" 2>&1 &&
           grep -q CMAKE_CHILD_OK "$build/check.log"; then
            for tool in cpack ctest; do
                if [[ -x ${candidate%/*}/$tool ]]; then
                    ln -sfn "${candidate%/*}/$tool" "$tools/$tool"
                fi
            done
            echo "CMAKE_READY=$candidate $(cmake --version | sed -n '1p') configure_and_build=PASS"
            return 0
        fi
        tail -8 "$build/check.log" >&2
    done
    echo "No usable native CMake >= 3.18. Checks: $probe" >&2
    return 1
}
select_replay_cmake
support=$reader/tests/operators/lifetch/support
export CACHEOS_LI_V2_BRIDGE="$root/build/libqli_v2.so" CACHEOS_LI_V2_CANN="$cann"
if [[ ! -s "$CACHEOS_LI_V2_BRIDGE" ]]; then
    "$PYTHON" -B "$support/build_native_li_v2.py" --cann "$cann" --output "$CACHEOS_LI_V2_BRIDGE"
fi
sdk="$root/third_party/KVAF"
if [[ ! -s $root/build/dependencies.json ]]; then
    echo "BUILDING mainline LIFetchV2, pinned KVAF and native LIDU. BUILD_LOG=$root/build/main-li-v2-build.log"
    # Reuse an existing local KVAF object store when the pinned commit is present.
    if [[ ! -e $sdk ]]; then
        for clean in "$area"/ragged-q4-*/third_party/KVAF "$area"/pr55-*/third_party/KVAF "$area"/main-li-v2-q4-*/third_party/KVAF \
                     "$work/peer-baseline/KVAF-de4fd37e" "$work/KVAF" "$repo/third_party/KVAF"; do
            [[ -e "$clean/.git" ]] || continue
            if git -C "$clean" cat-file -e "$sdk_rev^{commit}" 2>/dev/null; then
                mkdir -p "$root/third_party"
                git -C "$clean" worktree add -q --detach "$sdk" "$sdk_rev"
                echo "KVAF_SOURCE=local revision=$sdk_rev checkout=$clean"
                break
            fi
        done
    fi
    cache="$work/peer-baseline/KVAF-de4fd37e/build-cpu/CMakeCache.txt"
    if [[ -f $cache ]]; then
        lib=$(sed -n 's/^KVAF_URMA_LIBRARY:[^=]*=//p' "$cache")
        if [[ -f $lib ]]; then export KVAF_URMA_LIBRARY="$lib"; fi
    fi
    BOOST_INCLUDEDIR=$(bash "$root/tests/operators/lifetch/pr55_boost_headers.sh" "$area" "$sdk" "$cann" "$repo" "$launcher")
    export BOOST_INCLUDEDIR
    export CMAKE_INCLUDE_PATH="$BOOST_INCLUDEDIR${CMAKE_INCLUDE_PATH:+:$CMAKE_INCLUDE_PATH}"
    reuse=()
    if [[ -x "$sdk/build-cpu/runtime/kvaf_cpu_service" &&
          -s "$sdk/build-npu/bin/kvaf_execute_batch_get_kernels.o" &&
          -s "$sdk/build-npu/bin/kvaf_execute_batch_put_kernels.o" &&
          -f "$sdk/build-npu/python/kvaf/__init__.py" &&
          $(git -C "$sdk" rev-parse HEAD) == "$sdk_rev" ]] &&
       "$PYTHON" -I - "$sdk/build-npu/python" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
import kvaf
if (not Path(kvaf.__file__).resolve().is_relative_to(Path(sys.argv[1]).resolve())
        or not hasattr(kvaf.NpuRuntime, "get_graph_urma_resources")):
    raise ImportError("Cached KVAF registration is incomplete")
PY
    then
        reuse+=(--skip-kvaf-build)
    fi
    if compgen -G "$lidu/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so" >/dev/null &&
       check_lidu >"$root/build/lidu-reuse.log" 2>&1; then
        reuse+=(--skip-lidu-build)
    fi
    echo "VERIFIED_REUSE=${reuse[*]:-none}"
    "$PYTHON" -B "$root/scripts/build.py" --kvaf-root "$sdk" --transport urma --cann "$cann" --soc "$soc" \
        "${reuse[@]}" --jobs "${KVAF_BUILD_JOBS:-4}" >"$root/build/main-li-v2-build.log" 2>&1 || { tail -40 "$root/build/main-li-v2-build.log"; exit 1; }
fi
flock -u 8
exec 8>&-
[[ $(git -C "$sdk" rev-parse HEAD) == "$sdk_rev" ]]
git -C "$root" diff --exit-code "$native" -- csrc python scripts
source "$root/scripts/env.sh"
export PYTHONPATH="$support:$lidu:$PYTHONPATH"
check_lidu
"$PYTHON" -B -P - "$root" "$sdk" "$out" <<'PY'
import sys
from pathlib import Path
import kvip, kvaf
for module, base in ((kvip, Path(sys.argv[1]) / "python"), (kvaf, Path(sys.argv[2]) / "build-npu/python")):
    if not Path(module.__file__).resolve().is_relative_to(base.resolve()):
        raise ImportError(f"Foreign replay module: {module.__file__}")
if not hasattr(kvaf, 'CpuPullHbmSource') or any(
        not hasattr(kvaf.NpuRuntime, name) for name in
        ('offload_region', 'batch_cpu_pull', 'resolve_cpu_pull', 'cancel_cpu_pull', 'pending_offload')):
    raise RuntimeError(f"Fixture CPU Pull API missing from pinned KVAF build: {kvaf.__file__}")
import torch
import torch_npu
import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp
from qli_v2_profile import profile_serial
from native_li_v2 import provider_for_run
provider = provider_for_run(torch).symbol_paths["index"]
(Path(sys.argv[3]) / "li-v2-provider.txt").write_text(provider)
print(f"SERIAL_PROVIDER=QuantLightningIndexerV2 library={provider}")
PY
export RAGGED_TEST_SHA="$launcher" RAGGED_MAIN_SHA="$native"
if [[ $mode == ragged ]]; then
    "$PYTHON" -B "$support/ragged_matrix.py" matrix --root "$out" --card "$card" --kvaf-root "$sdk"
elif [[ $mode == direction ]]; then
    "$PYTHON" -B "$support/de_direction.py" "$mode" --root "$out" --card "$card" --kvaf-root "$sdk"
elif [[ $mode == s53-* ]]; then
    export RAGGED_MIN_FREE_GIB=${RAGGED_MIN_FREE_GIB:-85}
    shard_args=()
    driver="$support/section53_matrix.py"
    if [[ $mode == s53-remaining ]]; then
        mode=s53-full
        shard_args=(--first-fixture "$first_fixture")
        control_dir="$out/fixtures-$first_fixture-99$subset_suffix/control"
        mkdir -p "$control_dir"
        # Keep the original reader and worker. The controller imports the
        # retry-aware admission probe before the pinned support directory.
        modules=(section53_matrix.py ragged_hbm.py)
        if [[ $subset_suffix == -fast ]]; then
            shard_args+=(--fast)
            modules+=(section53_plan.py section53_report.py)
        fi
        for module in "${modules[@]}"; do
            git -C "$repo" show "${controller}:tests/operators/lifetch/support/$module" > "$control_dir/$module.tmp"
            mv "$control_dir/$module.tmp" "$control_dir/$module"
        done
        driver="$control_dir/section53_matrix.py"
        export PYTHONPATH="$control_dir:$PYTHONPATH"
        printf 'CONTROLLER_SHA=%s MEASUREMENT_SHA=%s\n' "$controller" "$launcher"
    elif [[ -n "$cards" ]]; then
        shard_args=(--cards "$cards" --controller-revision "$launcher")
    fi
    "$PYTHON" -B "$driver" "$mode" --root "$out" --card "$card" --kvaf-root "$sdk" "${shard_args[@]}"
elif [[ $mode == direction-mixed ]]; then
    "$PYTHON" -B "$support/direction_mixed.py" "$mode" --root "$out" --card "$card" --kvaf-root "$sdk"
else
    "$PYTHON" -B "$support/microbatch_matrix.py" "$mode" --root "$out" --card "$card" --kvaf-root "$sdk"
fi
