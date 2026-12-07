#!/usr/bin/env bash
# Host replay. The only runtime changes from the pinned main are under tests/.
set -eo pipefail
repo=${1:?usage: main_li_v2_q4.sh KVIP_REPO TEST_SHA PHYSICAL_CARD [trace|synthetic|synthetic-lengths|low-miss|uniform-64k]}
launcher=${2:?missing test revision}
card=${3:?select a physical NPU 0..7}
[[ $card =~ ^[0-7]$ ]] || { echo "Invalid physical NPU: $card" >&2; exit 2; }
mode=${4:-trace}
case "$mode" in
    trace) study=main-li-v2-q4 ;;
    synthetic) study=main-li-v2-q4-miss ;;
    synthetic-lengths) study=main-li-v2-q4-miss-lengths ;;
    low-miss) study=main-li-v2-q4-low-miss ;;
    uniform-64k) study=main-li-v2-q4-uniform-64k ;;
    *) echo "Unknown benchmark mode: $mode" >&2; exit 2 ;;
esac
repo=$(cd "$repo" && pwd)
native=9c08e2842feb97b0672b309b37a34521daae4cd7
sdk_rev=54b5fd0b4703ed849467f357cfaca9f499236798
launcher=$(git -C "$repo" rev-parse --verify "$launcher^{commit}")
git -C "$repo" diff --exit-code "$native" "$launcher" -- csrc python scripts
tools_rev=45a5521b722788907ef1856e454cd593898bb33c
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
mkdir -p "$work/fused-scan-sources" "$work/peer-baseline"
work=$(cd "$work" && pwd)
area=$work/fused-scan-sources
boot=$(</proc/sys/kernel/random/boot_id)
out="$work/peer-baseline/${study}-${launcher}-npu$card-$boot"
mkdir -p "$out"
exec 9>"$area/largebs-$boot-npu$card.lock"
flock -n 9 || { echo "NPU$card is running another replay; choose another card or resume later." >&2; exit 1; }
log=$out/run.log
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
soc=$("$py" -B - "$card" <<'PY'
import acl, sys
rc = acl.init()
if rc:
    raise RuntimeError(f"acl.init: {rc}")
try:
    resolve = getattr(acl.rt, "get_phy_dev_id_by_user_dev_id", None) or acl.rt.get_phy_dev_id_by_logic_dev_id
    physical, rc = resolve(0)
    if rc or physical != int(sys.argv[1]):
        raise RuntimeError(f"visible device 0 maps to {physical} (rc={rc}), requested NPU{sys.argv[1]}")
    rc = acl.rt.set_device(0)
    if rc:
        raise RuntimeError(f"set_device: {rc}")
    free, total, rc = acl.rt.get_mem_info(1)
    if rc:
        raise RuntimeError(f"get_mem_info: {rc}")
    print(f"PHYSICAL_NPU={physical} free_GiB={free/2**30:.2f} total_GiB={total/2**30:.2f}", file=sys.stderr)
    print(acl.get_soc_name())
finally:
    acl.finalize()
PY
)
[[ $soc == Ascend950* ]] || { echo "Expected Ascend950, found '$soc'"; exit 1; }
export SOC_VERSION=$soc
abi=$("$py" -c 'import hashlib,sys,torch,torch_npu; print(hashlib.sha256(repr((sys.executable,sys.version,torch.__version__,torch_npu.__version__,sys.argv[1])).encode()).hexdigest()[:12])' "$cann")
# Keep native artifacts only if all build inputs (including the ACLNN
# bridge and build helper) are unchanged. Synthetic runs always load their
# Python support tree from the requested revision below.
source_rev=7fe24d6bf3461e0ac04017068e2352a0a6079ad5
build_paths=(. ':(exclude)tests/operators/lifetch/main_li_v2_q4.sh')
if [[ $mode != trace ]]; then
    build_paths+=(':(exclude)tests/operators/lifetch/test_*.py' ':(exclude)tests/operators/lifetch/support/*.py')
fi
if ! git -C "$repo" diff --quiet "$source_rev" "$launcher" -- "${build_paths[@]}" ||
   ! git -C "$repo" diff --quiet "$source_rev" "$launcher" -- tests/operators/lifetch/support/build_native_li_v2.py; then
    source_rev=$launcher
fi
root="$area/main-li-v2-q4-${source_rev:0:12}-$soc-$abi"
exec 8>"$root.lock"
flock 8
if [[ ! -e $root ]]; then git -C "$repo" worktree add -q --detach "$root" "$source_rev"; fi
[[ $(git -C "$root" rev-parse HEAD) == "$source_rev" ]] || { echo "Worktree revision mismatch: $root"; exit 1; }
git -C "$root" diff --exit-code "$native" -- csrc python scripts
git -C "$root" diff --exit-code "$source_rev" -- tests/operators/lifetch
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
(lib / "main_li_v2_serving.pth").write_text("\n".join(paths) + "\n")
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
if [[ $mode != trace ]]; then
    harness=$(mktemp -d "$out/harness.XXXXXX")
    git -C "$repo" archive "$launcher" tests/operators/lifetch/support | tar -x -C "$harness"
    for path in build csrc python third_party; do ln -s "$root/$path" "$harness/$path"; done
    support=$harness/tests/operators/lifetch/support
    matrix="$support/q4_miss_matrix.py"
    if [[ $mode == low-miss || $mode == uniform-64k ]]; then matrix="$support/q4_low_miss.py"; fi
    [[ -s $matrix ]] || { echo "Missing synthetic matrix in $launcher"; exit 1; }
else
    helpers="$root/build/host-tools/tests/operators/lifetch"
    mkdir -p "$root/build/host-tools"
    git -C "$repo" archive "$tools_rev" tests/operators/lifetch/{peer_g2_input.sh,support/{query_owner_input.py,workloads.py}} |
        tar -x -C "$root/build/host-tools"
    support=$root/tests/operators/lifetch/support
    matrix="$support/pr55_matrix.py"
fi
export CACHEOS_LI_V2_BRIDGE="$root/build/libqli_v2.so" CACHEOS_LI_V2_CANN="$cann"
# Run a real V2 graph on the selected device before paying for KVAF and LIDU.
# The bridge is private to this test revision, CANN root and Python ABI.
if [[ ! -s "$CACHEOS_LI_V2_BRIDGE" ]]; then
    "$PYTHON" -B "$support/build_native_li_v2.py" --cann "$cann" --output "$CACHEOS_LI_V2_BRIDGE"
fi
case "$mode" in
    trace) smoke=(--smoke) ;;
    synthetic) smoke=(--smoke-shared) ;;
    uniform-64k) smoke=(--smoke-shared 65536) ;;
    synthetic-lengths|low-miss)
        histories=(65536 262144)
        if [[ $mode == low-miss ]]; then histories=(65536 131072 262144); fi
        smoke=(--smoke-shared "${histories[@]}")
        ;;
esac
"$PYTHON" -B "$support/native_li_v2.py" "${smoke[@]}"
declare -A traces selected
want_case() {
    [[ -z ${LI_V2_CASES:-} || -n ${selected[$1:$2]:-} ]]
}
if [[ $mode != trace ]]; then
    unset LI_V2_CASES
    groups=(synthetic)
    batches=(1 2 4 8 16 20 24 28 32)
    if [[ $mode == uniform-64k ]]; then
        batches=(8 32 20 28 24 16)
        echo "CONFIG study=$mode history=65536 BS=${batches[*]} rows=6 post_AIV=24 miss_pct=5,10,15,20 cases=24 physical_NPU=$card"
    elif [[ $mode == low-miss ]]; then
        batches=(32 28 24 20 16 8)
        echo "CONFIG study=$mode histories=${histories[*]} BS=${batches[*]} miss_pct=5 cases=18 physical_NPU=$card"
    elif [[ $mode == synthetic-lengths ]]; then
        echo "CONFIG study=$mode histories=${histories[*]} BS=${batches[*]} miss_pct=5,10,15,20 cases=72 physical_NPU=$card"
    else
        echo "CONFIG study=synthetic BS=${batches[*]} miss_pct=5,10,15,20 cases=36 physical_NPU=$card"
    fi
else
    # Exact pairs avoid taking a Cartesian product when resuming across hosts.
    if [[ -n ${LI_V2_CASES:-} ]]; then
        read -r -a pairs <<<"$LI_V2_CASES"
        for pair in "${pairs[@]}"; do
            [[ $pair =~ ^(10|4|17|7|2):(1|2|4|8|16|20|24|28|32)$ ]] || { echo "Invalid G:BS pair: $pair"; exit 2; }
            selected[$pair]=1
        done
        (( ${#selected[@]} > 0 )) || { echo "No cases selected"; exit 2; }
        echo "EXACT_CASES=${#selected[@]} G:BS=$LI_V2_CASES"
        unset LI_V2_GROUPS LI_V2_BATCHES
    fi
    read -r -a groups <<<"${LI_V2_GROUPS:-10 4 17 7 2}"
    read -r -a batches <<<"${LI_V2_BATCHES:-16 1 2 4 8 20 24 28 32}"
    (( ${#groups[@]} > 0 && ${#batches[@]} > 0 )) || { echo "No cases selected"; exit 2; }
    for group in "${groups[@]}"; do
        case "$group" in 10|4|17|7|2) ;; *) echo "Invalid group $group"; exit 2;; esac
        needed=0
        for batch in "${batches[@]}"; do
            if want_case "$group" "$batch"; then needed=1; break; fi
        done
        (( needed )) || continue
        traces[$group]=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
        [[ -d "${traces[$group]}" ]]
    done
    for batch in "${batches[@]}"; do
        case "$batch" in 1|2|4|8|16|20|24|28|32) ;; *) echo "Invalid batch $batch"; exit 2;; esac
    done
fi
sdk="$root/third_party/KVAF"
if [[ ! -s $root/build/dependencies.json ]]; then
    echo "BUILDING mainline LIFetchV2, pinned KVAF and native LIDU. BUILD_LOG=$root/build/main-li-v2-build.log"
    # Reuse an existing local KVAF object store when the pinned commit is present.
    if [[ ! -e $sdk ]]; then
        for clean in "$area"/pr55-*/third_party/KVAF "$area"/main-li-v2-q4-*/third_party/KVAF \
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
"$PYTHON" -B -P - "$root" "$sdk" <<'PY'
import sys
from pathlib import Path
import kvip, kvaf
for module, base in ((kvip, Path(sys.argv[1]) / "python"), (kvaf, Path(sys.argv[2]) / "build-npu/python")):
    if not Path(module.__file__).resolve().is_relative_to(base.resolve()):
        raise ImportError(f"Foreign replay module: {module.__file__}")
import torch
import torch_npu
import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp
from pr55_serial import _zero_empty_slots

assert hasattr(kvaf.NpuRuntime, "get_graph_urma_resources")
# Exercise the actual ACL dispatch before setting up URMA for the first case.
seed = torch.arange(2 * 656, dtype=torch.int32).to(torch.uint8).reshape(2, 656)
payload = seed.to("npu:0")
inverse = torch.tensor([[0, -1]], dtype=torch.int32, device="npu:0")
_zero_empty_slots(torch, payload, inverse)
seed[1].zero_()
if not torch.equal(payload.cpu(), seed):
    raise RuntimeError("Serial KV initialization changed a resident token or left a vacancy nonzero")
print("SERIAL_KV_INIT device_byte_check=PASS")
PY
cpu=("$sdk/build-cpu/runtime/kvaf_cpu_service")
if [[ -n ${KVAF_CPU_UB_DEVICE:-} ]]; then cpu+=(--ub-device "$KVAF_CPU_UB_DEVICE"); fi
# Bind the server to the same available memory node throughout both arms.
for nodepath in /sys/devices/system/node/node3 /sys/devices/system/node/node[0-9]*; do
    [[ -r $nodepath/cpulist ]] || continue
    cpus=$(<"$nodepath/cpulist")
    [[ -n $cpus ]] || continue
    if command -v numactl >/dev/null && numactl "--cpunodebind=${nodepath##*node}" "--membind=${nodepath##*node}" true 2>/dev/null; then
        cpu=(numactl "--cpunodebind=${nodepath##*node}" "--membind=${nodepath##*node}" "${cpu[@]}"); break
    elif command -v taskset >/dev/null && taskset -c "$cpus" true >/dev/null 2>&1; then
        cpu=(taskset -c "$cpus" "${cpu[@]}"); break
    fi
done
printf 'NATIVE=%s SDK=%s CARD=%s SOC=%s TEST=%s\n' "$native" "$(git -C "$sdk" rev-parse HEAD)" "$card" "$soc" "$launcher"
printf 'CPU_SERVER_COMMAND='; printf '%q ' "${cpu[@]}"; echo
run_matrix() {
    local destination=$1 group batch dir port label i
    local -a case_args
    shift
    for group in "${groups[@]}"; do
        for batch in "${batches[@]}"; do
            want_case "$group" "$batch" || continue
            port=$("$PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
            if [[ $mode != trace ]]; then
                dir="$destination/bs$batch"
                label="synthetic${2:+ history=$2}"
                case_args=()
            else
                dir="$destination/g$group/bs$batch"
                label=G$group
                case_args=(--trace "${traces[$group]}" --group "$group")
            fi
            mkdir -p "$dir"
            : >"$dir/cpu.log"
            "${cpu[@]}" --listen 127.0.0.1 --port "$port" --memory-page-mode thp 9>&- >"$dir/cpu.log" 2>&1 &
            server=$!
            for ((i=0;i<100;i++)); do
                if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$dir/cpu.log"; then break; fi
                kill -0 "$server" 2>/dev/null || break
                sleep .1
            done
            grep -Fq "LISTEN address=127.0.0.1 port=$port" "$dir/cpu.log" || { tail -20 "$dir/cpu.log"; exit 1; }
            echo "CASE_BEGIN $label BS$batch physical_NPU=$card"
            (cd "$dir" && "$PYTHON" -B "$matrix" run "${case_args[@]}" \
                --batch "$batch" --output "$destination" "$@" --kvaf-root "$sdk" \
                --kvaf-server "127.0.0.1:$port" --device 0 --card "$card") 2>&1 | tee "$dir/worker.log" | \
                awk '/^(CASE_BEGIN|REUSED |G[0-9]+ BS|REPORT|CHECK |TIMING |RESULT |MATRIX_COMPLETE|CONFIG )/ {print; fflush()}' || { tail -35 "$dir/worker.log"; exit 1; }
            kill "$server" 2>/dev/null || true
            wait "$server" 2>/dev/null || true
            server=
        done
    done
    "$PYTHON" -B "$matrix" report --output "$destination" "$@"
}
if [[ $mode == uniform-64k ]]; then
    out="$out/64K"
    run_matrix "$out" --history 65536 --uniform-64k
elif [[ $mode == synthetic-lengths || $mode == low-miss ]]; then
    for history in "${histories[@]}"; do
        run_matrix "$out/$((history / 1024))K" --history "$history"
    done
    "$PYTHON" -B "$matrix" combine --output "$out"
else
    run_matrix "$out"
fi
[[ -s "$out/summary.md" ]] || { echo "Missing report for $mode" >&2; exit 1; }
echo "RETURN_FILE=$out/summary.md"
cat "$out/summary.md"
