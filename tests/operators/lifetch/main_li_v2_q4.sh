#!/usr/bin/env bash
# B20 host replay. The only runtime changes from the pinned main are under tests/.
set -eo pipefail
repo=${1:?usage: main_li_v2_q4.sh KVIP_REPO TEST_SHA PHYSICAL_CARD}
launcher=${2:?missing test revision}
card=${3:?select a physical NPU 0..7}
[[ $card =~ ^[0-7]$ ]] || { echo "Invalid physical NPU: $card" >&2; exit 2; }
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
out="$work/peer-baseline/main-li-v2-q4-${launcher}-npu$card-$boot"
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
root="$area/main-li-v2-q4-${launcher:0:12}-$soc-$abi"
exec 8>"$root.lock"
flock 8
if [[ ! -e $root ]]; then git -C "$repo" worktree add -q --detach "$root" "$launcher"; fi
[[ $(git -C "$root" rev-parse HEAD) == "$launcher" ]] || { echo "Worktree revision mismatch: $root"; exit 1; }
git -C "$root" diff --exit-code "$native" -- csrc python scripts
git -C "$root" diff --exit-code "$launcher" -- tests/operators/lifetch
venv=$root/build/replay-venv
if [[ ! -x $venv/bin/python ]]; then "$py" -m venv --system-site-packages "$venv"; fi
# A serving venv can own torch itself. Add its real site-packages and its .pth entries
# while keeping all newly built Python registrations local to our private venv.
purelib=$("$py" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
"$venv/bin/python" - "$purelib" <<'PY'
import sys,sysconfig
from pathlib import Path
path = Path(sysconfig.get_path("purelib")) / "main_li_v2_serving.pth"
path.write_text(f"import site; site.addsitedir({sys.argv[1]!r})\n")
PY
export PYTHON="$venv/bin/python" PATH="$venv/bin:$PATH"
export OMP_NUM_THREADS=1 NANOVLLM_A5_OPS_PYTHON="$PYTHON"
helpers="$root/build/host-tools/tests/operators/lifetch"
mkdir -p "$root/build/host-tools"
git -C "$repo" archive "$tools_rev" tests/operators/lifetch/{peer_g2_input.sh,support/{query_owner_input.py,workloads.py}} |
    tar -x -C "$root/build/host-tools"
support=$root/tests/operators/lifetch/support
export CACHEOS_LI_V2_BRIDGE="$root/build/libqli_v2.so" CACHEOS_LI_V2_CANN="$cann"
# Run a real V2 graph on the selected device before paying for KVAF and LIDU.
# The bridge is private to this test revision, CANN root and Python ABI.
if [[ ! -s "$CACHEOS_LI_V2_BRIDGE" ]]; then
    "$PYTHON" -B "$support/build_native_li_v2.py" --cann "$cann" --output "$CACHEOS_LI_V2_BRIDGE"
fi
"$PYTHON" -B "$support/native_li_v2.py" --smoke
declare -A traces
read -r -a groups <<<"${LI_V2_GROUPS:-10 4 17 7 2}"
read -r -a batches <<<"${LI_V2_BATCHES:-16 1 2 4 8 20 24 28 32}"
(( ${#groups[@]} > 0 && ${#batches[@]} > 0 )) || { echo "No cases selected"; exit 2; }
for group in "${groups[@]}"; do
    case "$group" in 10|4|17|7|2) ;; *) echo "Invalid group $group"; exit 2;; esac
    traces[$group]=$(bash "$helpers/peer_g2_input.sh" "$work" "$group")
    [[ -d "${traces[$group]}" ]]
done
for batch in "${batches[@]}"; do
    case "$batch" in 1|2|4|8|16|20|24|28|32) ;; *) echo "Invalid batch $batch"; exit 2;; esac
done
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
    "$PYTHON" -B "$root/scripts/build.py" --kvaf-root "$sdk" --transport urma --cann "$cann" --soc "$soc" \
        --jobs "${KVAF_BUILD_JOBS:-4}" >"$root/build/main-li-v2-build.log" 2>&1 || { tail -40 "$root/build/main-li-v2-build.log"; exit 1; }
fi
flock -u 8
exec 8>&-
[[ $(git -C "$sdk" rev-parse HEAD) == "$sdk_rev" ]]
git -C "$root" diff --exit-code "$native" -- csrc python scripts
source "$root/scripts/env.sh"
export PYTHONPATH="$support:$root/csrc/operators/lidu/torch_extension:$PYTHONPATH"
"$PYTHON" -B -P - <<'PY'
import kvaf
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
for group in "${groups[@]}"; do
    for batch in "${batches[@]}"; do
        port=$("$PYTHON" -c 'import socket; s=socket.socket(); s.bind(("127.0.0.1",0)); print(s.getsockname()[1])')
        dir="$out/g$group/bs$batch"
        mkdir -p "$dir"
        "${cpu[@]}" --listen 127.0.0.1 --port "$port" --memory-page-mode thp 9>&- >"$dir/cpu.log" 2>&1 &
        server=$!
        for ((i=0;i<100;i++)); do
            if grep -Fq "LISTEN address=127.0.0.1 port=$port" "$dir/cpu.log"; then break; fi
            kill -0 "$server" 2>/dev/null || break
            sleep .1
        done
        grep -Fq "LISTEN address=127.0.0.1 port=$port" "$dir/cpu.log" || { tail -20 "$dir/cpu.log"; exit 1; }
        echo "CASE_BEGIN G$group BS$batch physical_NPU=$card"
        (cd "$dir" && "$PYTHON" -B "$support/pr55_matrix.py" run --trace "${traces[$group]}" \
            --group "$group" --batch "$batch" --output "$out" --kvaf-root "$sdk" \
            --kvaf-server "127.0.0.1:$port" --device 0 --card "$card") 2>&1 | tee "$dir/worker.log" | \
            awk '/^(CASE_BEGIN|REUSED |G[0-9]+ BS|REPORT=)/ {print; fflush()}' || { tail -35 "$dir/worker.log"; exit 1; }
        kill "$server" 2>/dev/null || true
        wait "$server" 2>/dev/null || true
        server=
    done
done
"$PYTHON" -B "$support/pr55_matrix.py" report --output "$out"
echo "RETURN_FILE=$out/summary.md"
cat "$out/summary.md"
