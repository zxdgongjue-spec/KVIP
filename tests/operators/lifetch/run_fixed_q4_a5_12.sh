#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run from the already configured kvaf_vllm_ascend container on a5-12.
set -eo pipefail

repo=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
mode=${1:---help}
if (( $# )); then shift; fi
runner="$repo/tests/operators/lifetch/support/fixed_q4_a5_12.py"

case "$mode" in
  --dry-run)
    exec "${KVIP_PYTHON:-python3}" -B "$runner" --dry-run "$@"
    ;;
  packed-synthetic)
    if [[ "${1:-}" == --dry-run ]]; then
      shift
      exec "${KVIP_PYTHON:-python3}" -B "$runner" --synthetic --dry-run "$@"
    fi
    packed_input=(--synthetic)
    packed_name=synthetic
    ;;
  packed-full|packed-main-quick)
    runner="$repo/tests/operators/lifetch/support/fixed_q4_full_a5.py"
    packed_input=()
    packed_name=full
    if [[ "$mode" == packed-main-quick ]]; then
      packed_input=(--main-quick)
      packed_name=main-quick
    fi
    for option in "$@"; do
      case "$option" in
        --dry-run|--help|-h) exec "${KVIP_PYTHON:-python3}" -B "$runner" "${packed_input[@]}" "$@" ;;
      esac
    done
    ;;
  packed-q1-pair|packed-large-q1-pair|packed-large-q-policy)
    trial=--window-q1-pair
    packed_name=window-q1
    case "$mode" in
      packed-large-q1-pair)
        trial=--large-window-q1-pair
        packed_name=large-window-q1
        ;;
      packed-large-q-policy)
        trial=--large-window-q-policy
        packed_name=large-q-policy
        ;;
    esac
    if [[ "${1:-}" == --dry-run ]]; then
      shift
      exec "${KVIP_PYTHON:-python3}" -B "$runner" --dry-run --synthetic "$trial" "$@"
    fi
    packed_input=(--synthetic "$trial")
    ;;
  packed) ;;
  *)
    printf '%s\n' 'Usage:' '  run_fixed_q4_a5_12.sh packed G2_PREPARED_TRACE [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-synthetic [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-full [--include-deferred] [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-main-quick [--isolate] [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-q1-pair [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-large-q1-pair [runner options]' \
      '  run_fixed_q4_a5_12.sh packed-large-q-policy [runner options]' \
      '  run_fixed_q4_a5_12.sh --dry-run'
    if [[ "$mode" == --help || "$mode" == -h ]]; then exit 0; fi
    exit 2
    ;;
esac

root=${KVIP_A5_ROOT:-"$repo"}
kvaf=${KVIP_KVAF_ROOT:-"$repo/third_party/KVAF"}
lidu=${KVIP_LIDU_ROOT:-"$repo/csrc/operators/lidu"}
py=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
build="$kvaf/build-npu"
results=${KVIP_A5_RESULTS:-"$root/results"}
physical_npu=${KVIP_A5_PHYSICAL_NPU:-2}
if [[ ! "$physical_npu" =~ ^(0|[1-9][0-9]*)$ ]]; then
  printf 'KVIP_A5_PHYSICAL_NPU must be a physical NPU number.\n' >&2
  exit 2
fi
if [[ "$mode" == packed ]]; then
  trace=${1:?Pass the prepared real G2 capture directory in the container}
  shift
  if [[ ! -d "$trace" ]]; then
    printf 'Prepared G2 capture is missing in the container: %s\n' "$trace" >&2
    exit 2
  fi
  packed_input=(--trace "$trace")
  packed_name=g2
fi

git -C "$repo" diff --quiet HEAD --
git -C "$repo" merge-base --is-ancestor 555e1e51c3639fad47e0132eaab426582cddc543 HEAD
case "$(git -C "$kvaf" rev-parse HEAD)" in
  54b5fd0b4703ed849467f357cfaca9f499236798|813f1750a50b7e6c92d5f5397f2fbc05befef6da) ;;
  *) printf 'Use the main KVAF 54b5fd0b or the historical A5 KVAF 813f1750 checkout.\n' >&2; exit 1 ;;
esac
for kind in get put; do
  test -s "$build/bin/kvaf_execute_batch_${kind}_kernels.o"
done

cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$build/CMakeCache.txt")
test -n "$cann"
source "$cann/set_env.sh"
mkdir -p "$results"
exec 9>"$results/.lifetch-a5-12-physical${physical_npu}.lock"
flock -n 9 || { printf 'Another LIFetch run holds the physical NPU %s lock.\n' "$physical_npu" >&2; exit 1; }

probe=$("$py" - "$physical_npu" <<'PY'
import ctypes as c
import sys

acl = c.CDLL("libascendcl.so")
acl.aclGetRecentErrMsg.restype = c.c_char_p

def check(name, code):
    if code:
        msg = (acl.aclGetRecentErrMsg() or b"").decode(errors="replace")
        raise SystemExit(f"{name}: rc={code}\n{msg}")

check("aclInit", acl.aclInit(None))
requested = int(sys.argv[1])
count = c.c_uint32()
check("aclrtGetDeviceCount", acl.aclrtGetDeviceCount(c.byref(count)))
matches = []
for device in range(count.value):
    logical, physical = c.c_int32(), c.c_int32()
    check("user to logical", acl.aclrtGetLogicDevIdByUserDevId(device, c.byref(logical)))
    check("logical to physical", acl.aclrtGetPhyDevIdByLogicDevId(logical.value, c.byref(physical)))
    print(f"device={device} logical={logical.value} physical={physical.value}", file=sys.stderr)
    if physical.value == requested:
        matches.append(device)
if len(matches) != 1:
    raise SystemExit(f"Expected one mapping for physical NPU {requested}, found {matches}")
check(f"aclrtSetDevice on physical NPU {requested}", acl.aclrtSetDevice(matches[0]))
print(f"BENCH_DEVICE={matches[0]}")
PY
) || { printf '%s\n' "$probe" >&2; exit 1; }
device=$(sed -n 's/^BENCH_DEVICE=//p' <<< "$probe")
[[ "$device" =~ ^[0-9]+$ ]]
printf 'ACL OK: physical=%s device=%s\n' "$physical_npu" "$device"

libs=("$lidu"/_custom_opp/vendors/*/op_api/lib/libcust_opapi.so)
if [[ ${#libs[@]} -ne 1 || ! -f "${libs[0]}" ]]; then
  printf 'Expected built LIDU OPP under %s\n' "$lidu" >&2
  exit 1
fi
export KVIP_LIDU_OPP="${libs[0]%/op_api/lib/libcust_opapi.so}"
export ASCEND_CUSTOM_OPP_PATH="$KVIP_LIDU_OPP${ASCEND_CUSTOM_OPP_PATH:+:$ASCEND_CUSTOM_OPP_PATH}"
export PYTHONPATH="$build/python:$lidu/torch_extension${PYTHONPATH:+:$PYTHONPATH}"
PYTHONPATH="$repo/python:$PYTHONPATH" "$py" - "$build" <<'PY'
import sys
import acl, kvaf, torch, torch_npu
from kvip.runtime.build import kvaf_build_paths
from nanovllm_dsa_lidu_fused_batch_get_prepare_mtp import lidu_fused_batch_get_prepare_mtp_out

kvaf_build_paths(sys.argv[1])
getattr(kvaf.NpuRuntime, "get_graph_urma_resources")
if not callable(lidu_fused_batch_get_prepare_mtp_out):
    raise SystemExit("LIDU registration is unavailable")
print("CANN, KVAF and LIDU OK")
PY

out=$(mktemp -d "$results/packed-$packed_name-card${physical_npu}.XXXXXX")
printf 'OUTPUT_PARENT=%s\n' "$out"
PYTHONPATH="$repo/python:$PYTHONPATH" "$py" -B "$runner" "$@" "${packed_input[@]}" \
  --device "$device" --physical-npu "$physical_npu" --kvaf-root "$kvaf" --output "$out/run"
