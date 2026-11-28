#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
runner="$here/run_fixed_q4_combo_a5.sh"
root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
export KVIP_PYTHON="${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}"
export KVIP_KVAF_ROOT="${KVIP_KVAF_ROOT:-$root/KVAF-unified-813f1750}"
export KVIP_AB_OUTPUT="${KVIP_AB_OUTPUT:-$root/results/lifetch-mr44-score-reassign}"

case "${1:-}" in
    --dry-run)
        exec bash "$runner" --score-reassign --dry-run
        ;;
    ''|--timing-only|--trace-only) ;;
    *) printf 'Usage: %s [--dry-run | --timing-only | --trace-only]\n' "$0" >&2; exit 2 ;;
esac

if [[ -n ${KVIP_A5_PHYSICAL_NPU:-} ]]; then
    cache="$KVIP_KVAF_ROOT/build-npu/CMakeCache.txt"
    cann=$(sed -n 's/^ASCEND_CANN_PACKAGE_PATH:[^=]*=//p' "$cache")
    if [[ -z "$cann" || ! -r "$cann/set_env.sh" ]]; then
        printf 'CANN installation recorded in %s is unavailable.\n' "$cache" >&2
        exit 1
    fi
    probe=$(
        set +u
        source "$cann/set_env.sh"
        "$KVIP_PYTHON" - "$KVIP_A5_PHYSICAL_NPU" <<'PY'
import ctypes as c
import sys

acl = c.CDLL('libascendcl.so')

def check(name, status):
    if status:
        raise SystemExit(f'{name} returned {status}')

physical = int(sys.argv[1])
matches = []
check('aclInit', acl.aclInit(None))
try:
    count = c.c_uint32()
    check('aclrtGetDeviceCount', acl.aclrtGetDeviceCount(c.byref(count)))
    for ordinal in range(count.value):
        logical, mapped = c.c_int32(), c.c_int32()
        check('user to logical', acl.aclrtGetLogicDevIdByUserDevId(ordinal, c.byref(logical)))
        check('logical to physical', acl.aclrtGetPhyDevIdByLogicDevId(logical.value, c.byref(mapped)))
        if mapped.value == physical:
            matches.append(ordinal)
finally:
    check('aclFinalize', acl.aclFinalize())

if len(matches) != 1:
    raise SystemExit(f'Physical NPU {physical} is not uniquely visible in the container: {matches}')
print(f'MR44_DEVICE={matches[0]}')
PY
    )
    KVIP_A5_DEVICE=$(sed -n 's/^MR44_DEVICE=//p' <<< "$probe")
    [[ "$KVIP_A5_DEVICE" =~ ^[0-9]+$ ]]
    printf 'Physical NPU %s maps to runner device %s\n' "$KVIP_A5_PHYSICAL_NPU" "$KVIP_A5_DEVICE"
fi
export KVIP_A5_DEVICE="${KVIP_A5_DEVICE:-0}"

case "${1:-}" in
    --timing-only)
        exec bash "$runner" --score-reassign --warmup 2 --iterations 5
        ;;
    --trace-only)
        exec bash "$runner" --score-reassign --trace-only --warmup 1
        ;;
    '')
        bash "$runner" --score-reassign --dry-run
        bash "$runner" --score-reassign --warmup 2 --iterations 5
        exec bash "$runner" --score-reassign --trace-only --warmup 1
        ;;
esac
