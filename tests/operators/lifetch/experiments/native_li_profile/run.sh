#!/usr/bin/env bash
set -euo pipefail
device=${1:-4}
out=${2:-/tmp/native-li-bs32}
repeats=${3:-5}
assets=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$PWD
cann=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
soc=${LIFETCH_SOC:-Ascend950PR_9599}
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$out/source
mkdir -p "$work/fixture"
if [[ ! -s "$work/fixture/weights16.bin" ]]; then
    PYTHONPATH="$repo/tests/operators/lifetch/support:$repo/python${PYTHONPATH:+:$PYTHONPATH}" python3 - "$work/fixture" <<'PY'
from pathlib import Path
from workloads import prepare_compact_fixture
import sys
import numpy as np

root = Path(sys.argv[1])
prepare_compact_fixture(root, 131072, 16384, 5, 32, 43)
raw = root / 'arg2.bin'
if raw.stat().st_size == 4 * 32 * 2:
    (root / 'weights16.bin').write_bytes(raw.read_bytes())
else:
    a = np.fromfile(raw, dtype=np.uint32)
    assert a.size == 4 * 32
    (a >> 16).astype(np.uint16).tofile(root/'weights16.bin')
PY
fi
# Some CANN environment scripts reference unset variables.
set +u
source "$cann/set_env.sh"
set -u
if [[ ${LIFETCH_RUN_MODE:-npu} == sim ]]; then
    export LD_LIBRARY_PATH="$cann/aarch64-linux/simulator/dav_3510/lib:${LD_LIBRARY_PATH:-}"
fi
{ cmake -S "$assets" -B "$out/build" -DCANN_ROOT="$cann" -DSOC_VERSION="$soc" -DRUN_MODE="${LIFETCH_RUN_MODE:-npu}"
  cmake --build "$out/build" -j2
} >"$out/build.log" 2>&1 || { tail -n 100 "$out/build.log" >&2; exit 1; }
cd "$out"
"$out/build/native_li_split" "$device" "$work/fixture" "$repeats" > "$out/measurements.csv"
python3 "$assets/report.py" "$out/measurements.csv"
echo "Raw records: $out/measurements.csv"
