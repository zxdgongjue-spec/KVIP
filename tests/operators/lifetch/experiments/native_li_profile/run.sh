#!/usr/bin/env bash
set -euo pipefail
device=${1:-4}
out=${2:-/tmp/native-li-bs32}
repeats=${3:-5}
if [[ $# != 0 && $# != 1 && $# != 2 && $# != 3 && $# != 5 && $# != 6 ]]; then
    echo "Usage: $0 [device [output [repeats [first_bs last_bs [even-and-one]]]]]" >&2
    exit 2
fi
assets=$(cd -- "$(dirname -- "$0")" && pwd)
repo=$PWD
cann=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
soc=${LIFETCH_SOC:-Ascend950PR_9599}
mkdir -p "$out"
out=$(cd "$out" && pwd)
work=$out/source
PYTHONPATH="$repo/tests/operators/lifetch/support:$repo/python${PYTHONPATH:+:$PYTHONPATH}" python3 - "$work/fixture" <<'PYGEN'
from pathlib import Path
from tempfile import TemporaryDirectory
import sys

import numpy as np

root = Path(sys.argv[1])
sizes = {
    'arg0.bin': 4 * 32 * 128,
    'arg1.bin': 131072 * 128,
    'arg3.bin': 4 * 32 * 4,
    'arg4.bin': 131072 * 4,
    'weights16.bin': 4 * 32 * 2,
}
if all((root / name).is_file() and (root / name).stat().st_size == size
       for name, size in sizes.items()):
    sys.exit(0)

from workloads import prepare_compact_fixture

root.parent.mkdir(parents=True, exist_ok=True)
with TemporaryDirectory(prefix='fixture-', dir=root.parent) as temp:
    generated = Path(temp) / 'input'
    prepare_compact_fixture(generated, 131072, 16384, 5, 32, 43)
    # Use the same BF16 conversion as run_synthetic_batch.
    weights = np.fromfile(generated / 'arg2.bin', dtype=np.uint32)
    if weights.size != 4 * 32:
        raise ValueError(f'Unexpected fixture weights size: {weights.size}')
    (weights >> 16).astype(np.uint16).tofile(generated / 'weights16.bin')

    for name, size in sizes.items():
        if (generated / name).stat().st_size != size:
            raise ValueError(f'Unexpected fixture file size: {name}')
    root.mkdir(exist_ok=True)
    for name in sizes:
        (generated / name).replace(root / name)
PYGEN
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
if [[ $# -ge 5 ]]; then
    "$out/build/native_li_split" "$device" "$work/fixture" "$repeats" "${@:4}" > "$out/measurements.csv"
    python3 "$assets/report.py" "$out/measurements.csv" --score-sweep
else
    "$out/build/native_li_split" "$device" "$work/fixture" "$repeats" > "$out/measurements.csv"
    python3 "$assets/report.py" "$out/measurements.csv"
fi
echo "Raw records: $out/measurements.csv"
