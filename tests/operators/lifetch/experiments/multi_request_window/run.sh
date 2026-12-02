#!/usr/bin/env bash
set -eo pipefail
if [[ $# != 3 ]]; then
    echo "Usage: $0 DEVICE KVAF_ROOT_OR_INCLUDE OUTPUT" >&2
    exit 2
fi
device=$1
if [[ ! -d $2 ]]; then
    echo "KVAF directory does not exist: $2. Pass the KVAF repository root or the device header directory." >&2
    exit 2
fi
kvaf=$(cd "$2" && pwd)
headers=
for candidate in "$kvaf" \
    "$kvaf/access_operator/algorithms/get/direct/urma_aiv/include" \
    "$kvaf/access_operator/demo/aiv_batch_get/include" \
    "$kvaf/kvaf/algorithms/get/direct/urma_aiv/include"; do
    if [[ -f "$candidate/kvaf_batch_get_device.h" ]]; then
        headers=$candidate
        break
    fi
done
if [[ -z $headers ]]; then
    echo "Missing kvaf_batch_get_device.h under $kvaf. Use the KVAF checkout prepared by the KVIP build." >&2
    exit 2
fi
echo "KVAF device headers: $headers"
mkdir -p "$3"
output=$(cd "$3" && pwd)
source_dir=$(cd "$(dirname "$0")" && pwd)
cann=${ASCEND_HOME_PATH:-/usr/local/Ascend/cann}
mode=${LIFETCH_RUN_MODE:-npu}
source "$cann/set_env.sh"
if [[ $mode == sim ]]; then
    export LD_LIBRARY_PATH="$cann/aarch64-linux/simulator/dav_3510/lib:${LD_LIBRARY_PATH:-}"
fi
if ! {
    cmake -S "$source_dir" -B "$output/build" -DASCEND_CANN_PACKAGE_PATH="$cann" \
        -DKVAF_INCLUDE="$headers" -DRUN_MODE="$mode" -DSOC_VERSION="${LIFETCH_SOC:-Ascend950PR_9599}"
    cmake --build "$output/build" -j2
} >"$output/build.log" 2>&1; then
    tail -100 "$output/build.log" >&2
    exit 1
fi
fixture=${LIFETCH_WINDOW_FIXTURE:-current}
default_cold="4 8 12 16 20 24 28 32"
if [[ $fixture == legacy16 ]]; then
    default_cold=16
fi
echo "Window fixture: $fixture"
log="$output/runner.log"
if ! (cd "$output" && "$output/build/real_topk_sim" "$device" "${LIFETCH_REPEATS:-3}" \
    "${LIFETCH_COLD_KIB:-$default_cold}" "${LIFETCH_REQUESTS:-1 2 4}" "$fixture") \
    2> >(tee "$output/runner.stderr.log" >&2) >"$log"; then
    tail -80 "$log" >&2
    exit 1
fi
{
    printf 'cold_tokens,requests,latency_us\n'
    sed -n 's/^CSV,//p' "$log"
} >"$output/samples.csv"
python3 - "$output/samples.csv" <<'PY'
import csv
import sys
from collections import defaultdict
from statistics import median

samples = defaultdict(list)
with open(sys.argv[1], newline="") as source:
    for row in csv.DictReader(source):
        samples[int(row["cold_tokens"]), int(row["requests"])].append(float(row["latency_us"]))
print("Cold tokens | 1 request | 2 requests | 4 requests")
print("            |     p50 latency (us)")
for tokens in sorted({key[0] for key in samples}):
    columns = [f"{median(samples[tokens, rows]):.2f}" if (tokens, rows) in samples else "-"
               for rows in (1, 2, 4)]
    print(f"{tokens // 1024:>9}K | " + " | ".join(f"{value:>10}" for value in columns))
PY
echo "Samples: $output/samples.csv"
