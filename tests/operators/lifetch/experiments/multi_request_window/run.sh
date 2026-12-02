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
printf 'cold_tokens,requests,ticks\n' >"$output/samples.csv"
for cold in ${LIFETCH_COLD_KIB:-4 8 12 16 20 24 28 32}; do
    for requests in ${LIFETCH_REQUESTS:-1 2 4}; do
        case_dir="$output/cold${cold}k-requests$requests"
        mkdir -p "$case_dir"
        for ((repeat=1; repeat<=${LIFETCH_REPEATS:-3}; ++repeat)); do
            log="$case_dir/run-$repeat.log"
            if ! (cd "$case_dir" && "$output/build/real_topk_sim" "$device" "$((cold * 1024))" "$requests") >"$log" 2>&1; then
                tail -80 "$log" >&2
                exit 1
            fi
            sample=$(sed -n 's/^CSV,//p' "$log")
            if [[ -z $sample ]]; then
                echo "No verified sample in $log" >&2
                tail -80 "$log" >&2
                exit 1
            fi
            printf '%s\n' "$sample" >>"$output/samples.csv"
        done
        echo "PASS Cold ${cold}K, ${requests} requests" >&2
    done
done
python3 - "$output/samples.csv" <<'PY'
import csv
import sys
from collections import defaultdict
from statistics import median

samples = defaultdict(list)
with open(sys.argv[1], newline="") as source:
    for row in csv.DictReader(source):
        samples[int(row["cold_tokens"]), int(row["requests"])].append(int(row["ticks"]))
print("Cold tokens | 1 request | 2 requests | 4 requests")
print("            |     p50 ticks per window")
for tokens in sorted({key[0] for key in samples}):
    columns = [f"{median(samples[tokens, rows]):.0f}" if (tokens, rows) in samples else "-"
               for rows in (1, 2, 4)]
    print(f"{tokens // 1024:>9}K | " + " | ".join(f"{value:>10}" for value in columns))
PY
echo "Samples: $output/samples.csv"
