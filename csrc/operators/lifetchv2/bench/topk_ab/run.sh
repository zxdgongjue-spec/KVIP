#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
cann=${CANN_ROOT:-/usr/local/Ascend/cann-9.2.0}
device=${1:?usage: run.sh DEVICE OUTPUT [SCORE_FILE]}
mkdir -p "${2:?output directory required}"
out=$(cd "$2" && pwd)
score=${3:-"$out/score-bf16.u16"}
if [[ $# -lt 3 ]]; then
    python "$here/make_scores.py" "$score"
fi
if [[ $(wc -c < "$score") -ne 1048576 ]]; then
    echo 'Expected a raw Q4 × 128K file of unsigned 16-bit sortable scores' >&2
    exit 2
fi
for variant in baseline threshold; do
    build="$out/$variant"
    mkdir -p "$build/headers"
    cp -R "$here/../../op_kernel/." "$build/headers/"
    if [[ $variant == threshold ]]; then
        patch --batch -d "$build/headers" -p1 < "$here/threshold.patch"
    fi
    echo "Building $variant"
    if ! { cmake -S "$here" -B "$build" -DCANN_ROOT="$cann" -DKERNEL_HEADERS="$build/headers" \
        -DSOC_VERSION=Ascend950PR_9599 -DRUN_MODE=npu &&
        cmake --build "$build" --target topk_ab -j2; } > "$build/build.log" 2>&1; then
        tail -n 80 "$build/build.log" >&2
        exit 1
    fi
done
for width in 1 8; do
    for variant in baseline threshold; do
        build="$out/$variant"
        echo "Running $variant on $width AIV(s)"
        log="$build/width-$width.log"
        if ! timeout 120s "$build/topk_ab" "$score" "$device" "$width" 4 20 > "$log" 2>&1; then
            tail -n 60 "$log" >&2
            exit 1
        fi
    done
done
python "$here/report.py" "$out" "${LIFETCH_TOPK_CLOCK_MHZ:-}"
