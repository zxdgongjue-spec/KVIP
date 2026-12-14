#!/usr/bin/env bash
# Run on the development PC. Print the server command only after a verified
# round trip through the two remote repositories. Never copy a worktree to B.
set -euo pipefail
cd "$(dirname "$0")/.."
branch=test/b16-ccu-lifetch
origin=https://gitcode.com/CacheOS/KVIP.git
sdk=https://gitcode.com/CacheOS/KVAF.git
sdk_rev=612aac3610ab2e957fa9a0b9e2fbd80edd907218
mode=${2:---optimized}
if [[ $# -lt 1 || $# -gt 2 || ! $1 =~ ^[0-9a-f]{40}$ || ! $mode =~ ^--(optimized|targeted|split-first|mix-ccu|post-ccu|flow-ccu|scale-ccu|stream-ccu|stripe-ccu|bank-ccu|fast-ccu|official-ccu|pipeline-ccu|hybrid-ccu|unified-ccu|tail-ccu)$ ]]; then
    echo "Usage: bash scripts/publish_b20_ccu.sh FULL_KVIP_COMMIT [--optimized|--targeted|--split-first|--mix-ccu|--post-ccu|--flow-ccu|--scale-ccu|--stream-ccu|--stripe-ccu|--bank-ccu|--fast-ccu|--official-ccu|--pipeline-ccu|--hybrid-ccu|--unified-ccu|--tail-ccu]" >&2
    exit 2
fi
rev=$1
tuning_run=0
if [[ $mode == --stream-ccu || $mode == --stripe-ccu || $mode == --bank-ccu || $mode == --fast-ccu || $mode == --official-ccu || $mode == --pipeline-ccu || $mode == --hybrid-ccu || $mode == --unified-ccu || $mode == --tail-ccu ]]; then tuning_run=1; fi
card=4
if [[ $mode == --split-first || $mode == --mix-ccu || $mode == --post-ccu ]]; then card=0; fi
if [[ $mode == --flow-ccu || $mode == --scale-ccu || $tuning_run == 1 ]]; then card=1; fi
card=${B16_CARD:-$card}
[[ $card =~ ^[0-7]$ ]] || { echo "B16_CARD must be a physical NPU index from 0 through 7" >&2; exit 2; }
git status --short --branch
[[ "$(git rev-parse HEAD)" == "$rev" && "$(git symbolic-ref --short HEAD)" == "$branch" &&
   -z "$(git status --porcelain)" && "$(git remote get-url --push origin)" == "$origin" ]] ||
    { echo "Expected a clean KVIP $branch checkout at $rev with its GitCode origin" >&2; exit 1; }
git -c http.version=HTTP/1.1 push origin "$rev:refs/heads/$branch"
tmp=$(mktemp -d)
trap 'rm -rf -- "$tmp"' EXIT
git -c http.version=HTTP/1.1 clone -q --depth 1 -b "$branch" "$origin" "$tmp/KVIP"
[[ "$(git -C "$tmp/KVIP" rev-parse HEAD)" == "$rev" ]] || { echo "KVIP branch has moved" >&2; exit 1; }
git -c http.version=HTTP/1.1 clone -q --depth 1 -b test/b16-get656-v1 "$sdk" "$tmp/KVAF"
[[ "$(git -C "$tmp/KVAF" rev-parse HEAD)" == "$sdk_rev" ]] || { echo "KVAF branch has moved" >&2; exit 1; }
patches=(kvaf-main-fused-device kvaf-main-fused-resources kvaf-prepared-get-lease kvaf-live-descriptors kvaf-ccu-lookahead)
if [[ $mode != --optimized ]]; then patches+=(kvaf-ccu-ready-wait kvaf-ccu-worker-lookahead); fi
if [[ $mode == --split-first || $mode == --*-ccu ]]; then patches+=(kvaf-ccu-rolling-cke); fi
if [[ $mode == --*-ccu ]]; then
    patches+=(kvaf-ccu-tail kvaf-ccu-mix-device kvaf-ccu-mix-host kvaf-ccu-die-init kvaf-ccu-split-entry kvaf-ccu-post-stripe kvaf-ccu-post-chain)
fi
if [[ $mode == --flow-ccu || $mode == --scale-ccu || $tuning_run == 1 ]]; then patches+=(kvaf-ccu-post-flow); fi
if [[ $mode == --scale-ccu || $tuning_run == 1 ]]; then patches+=(kvaf-ccu-post-scale); fi
if [[ $tuning_run == 1 ]]; then patches+=(kvaf-ccu-post-stream kvaf-ccu-post-tune); fi
if [[ $mode == --fast-ccu || $mode == --official-ccu || $mode == --pipeline-ccu || $mode == --hybrid-ccu || $mode == --unified-ccu || $mode == --tail-ccu ]]; then patches+=(kvaf-ccu-post-prefetch); fi
if [[ $mode == --official-ccu || $mode == --pipeline-ccu || $mode == --hybrid-ccu || $mode == --unified-ccu || $mode == --tail-ccu ]]; then patches+=(kvaf-ccu-post-official); fi
if [[ $mode == --tail-ccu ]]; then patches+=(kvaf-ccu-worker-fanin); fi
patches+=(kvaf-aiv-put-teardown kvaf-cpu-pull-target-teardown)
for patch in "${patches[@]}"; do
    git -C "$tmp/KVAF" apply "$tmp/KVIP/scripts/patches/$patch.patch"
done
bash -n "$tmp/KVIP/tests/operators/lifetch/b16_ccu.sh"
bash -n "$tmp/KVIP/tests/operators/lifetch/support/b16_seed_guard.sh"
echo "VERIFIED KVIP=$rev KVAF=$sdk_rev"
echo "Serving container, physical NPU $card"
printf 'd=$(mktemp -d) && git -c http.version=HTTP/1.1 clone -q --depth 1 -b %s %s "$d" && test "$(git -C "$d" rev-parse HEAD)" = %s && env -u KVAF_CPU_SERVICE_ADDR bash "$d/tests/operators/lifetch/b16_ccu.sh" %s %s\n' "$branch" "$origin" "$rev" "$mode" "$card"
