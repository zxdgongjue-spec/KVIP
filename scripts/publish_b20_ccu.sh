#!/usr/bin/env bash
# Run on the development PC. Print the server command only after a verified
# round trip through the two remote repositories. Never copy a worktree to B.
set -euo pipefail
cd "$(dirname "$0")/.."
branch=test/b16-ccu-lifetch
origin=https://gitcode.com/CacheOS/KVIP.git
sdk=https://gitcode.com/CacheOS/KVAF.git
sdk_rev=612aac3610ab2e957fa9a0b9e2fbd80edd907218
if [[ $# != 1 || ! $1 =~ ^[0-9a-f]{40}$ ]]; then
    echo "Usage: bash scripts/publish_b20_ccu.sh FULL_KVIP_COMMIT" >&2
    exit 2
fi
rev=$1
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
for patch in kvaf-main-fused-device kvaf-main-fused-resources kvaf-prepared-get-lease kvaf-live-descriptors kvaf-ccu-lookahead kvaf-aiv-put-teardown kvaf-cpu-pull-target-teardown; do
    git -C "$tmp/KVAF" apply "$tmp/KVIP/scripts/patches/$patch.patch"
done
bash -n "$tmp/KVIP/tests/operators/lifetch/b16_ccu.sh"
echo "VERIFIED KVIP=$rev KVAF=$sdk_rev"
echo "Server 20, serving container, physical NPU 4"
printf 'd=$(mktemp -d) && git -c http.version=HTTP/1.1 clone -q --depth 1 -b %s %s "$d" && test "$(git -C "$d" rev-parse HEAD)" = %s && env -u KVAF_CPU_SERVICE_ADDR bash "$d/tests/operators/lifetch/b16_ccu.sh" --optimized 4\n' "$branch" "$origin" "$rev"
