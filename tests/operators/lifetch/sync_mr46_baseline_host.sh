#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

release=${1:?Usage: sync_mr46_baseline_host.sh RUNNER_COMMIT [A5_ROOT]}
root=${2:-/home/w00568585/vLLM-DSA}
if [[ ! $release =~ ^[0-9a-f]{40}$ ]]; then
  printf 'Expected a full MR46 runner commit SHA, got %s\n' "$release" >&2
  exit 2
fi
third_party="$root/third_party"
repo="$third_party/KVIP-mr46-baseline-${release:0:8}"
baseline=af52a02b97daddadd5d93b9d100f2ff1b03b499d
candidate=be893ded6f098c3486a1966ed18df085bac4b336
url=https://gitcode.com/CacheOS/KVIP.git
test -d "$root"
mkdir -p "$third_party"

exec 9>"$third_party/.kvip-mr46-baseline-${release:0:8}.lock"
flock -n 9
if [[ ! -e $repo ]]; then
  scratch=$(mktemp -d "$third_party/.kvip-mr46-baseline.XXXXXX")
  trap 'rm -rf -- "$scratch"' EXIT
  git -C "$scratch" init -q
  git -C "$scratch" fetch --no-tags "$url" refs/merge-requests/46/head
  git -C "$scratch" merge-base --is-ancestor "$release" FETCH_HEAD
  git -C "$scratch" merge-base --is-ancestor "$candidate" "$release"
  git -C "$scratch" merge-base --is-ancestor "$baseline" "$candidate"
  git -C "$scratch" checkout -q --detach "$release"
  test -r "$scratch/tests/operators/lifetch/run_mr46_baseline_a5.sh"
  mv -- "$scratch" "$repo"
  trap - EXIT
fi

test "$(git -C "$repo" rev-parse HEAD)" = "$release"
test -z "$(git -C "$repo" status --porcelain --untracked-files=no)"
git -C "$repo" merge-base --is-ancestor "$baseline" "$candidate"
git -C "$repo" merge-base --is-ancestor "$candidate" "$release"
runner="$repo/tests/operators/lifetch/run_mr46_baseline_a5.sh"
test -r "$runner"
printf 'KVIP_MR46_ROOT=%s\nRUNNER=%s\nrunner_revision=%s\naf52=%s\nmr46=%s\n' \
  "$repo" "$runner" "$release" "$baseline" "$candidate"
