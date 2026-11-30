#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

base=${KVIP_A5_ROOT:-/home/w00568585/vLLM-DSA}
repo=${KVIP_MR44_REPO:-"$base/third_party/KVIP-mr44"}
upstream=${KVIP_MR44_REMOTE:-https://gitcode.com/CacheOS/KVIP.git}
expected=${1:-${KVIP_MR44_EXPECTED_HEAD:-}}
if [[ ! $expected =~ ^[0-9a-f]{40}$ || $# -gt 1 ]]; then
    printf 'Usage: %s <full MR44 commit SHA>\n' "$0" >&2
    exit 2
fi

# The host checkout is shared with the container, including local build output.
if [[ ! -e "$repo/.git" ]]; then
    if [[ -e "$repo" && ( ! -d "$repo" || -n $(ls -A "$repo") ) ]]; then
        printf 'Refusing to initialize a non-empty path: %s\n' "$repo" >&2
        exit 1
    fi
    git init -q -- "$repo"
fi
if ! git -C "$repo" diff --quiet || ! git -C "$repo" diff --cached --quiet; then
    printf 'Tracked or staged changes in %s. Preserve them before switching commits.\n' "$repo" >&2
    exit 1
fi
git -C "$repo" fetch --no-tags "$upstream" refs/merge-requests/44/head
head=$(git -C "$repo" rev-parse FETCH_HEAD)
if ! git -C "$repo" merge-base --is-ancestor "$expected" "$head"; then
    printf 'Commit %s is outside the fetched MR44 history (%s).\n' "$expected" "$head" >&2
    exit 1
fi
if current=$(git -C "$repo" rev-parse --verify HEAD 2>/dev/null) &&
    ! git -C "$repo" merge-base --is-ancestor "$current" "$expected"; then
    printf 'Local commit %s does not fast-forward to %s in %s.\n' "$current" "$expected" "$repo" >&2
    exit 1
fi
git -C "$repo" cat-file -e "$expected:tests/operators/lifetch/run_mr44_launch_detail_a5.sh"
git -C "$repo" switch --detach --no-overwrite-ignore "$expected"
printf 'MR44 source ready in %s at %s\n' "$repo" "$expected"
printf 'In the A5 container, run:\nKVIP_A5_ROOT=%q KVIP_MR44_EXPECTED_HEAD=%q KVIP_A5_DEVICE=0 bash %q\n' \
    "$base" "$expected" "$repo/tests/operators/lifetch/run_mr44_launch_detail_a5.sh"
