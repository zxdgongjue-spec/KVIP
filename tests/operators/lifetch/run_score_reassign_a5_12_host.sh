#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

ctr=${KVIP_A5_CONTAINER:-kvaf_vllm_ascend}
root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
physical=${KVIP_A5_PHYSICAL_NPU:-2}
stage=$(mktemp -d "${TMPDIR:-/tmp}/kvip-mr44.XXXXXX")
trap 'rm -r -- "$stage"' EXIT

git init -q --bare "$stage/repo.git"
git -C "$stage/repo.git" fetch --no-tags https://gitcode.com/CacheOS/KVIP.git \
    refs/merge-requests/44/head:refs/heads/pinned
sha=$(git -C "$stage/repo.git" rev-parse refs/heads/pinned)
git -C "$stage/repo.git" bundle create "$stage/mr44.bundle" refs/heads/pinned
printf 'MR44 %s -> %s:%s/KVIP-mr44\n' "$sha" "$ctr" "$root"

docker exec -i -e KVIP_A5_ROOT="$root" -e KVIP_A5_PHYSICAL_NPU="$physical" "$ctr" bash -c '
    set -euo pipefail
    sha=$1
    shift
    test -d "$KVIP_A5_ROOT"
    repo="$KVIP_A5_ROOT/KVIP-mr44"
    bundle=$(mktemp /tmp/kvip-mr44.XXXXXX)
    trap '\''rm -f -- "$bundle"'\'' EXIT
    cat > "$bundle"
    [[ -e "$repo/.git" ]] || git init -q "$repo"
    if [[ -n $(git -C "$repo" status --porcelain --untracked-files=no) ]]; then
        printf "Tracked edits in %s. Keep or stash them before updating.\n" "$repo" >&2
        exit 1
    fi
    git -C "$repo" fetch --no-tags "$bundle" refs/heads/pinned
    test "$(git -C "$repo" rev-parse FETCH_HEAD)" = "$sha"
    git -C "$repo" switch --detach "$sha"
    git -C "$repo" log -1 --oneline
    rm -f -- "$bundle"
    trap - EXIT
    exec bash "$repo/tests/operators/lifetch/run_score_reassign_a5_12.sh" "$@"
' bash "$sha" "$@" < "$stage/mr44.bundle"
