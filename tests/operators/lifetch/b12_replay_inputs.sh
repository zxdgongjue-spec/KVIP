#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Export the five local sources on B24 and verify them on B12 without using an NPU.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
case ${1:-}:$# in
    export:1|import:2) ;;
    *) echo "Usage: bash $0 export | import PACKAGE" >&2; exit 2 ;;
esac
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
python=
for candidate in "${PEER_REPLAY_PYTHON:-}" "$work/peer-baseline/python-da318bdb/bin/python" \
    "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" python3 python3.12 python3.11 /usr/local/python3.12.13/bin/python3 \
    /usr/local/python3.11.10/bin/python3; do
    [[ -n $candidate ]] && candidate=$(type -P -- "$candidate") || continue
    if "$candidate" -B -c 'import sys; assert sys.version_info >= (3, 11); import numpy' 2>/dev/null; then
        python=$candidate
        break
    fi
done
[[ -n $python ]] || { echo 'Missing Python >=3.11 with NumPy. Set PEER_REPLAY_PYTHON.' >&2; exit 1; }
tool="$here/support/b12_replay_inputs.py"
if [[ $1 == import ]]; then
    exec "$python" -B "$tool" import "$work" "$2"
fi

support=45a5521b722788907ef1856e454cd593898bb33c
if ! git -C "$repo" cat-file -e "$support^{commit}" 2>/dev/null; then
    git -C "$repo" -c http.version=HTTP/1.1 fetch -q --no-tags --depth=1 https://gitcode.com/CacheOS/KVIP.git "$support"
fi
temp=$(mktemp -d "$work/.b12-input-export.XXXXXX")
trap 'rm -rf -- "$temp"' EXIT
git -C "$repo" archive "$support" tests/operators/lifetch/{peer_g2_input.sh,support/{workloads.py,query_owner_input.py}} |
    tar -x -C "$temp"
helper="$temp/tests/operators/lifetch/peer_g2_input.sh"
unset PEER_RANKED_INPUT
export PEER_LOCAL_ONLY=1 PYTHON="$python"
sources=()
for group in 10 4 17 7 2; do
    : > "$temp/g$group"
    sources+=("$(PEER_RANKED_HASH_FILE="$temp/g$group" bash "$helper" "$work" "$group")")
done
"$python" -B "$tool" export "$work" "$temp" "${sources[@]}"
