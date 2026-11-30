#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo=${1:?repository} rev=${2:?revision} site=${3:?b12/b16/b20/b24} card=${4:?physical card}
mode=${5:-run}
[[ $rev =~ ^[0-9a-f]{40}$ && $(git -C "$repo" rev-parse --verify "$rev^{commit}") == "$rev" ]]
[[ $site =~ ^b(12|16|20|24)$ && $card =~ ^[0-7]$ && $mode =~ ^(run|priority)$ ]]
export PEER_G2_WORK=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$PEER_G2_WORK"
source_dir=$(mktemp -d "$PEER_G2_WORK/credit-grid-launcher.XXXXXX")
trap 'rm -rf -- "$source_dir"' EXIT
git -C "$repo" archive "$rev" tests/operators/lifetch | tar -x -C "$source_dir"
controller="$source_dir/tests/operators/lifetch/support/credit_strategy_grid.py"
for py in "${PEER_REPLAY_PYTHON:-$PEER_G2_WORK/peer-baseline/python-da318bdb/bin/python}" /usr/local/python3.12.13/bin/python3 python3; do
    if "$py" -B -c 'import sys, numpy; assert sys.version_info >= (3, 11)' >/dev/null 2>&1; then
        "$py" -B "$controller" "$repo" "$rev" "$site" "$card" "$mode"
        exit
    fi
done
echo 'The replay controller requires Python 3.11+ with NumPy.' >&2
exit 1
