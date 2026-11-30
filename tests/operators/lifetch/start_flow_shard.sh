#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail
repo=${1:?KVIP repository} rev=${2:?full SHA} site=${3:?site} card=${4:?physical card}
shard=${5:?small3/small2/quarter3/single} hours=${6:-6.5}
[[ $rev =~ ^[0-9a-f]{40}$ && $(git -C "$repo" rev-parse --verify "$rev^{commit}") == "$rev" ]]
[[ $site =~ ^b(12|16|20|24)$ && $card =~ ^[0-7]$ && $shard =~ ^(small3|small2|quarter3|single)$ ]]
[[ $hours =~ ^[0-9]+([.][0-9]+)?$ && $hours =~ [1-9] ]]
export PEER_G2_WORK=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
export PEER_HBM_COMPARE_SMI=${PEER_HBM_COMPARE_SMI:-1} PEER_PACKED_HBM_WAIT=${PEER_PACKED_HBM_WAIT:-90}
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
mkdir -p "$PEER_G2_WORK"
job=$(mktemp -d "$PEER_G2_WORK/$site-npu$card-$shard.XXXXXX")
git -C "$repo" archive "$rev" tests/operators/lifetch | tar -x -C "$job"
support="$job/tests/operators/lifetch/support"
for py in "${PEER_REPLAY_PYTHON:-$PEER_G2_WORK/peer-baseline/python-da318bdb/bin/python}" /usr/local/python3.12.13/bin/python3 python3; do
    if "$py" -B -c 'import sys, numpy; assert sys.version_info >= (3, 11)' >/dev/null 2>&1; then
        nohup "$py" -B "$support/flow_shard_runner.py" "$repo" "$rev" "$site" "$card" "$shard" "$hours" \
            </dev/null >"$job/run.log" 2>&1 &
        printf 'PID=%s\nRUN_LOG=%s\n查看进度：tail -f "%s"\n' "$!" "$job/run.log" "$job/run.log"
        exit 0
    fi
done
echo 'The replay controller requires Python 3.11+ with NumPy.' >&2
exit 1
