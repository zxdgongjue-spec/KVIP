#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Run the fixed-GET pair and the independent G7 observer consecutively on one card.
set -euo pipefail
repo=${1:?KVIP repository}
controller=${2:?strict-pair controller commit}
site=${3:?B20 or B24}
mode=${4:-strict-and-cq}
case "$mode" in strict-and-cq|combined) ;; *) echo "Expected strict-and-cq or combined" >&2; exit 2 ;; esac
case "$site" in B20) card=7 ;; B24) card=0 ;; *) echo "Expected B20 or B24" >&2; exit 2 ;; esac
if (( $# > 5 )); then echo 'Expected repository, revision, site, mode and optional physical NPU' >&2; exit 2; fi
if (( $# == 5 )); then
    [[ $5 == "$card" || ( $site == B20 && $mode == combined && $5 == 0 ) ]] || {
        echo "Unsupported site/mode/physical NPU: $site/$mode/$5" >&2; exit 2;
    }
    card=$5
fi
export BS20_TAIL_TARGET_CARD=$card
[[ "$controller" =~ ^[0-9a-f]{40}$ ]]
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
mkdir -p "$work/fused-scan-sources"
job=$(mktemp -d "$work/fused-scan-sources/bs20-tail-$site-npu$card.XXXXXX")
export PEER_G2_WORK="$work" PEER_KVIP_REPO="$repo" PEER_LOCAL_ONLY=1
observer=d8a4d53016d328217a9af87ba98e8a6db64e8a9c
remote=https://gitcode.com/CacheOS/KVIP.git

run_check() (
    set -euo pipefail
    rev=$1
    mode=$2
    artifact=$3
    src="$job/$mode"
    if ! git -C "$repo" cat-file -e "${rev}^{commit}" 2>/dev/null; then
        git -C "$repo" -c http.version=HTTP/1.1 fetch -q --no-tags "$remote" "$4"
    fi
    git -C "$repo" worktree add -q --detach "$src" "$rev"
    [[ $(git -C "$src" rev-parse HEAD) == "$rev" ]]
    bash "$src/tests/operators/lifetch/bs20_tail_pair.sh" "$site" "$mode"
    [[ -s $artifact ]] || { printf 'MISSING_RESULT=%s\n' "$artifact" >&2; exit 1; }
    printf 'VERIFIED_FILE=%s\n' "$artifact"
)

strict_file="$work/$site-NPU$card-BS20-tail-strict-${controller:0:8}.json"
probe_file="$work/$site-NPU$card-BS20-window-CQ-${observer:0:8}.json"
printf 'SITE=%s PHYSICAL_NPU=%s RUN_LOG=%s/run.log\n' "$site" "$card" "$job"
exec > >(tee -a "$job/run.log") 2>&1
if [[ $mode == combined ]]; then
    combined_file="$work/$site-NPU$card-BS20-tail-combined-${controller:0:8}.json"
    branch=refs/heads/test/bs20-two-request-stages-npu
    if [[ $site == B20 && $card == 0 ]]; then branch=refs/heads/test/bs20-combined-b20-npu0; fi
    run_check "$controller" combined "$combined_file" "$branch"
    echo "COMBINED_COMPLETE site=$site physical_NPU=$card groups=5"
    exit 0
fi
set +e
run_check "$controller" strict "$strict_file" refs/heads/test/bs20-two-request-stages-npu
strict_rc=$?
run_check "$observer" w3 "$probe_file" refs/heads/test/bs20-window-private-observer
probe_rc=$?
set -e
printf 'FINISHED strict_rc=%s cq_probe_rc=%s\n' "$strict_rc" "$probe_rc"
(( strict_rc == 0 && probe_rc == 0 ))
