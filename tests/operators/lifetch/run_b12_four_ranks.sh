#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Replay the existing four-window fusion on one B12 card with local trace inputs.
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
repo=$(cd "$here/../../.." && pwd -P)
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
native=d0fc5963881bd38fa97eff0f6ef40c757a6e8713
case ${1:-auto}:$# in
    auto:0|auto:1|[0-7]:1) selection=${1:-auto} ;;
    *) echo "Usage: bash $0 [auto|0-7]" >&2; exit 2 ;;
esac
git -C "$repo" diff --quiet HEAD -- || { echo 'Tracked changes in the B12 launcher checkout' >&2; exit 1; }
[[ $(git -C "$repo" rev-parse HEAD:csrc) == 278316def8bd45af4e25967cb509f8786aab78ef &&
   $(git -C "$repo" rev-parse HEAD:python) == 6cdf36b6f134a7a9bd97765cac596eb37602f0fe &&
   $(git -C "$repo" rev-parse HEAD:scripts) == f14a3e3b0ee82cfb02441c12235bd2c8640092ab &&
   $(git -C "$repo" rev-parse HEAD:tests/operators/lifetch/support/large_two_cold_native) == d1817091a110967853cd52f67aed6c530736b618 ]] ||
    { echo "Device implementation differs from the original four-window source $native" >&2; exit 1; }
mkdir -p "$work"
work=$(cd "$work" && pwd -P)
export PEER_G2_WORK="$work" PEER_LOCAL_ONLY=1
export PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1
source "$here/support/peer_cann_env.sh"

if [[ -n ${PEER_REPLAY_PYTHON:-} ]]; then
    interpreters=("$PEER_REPLAY_PYTHON")
else
    interpreters=("$work/peer-baseline/python-da318bdb/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
                  "${PYTHON:-}" python3 python3.12 python3.11 /usr/local/python3.12.13/bin/python3
                  /usr/local/python3.11.10/bin/python3)
fi
python=
for candidate in "${interpreters[@]}"; do
    [[ -n $candidate ]] && candidate=$(type -P -- "$candidate") && [[ -x $candidate ]] || continue
    if "$candidate" -B -c 'import sys; assert sys.version_info >= (3, 11); import acl, numpy, torch, torch_npu' 2>/dev/null; then
        python=$candidate
        break
    fi
done
[[ -n $python ]] || {
    echo 'Missing B12 Python >=3.11 with acl, numpy, torch and torch_npu. Set PEER_REPLAY_PYTHON to the serving interpreter.' >&2
    exit 1
}
export PEER_REPLAY_PYTHON="$python" PYTHON="$python"
printf 'REPLAY_PYTHON=%s\n' "$python"

cards=(4 3 0 7 1 2 5 6)
if [[ -n ${ASCEND_RT_VISIBLE_DEVICES:-} ]]; then
    [[ $ASCEND_RT_VISIBLE_DEVICES =~ ^[0-7](,[0-7])*$ ]] ||
        { echo "Unsupported ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES" >&2; exit 2; }
    IFS=, read -ra cards <<<"$ASCEND_RT_VISIBLE_DEVICES"
fi
if [[ -n ${PEER_PHYSICAL_NPU:-} ]]; then
    [[ $PEER_PHYSICAL_NPU =~ ^[0-7]$ && " ${cards[*]} " == *" $PEER_PHYSICAL_NPU "* ]] ||
        { echo 'PEER_PHYSICAL_NPU conflicts with visible cards' >&2; exit 2; }
    cards=("$PEER_PHYSICAL_NPU")
fi
if [[ $selection != auto ]]; then
    [[ " ${cards[*]} " == *" $selection "* ]] ||
        { echo "Requested physical NPU$selection is outside the supplied device mask" >&2; exit 2; }
    cards=("$selection")
fi

sources="$work/fused-scan-sources"
mkdir -p "$sources"
boot_id=$(</proc/sys/kernel/random/boot_id)
card=
for candidate in "${cards[@]}"; do
    lock="$sources/largebs-$boot_id-npu$candidate.lock"
    if ! flock -n "$lock" true; then
        echo "CARD_BUSY physical_NPU=$candidate" >&2
        continue
    fi
    if ASCEND_RT_VISIBLE_DEVICES="$candidate" PEER_PHYSICAL_NPU="$candidate" \
        "$python" -B "$here/support/packed_hbm.py" --batch 32; then
        card=$candidate
        break
    fi
done
[[ -n $card ]] || { echo 'No permitted B12 card passed ACL mapping and the 32 GiB free HBM check.' >&2; exit 1; }
export PEER_PHYSICAL_NPU="$card" ASCEND_RT_VISIBLE_DEVICES="$card"

unset PEER_TIMED_SOURCE PEER_PACKED_RESUME PEER_FOUR_RANK_FOLLOWUP PEER_FOUR_RANK_AUDIT PEER_RANK_DIAG_SOURCE
unset PEER_LOCAL_WINDOW_CLOCKS PEER_FOUR_WINDOW_CARRY PEER_BS32_LI BS32_STREAM_ARM BS32_STREAM_FIXED_ROOT
unset BS20_ROSTER_ARM BS20_ROSTER_FIXED_ROOT BS20_ROSTER_PLACEMENT_ROOT BS20_SCORE_HELPERS BS20_SCORE_DONOR_PHASE
unset BS20_ROSTER_PHASE BS20_RESUMED_NATIVE KVAF_CPU_UB_DEVICE
unset PEER_RANKED_INPUT PEER_RANKED_HASH_FILE
export PEER_PORTABLE_FOUR_RANKS=1
export FIXED_Q4_BATCHES='24 28 32' FIXED_Q4_GROUPS='10 4 17 7 2'
printf 'B12_READY physical_NPU=%s device_revision=%s controller_revision=%s\n' \
    "$card" "$native" "$(git -C "$repo" rev-parse HEAD)"
exec bash "$here/large_batch_npu4.sh" --four-ranks-candidate-only
