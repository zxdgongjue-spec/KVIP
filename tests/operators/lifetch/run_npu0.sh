#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -eo pipefail
here=$(cd "$(dirname "$0")" && pwd -P)
replay_card=${PEER_REPLAY_PHYSICAL_NPU:-0}
case $replay_card in
    0|7) ;;
    *) echo "PEER_REPLAY_PHYSICAL_NPU must be 0 or 7" >&2; exit 2 ;;
esac
args=(--cards "$replay_card" --wait-seconds 600)
usage() {
    echo "Usage: bash $0 [20 [score-helpers [donor-0|donor-1|donor-2|donor-3] [comparison.json]]|32]" >&2
    exit 2
}
case ${1:-20} in
    20) entry=bs20_cold_roster.py ;;
    32) entry=bs32_stream_rank.py; args+=(--guarded) ;;
    *) usage ;;
esac
if (( $# > 1 )); then
    [[ $1 == 20 && $2 == score-helpers ]] || usage
    args+=(--score-helpers --guarded)
    shift 2
    case ${1:-} in
        donor-[0-3]) args+=(--donor-phase "${1#donor-}"); shift ;;
        donor-*) usage ;;
    esac
    (( $# <= 1 )) || usage
    if (( $# == 1 )); then args+=(--resume-guard "$1"); fi
fi

if [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
elif [[ -r /usr/local/Ascend/cann-9.2.0/set_env.sh ]]; then
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
else
    echo "CANN set_env.sh not found in this container; replay not started" >&2; exit 1
fi
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
set -u
export PEER_PHYSICAL_NPU="$replay_card" ASCEND_RT_VISIBLE_DEVICES="$replay_card"
unset KVAF_CPU_UB_DEVICE
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
source "$here/support/replay_python.sh"
py=$(select_replay_python "$work")
exec "$py" -u -B "$here/$entry" "${args[@]}"
