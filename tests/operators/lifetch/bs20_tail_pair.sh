#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Capture G4 and G7 BS20 CQ clocks across ten independent states on the archived physical card.
set -eo pipefail
export BS20_TAIL_STAGES=0 BS20_TAIL_FINE=0 BS20_TAIL_INDEX=0 BS20_TAIL_STRICT=0 BS20_TAIL_COMBINED=0
groups=(4 7)
case "${2:-clocks}:$#" in
    clocks:1) export BS20_TAIL_RECOVERY=0 ;;
    recovery:2) export BS20_TAIL_RECOVERY=1 ;;
    stages:2) export BS20_TAIL_RECOVERY=1 BS20_TAIL_STAGES=1 ;;
    index:2) export BS20_TAIL_RECOVERY=1 BS20_TAIL_STAGES=1 BS20_TAIL_FINE=1 BS20_TAIL_INDEX=1 ;;
    fine:2) export BS20_TAIL_RECOVERY=1 BS20_TAIL_STAGES=1 BS20_TAIL_FINE=1 ;;
    strict:2) export BS20_TAIL_RECOVERY=1 BS20_TAIL_STAGES=1 BS20_TAIL_FINE=1 BS20_TAIL_STRICT=1 ;;
    combined:2)
        export BS20_TAIL_RECOVERY=1 BS20_TAIL_STAGES=1 BS20_TAIL_FINE=1 BS20_TAIL_STRICT=1 BS20_TAIL_COMBINED=1
        groups+=(10 17 2)
        ;;
    *) echo "Usage: bash $0 B20|B24 [recovery|stages|fine|index|strict|combined]" >&2; exit 2 ;;
esac
export BS20_TAIL_LIVE=0
unset BS20_TAIL_RECOVERY_SCOPE BS20_TAIL_PORTABLE_JOURNAL BS20_LIVE_GUARD_SOURCE BS20_LIVE_GUARD
case ${1:-} in
    B20)
        site=B20; card=7; fixed=VSzDkz; rolling=CBsBCo; natural=Na9NlR
        archive_native=ecf059b92220ef7d8282bda6c749f6cefdcc4276
        ;;
    B24)
        site=B24; card=0; fixed=32ruQa; rolling=x1RM7U; natural=Yc1TjU
        archive_native=8ab1f1f90dd3e5aaa9acb121ff8185c996da15f6
        ;;
    *) echo "Usage: bash $0 B20|B24" >&2; exit 2 ;;
esac

if [[ ${BS20_TAIL_TARGET_CARD:-$card} != "$card" ]]; then
    [[ $site == B20 && $BS20_TAIL_COMBINED == 1 && $BS20_TAIL_TARGET_CARD == 0 ]] || {
        echo "Unsupported BS20 physical NPU for this site and mode" >&2; exit 2;
    }
    card=$BS20_TAIL_TARGET_CARD
fi

here=$(cd "$(dirname "$0")" && pwd -P)
controller=$(cd "$here/../../.." && pwd -P)
work=$(cd "${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}" && pwd -P)
area="$work/peer-baseline"
sources="$work/fused-scan-sources"
controller_rev=$(git -C "$controller" rev-parse HEAD)
git -C "$controller" diff --quiet HEAD -- || { echo 'Tracked changes in diagnostic checkout' >&2; exit 1; }

check_archive() {
    local path=$1 arm=$2 group cell
    [[ -d $path && $(cd "$path" && pwd -P) == "$path" &&
        $(<"$path/native.txt") == "$archive_native" && $(<"$path/bs20_roster_arm.txt") == "$arm" &&
        $(<"$path/bs20_score_donor_phase.txt") == 2 && $(<"$path/physical_npu.txt") == "$card" &&
        $(<"$path/host.txt") == "$(uname -n)" &&
        $(<"$path/kvaf.txt") == 813f1750a50b7e6c92d5f5397f2fbc05befef6da &&
        $(<"$path/kvaf_tree.txt") == 1de18e8315137d7a0227c3ae4c82afd45b5fe743 &&
        $(<"$path/selection_oracle.txt") == captured_logical_scores && $(<"$path/candidate_blocks.txt") == 1 ]] || return 1
    if [[ -s /etc/machine-id && -s $path/machine_id.txt ]]; then
        cmp -s /etc/machine-id "$path/machine_id.txt" || return 1
    else
        cmp -s /proc/sys/kernel/random/boot_id "$path/boot_id.txt" || return 1
    fi
    for group in "${groups[@]}"; do
        cell="$path/g$group/bs20/block1/fused"
        [[ -f $cell/placement_verified && -s $cell/packed_result.json && -s $cell/thp.json &&
           -s $cell/bs20-journal.npz ]] || return 1
    done
}
fixed_root="$area/fixed-q4-four-ranks-one-block.$fixed"
rolling_root="$area/fixed-q4-four-ranks-one-block.$rolling"
natural_root="$area/fixed-q4-four-ranks-one-block.$natural"
if [[ $site == B20 && $card == 0 ]]; then
    # A prior BS20 comparison links both guarded arms and the journal's natural source.
    # The selector reads host/card evidence before any timing archive is eligible.
    reader_py=${PEER_REPLAY_PYTHON:-$area/python-da318bdb/bin/python}
    roots=$("$reader_py" -B "$here/support/bs20_card_archives.py" "$area" "$card" "$archive_native")
    if [[ -n $roots ]]; then
        mapfile -t found <<<"$roots"
        (( ${#found[@]} == 3 )) || exit 1
        fixed_root=${found[0]}; rolling_root=${found[1]}; natural_root=${found[2]}
    else
        export BS20_TAIL_LIVE=1 BS20_LIVE_GUARD=1
        export BS20_TAIL_PORTABLE_JOURNAL="$natural_root" BS20_LIVE_GUARD_SOURCE="$natural_root"
        fixed_root=; rolling_root=; natural_root=
        echo "LOCAL_PAIR site=$site physical_NPU=$card historical_guarded_pair=unavailable"
    fi
fi
if [[ $BS20_TAIL_LIVE == 0 ]]; then
    for suffix in fixed rolling natural; do
        case $suffix in
            fixed) archive=$fixed_root; arm=fixed ;;
            rolling) archive=$rolling_root; arm=rolling ;;
            natural) archive=$natural_root; arm=fixed ;;
        esac
        check_archive "$archive" "$arm" || {
            printf 'ARCHIVE_MISSING_OR_MISMATCH site=%s physical_NPU=%s kind=%s path=%s\n' "$site" "$card" "$suffix" "$archive" >&2
            exit 1
        }
    done
fi

if [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
fi
if [[ -r /usr/local/Ascend/nnal/atb/set_env.sh ]]; then source /usr/local/Ascend/nnal/atb/set_env.sh; fi
set -u
export PEER_G2_WORK="$work" PEER_PHYSICAL_NPU="$card" ASCEND_RT_VISIBLE_DEVICES="$card" PEER_LOCAL_ONLY=1
export PEER_REPLAY_PYTHON=${PEER_REPLAY_PYTHON:-$area/python-da318bdb/bin/python}
"$PEER_REPLAY_PYTHON" -B -c 'import sys; assert sys.version_info >= (3, 12); import acl, numpy, torch_npu' || {
    echo 'Set PEER_REPLAY_PYTHON to the vllm-cs Python that has torch_npu, numpy and ACL' >&2
    exit 1
}
unset KVAF_CPU_UB_DEVICE PEER_PACKED_RESUME PEER_FOUR_RANK_AUDIT PEER_FOUR_RANK_FOLLOWUP PEER_RANK_DIAG_SOURCE
unset PEER_LOCAL_WINDOW_CLOCKS PEER_FOUR_WINDOW_CARRY PEER_BS32_LI BS32_STREAM_ARM BS32_STREAM_FIXED_ROOT
unset BS20_ROSTER_ARM BS20_ROSTER_FIXED_ROOT BS20_ROSTER_PLACEMENT_ROOT BS20_SCORE_HELPERS BS20_SCORE_DONOR_PHASE
unset BS20_ROSTER_PHASE BS20_RESUMED_NATIVE

pair_root="$area/bs20-tail-packed-$site-$controller_rev"
if [[ $BS20_TAIL_RECOVERY == 1 ]]; then
    label=recovery
    if [[ $BS20_TAIL_STAGES == 1 ]]; then label=stages; fi
    if [[ $BS20_TAIL_FINE == 1 ]]; then label=fine; fi
    if [[ $BS20_TAIL_INDEX == 1 ]]; then label=index; fi
    if [[ $BS20_TAIL_STRICT == 1 ]]; then label=strict; fi
    if [[ $BS20_TAIL_COMBINED == 1 ]]; then label=combined; fi
    export BS20_TAIL_EXPERIMENT=$label
    pair_root="$area/bs20-tail-packed-$label-$site-$controller_rev"
    export BS20_TAIL_CONTROLLER_REV="$controller_rev" BS20_TAIL_SITE="$site" PEER_BS20_TAIL_MODE=both
fi
if [[ $site == B20 && $card == 0 ]]; then
    pair_root="$area/bs20-tail-packed-$label-$site-NPU$card-$controller_rev"
    # If archives arrive later, keep live and archive-backed resumable cells separate.
    if [[ $BS20_TAIL_LIVE == 1 ]]; then pair_root="$pair_root-live"; fi
fi
source "$here/support/bs20_tail_pair_loop.sh"
if [[ $BS20_TAIL_RECOVERY == 0 && ! -L $pair_root ]] &&
    bs20_tail_pair_complete "$pair_root/g4/fixed" && bs20_tail_pair_complete "$pair_root/g4/rolling" &&
    bs20_tail_pair_complete "$pair_root/g7/fixed" && bs20_tail_pair_complete "$pair_root/g7/rolling"; then
    "$PEER_REPLAY_PYTHON" -B "$here/support/publish_bs20_tail.py" --source "$pair_root"
    echo "DIAGNOSTICS_COMPLETE new_cells=0 reused_cells=4 RESULT_ROOT=$pair_root"
    exit 0
fi

mkdir -p "$sources"
timed="$sources/bs20-tail-native-$archive_native"
(
    flock 8 || exit 1
    if [[ ! -e $timed ]]; then
        repo=${PEER_KVIP_REPO:-/home/c00982601/CacheOS/vLLM-DSA/third_party/KVIP}
        git -C "$repo" rev-parse --git-dir >/dev/null 2>&1 || repo=$controller
        if ! git -C "$repo" cat-file -e "$archive_native^{commit}" 2>/dev/null; then
            if git -C "$controller" cat-file -e "$archive_native^{commit}" 2>/dev/null; then
                archive_remote=$controller
            else
                archive_remote=https://gitcode.com/CacheOS/KVIP.git
            fi
            git -C "$repo" -c http.version=HTTP/1.1 fetch -q --no-tags --depth=1 \
                "$archive_remote" "$archive_native" || exit 1
        fi
        git -C "$repo" worktree add -q --detach "$timed" "$archive_native" || exit 1
    fi
    [[ $(git -C "$timed" rev-parse HEAD) == "$archive_native" ]] && git -C "$timed" diff --quiet HEAD --
) 8>"$timed.lock" || { echo "Archived source mismatch: $timed" >&2; exit 1; }

export PEER_TIMED_SOURCE="$timed" FIXED_Q4_BATCHES=20 FIXED_Q4_GROUPS="${groups[*]}"
export PEER_PACKED_HBM_WAIT=${PEER_PACKED_HBM_WAIT:-0}
export BS20_TAIL_PAIR_ROOT="$pair_root"
export BS20_TAIL_PAIR_FIXED_ROOT="$fixed_root" BS20_TAIL_PAIR_ROLLING_ROOT="$rolling_root" BS20_TAIL_PAIR_NATURAL_ROOT="$natural_root"
exec bash "$here/large_batch_npu4.sh" --four-ranks-candidate-only
