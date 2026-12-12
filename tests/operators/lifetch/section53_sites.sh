#!/usr/bin/env bash
# Resume whole fixtures and export portable, same-card results.
set -euo pipefail
repo=${1:?KVIP checkout}
rev=${2:?controller commit}
site=${3:?B16, B20-export, B24-fast, B24, B20 or B12}
case "$site" in
    B16|B20-export) archive_only=1 ;;
    B24-fast|B24|B20|B12) archive_only=0 ;;
    *) echo "Expected B16, B20-export, B24-fast, B24, B20 or B12" >&2; exit 2 ;;
esac
export PEER_G2_WORK=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
work=$PEER_G2_WORK
entry=tests/operators/lifetch
b16_boot=0ce693e6-bfac-4220-8fc8-a6673eb79e73
b20_boot=1cacc53a-d06d-4da9-a298-4c817bcb29c5
if (( ! archive_only )); then
    boot=$(</proc/sys/kernel/random/boot_id)
    if [[ $boot == "$b16_boot" ]]; then
        echo "This is the archived B16 boot. Use B16 here to export its first 42 fixtures." >&2
        exit 2
    fi
    if [[ ${site%-fast} == B24 && $boot == "$b20_boot" ]]; then
        echo "This is the archived B20 boot. Use B20-export here for fixtures 43–45." >&2
        exit 2
    fi
fi
if (( $# == 3 )); then
    mkdir -p "$work"
    job=$(mktemp -d "$work/$site-section53-card4.XXXXXX")
    git -C "$repo" archive "$rev" "$entry/support" "$entry/section53_resume.py" "$entry/section53_sites.sh" |
        tar -x -C "$job"
    worker=(bash "$job/$entry/section53_sites.sh" "$repo" "$rev" "$site" "$job")
    if (( archive_only )); then
        "${worker[@]}"
    else
        nohup "${worker[@]}" </dev/null >"$job/run.log" 2>&1 &
        printf '%s NPU4 PID=%s LOG=%s\ntail -f "%s"\n' "$site" "$!" "$job/run.log" "$job/run.log"
    fi
    exit 0
fi
job=${4:?staging directory}
py=
for candidate in "${PEER_REPLAY_PYTHON:-}" "$work/peer-baseline/python-da318bdb/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}" \
                 /usr/local/python3.12.13/bin/python3 python3.12 python3; do
    if [[ -n $candidate ]] && PYTHONPATH="$job/$entry/support${PYTHONPATH:+:$PYTHONPATH}" \
        "$candidate" -B -c 'import section53_site_export, section53_site_merge' 2>/dev/null; then
        py=$candidate
        break
    fi
done
[[ -n $py ]] || { echo 'Set PEER_REPLAY_PYTHON to a Python with NumPy' >&2; exit 1; }
first="$work/B16-NPU4-s53-01-42.json.gz"
middle="$work/B20-NPU4-s53-43-45.json.gz"
measurement=ed43259d8b1ef4e87ab3099228d81bd3bb486232
export_args=()
resume_args=()
case "$site" in
    B16)
        boot=$b16_boot
        bundle=$first
        ;;
    B20-export)
        boot=$b20_boot
        bundle=$middle
        export_args=(--three-sites)
        ;;
    B24|B24-fast)
        resume_option=--after-b20-45
        export_args=(--three-sites)
        if [[ $site == B24-fast ]]; then
            resume_args=(--fast)
            export_args+=(--fast)
        fi
        bundle="$work/B24-NPU4-s53-46-99${site#B24}.json.gz"
        ;;
    B20|B12)
        resume_option=--after-b16-42
        bundle="$work/$site-NPU4-s53-43-99.json.gz"
        ;;
esac
if (( ! archive_only )); then
    export RAGGED_HBM_WAIT_S=${RAGGED_HBM_WAIT_S:-21600}
    "$py" -B -u "$job/$entry/section53_resume.py" "$repo" 4 --start-or-resume "$resume_option" "$rev" "${resume_args[@]}"
fi
root="$work/peer-baseline/section53-q4-ten-$measurement-npu4-$boot"
if [[ $site == B20-export ]]; then
    anchor="$root/bs12-seed47-shuffled/block1/serial-native/verified.json"
    manifest="$root/section53_session.json"
    if [[ ! -e $manifest && ! -L $manifest && ! -e $anchor && ! -L $anchor ]]; then
        log="$work/B20-section53-card4.KzrXU8/run.log"
        current_boot=unknown
        if [[ -r /proc/sys/kernel/random/boot_id ]]; then
            current_boot=$(</proc/sys/kernel/random/boot_id)
        fi
        printf 'B20_ARCHIVE_NOT_VISIBLE current_boot=%s source_boot=%s\nARCHIVE=%s\n' \
            "$current_boot" "$boot" "$root" >&2
        if [[ ! -s $log ]]; then
            echo "Original B20 log also unavailable at $log. Keep the existing CHECK log on A. No NPU replay." >&2
            exit 3
        fi
        exec "$py" -B "$job/$entry/support/section53_b20_log.py" "$log" "$work/B20-NPU4-s53-43-45-log-only"
    fi
fi
"$py" -B "$job/$entry/support/section53_site_export.py" "$root" "${site%%-*}" "$bundle" "${export_args[@]}"
test -s "$bundle"
for suffix in -fast ''; do
    [[ $site == B16 || $site == B20-export || $site == "B24$suffix" ]] || continue
    remaining="$work/B24-NPU4-s53-46-99$suffix.json.gz"
    [[ -s $first && -s $middle && -s $remaining ]] || continue
    output="$work/B16-B20-B24-s53-99$suffix"
    flock "$output.merge.lock" "$py" -B "$job/$entry/support/section53_site_merge.py" \
        "$first" "$middle" "$remaining" "$output"
done
for peer in B20 B12; do
    [[ $site == B16 || $site == "$peer" ]] || continue
    last="$work/$peer-NPU4-s53-43-99.json.gz"
    [[ -s $first && -s $last ]] || continue
    output="$work/B16-$peer-s53-99"
    flock "$output.merge.lock" "$py" -B "$job/$entry/support/section53_site_merge.py" \
        "$first" "$last" "$output"
done
