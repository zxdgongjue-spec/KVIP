#!/usr/bin/env bash
# Recover the eight original score captures if a prepared BS16 G7 case is absent.
set -euo pipefail
work=${1:?missing input work directory}
run=${2:?missing private run directory}
data=$(dirname "$work")
root="$data/real-input-r51-g2g7.dKZUcF/trace"
round=2
complete() {
    local path=$1 round_dir=$2 rank
    for rank in {0..7}; do
        [[ -s "$path/dp$rank/series.json" && -s "$path/dp$rank/$round_dir/group007/manifest.json" &&
           -s "$path/dp$rank/$round_dir/group007/scores.npz" ]] || return 1
    done
}
if ! complete "$root" round0002; then
    if [[ ${PEER_LOCAL_ONLY:-0} == 1 ]]; then
        echo "G7 score capture unavailable locally. Set CCU_LIFETCH_INPUT to the prepared G7 input." >&2
        exit 1
    fi
    host=${PEER_TRACE_SOURCE_HOST:-a5-20}
    echo "INPUT_SOURCE=$host G7 DP0-7 round=2" >&2
    root="$run/g7-download"
    mkdir -p "$root"
    ssh -T -o ConnectTimeout=12 -o ServerAliveInterval=30 -o ServerAliveCountMax=6 -- "$host" bash -s <<'REMOTE' | tar -xf - -C "$root"
set -eu
data=/home/c00982601/CacheOS/ubmem-validation
for p in "$data/recent-index-threshold/peer-inputs"/case*-r2-g7 \
         "$data/recent-index-threshold/lifetch-real-suite"/case*-r2-g7 "$data/lifetch-real-suite"/case*-r2-g7 \
         /home/x00965276/KVIP/lifetch-real-suite/case*-r2-g7 "$data/real-input-r51-g2g7.dKZUcF/trace"; do
    rd=round0001
    [[ "$p" != */trace ]] || rd=round0002
    members=()
    for rank in {0..7}; do
        g="dp$rank/$rd/group007"
        members+=("dp$rank/series.json" "$g/manifest.json" "$g/scores.npz")
    done
    for file in "${members[@]}"; do [[ -s "$p/$file" ]] || continue 2; done
    exec tar -C "$p" -chf - "${members[@]}"
done
echo "G7 capture unavailable on the source host. Set CCU_LIFETCH_INPUT to the prepared G7 input." >&2
exit 1
REMOTE
    if complete "$root" round0001; then
        echo "$root"
        exit 0
    fi
    complete "$root" round0002 || { echo "G7 download incomplete: $root" >&2; exit 1; }
fi
# The source run logged 4-layer KV geometry. This replay uses one 656-byte layer.
"${PYTHON:-python3}" - "$root" "$run/g7-prepared" "$round" <<'PY'
import errno
import json
import os
import shutil
import sys
from pathlib import Path
from workloads import checked_path, select_series

root, output = map(Path, sys.argv[1:3])
number = int(sys.argv[3])
refs = select_series(root, 7, (number, number))
if [r.dp_rank for r in refs] != list(range(8)):
    raise ValueError("G7 needs all eight captured DP ranks")
for ref in refs:
    manifest = json.loads(ref.manifest_path.read_text())
    if manifest["geometry"]["token_bytes"] not in (656, 2624) or not manifest.get("real_inputs_saved"):
        raise ValueError(f"Unexpected G7 geometry or missing LI operands at {ref.manifest_path}")
    archive = checked_path(ref.manifest_path.parent, manifest["archive"]["file"])
    dp = f"dp{ref.dp_rank}"
    group = output / dp / "round0001/group007"
    group.mkdir(parents=True)
    try:
        os.link(archive, group / "scores.npz")
    except OSError as exc:
        if exc.errno != errno.EXDEV:
            raise
        shutil.copyfile(archive, group / "scores.npz")
    manifest["geometry"]["token_bytes"] = 656
    manifest["archive"]["file"] = "scores.npz"
    (group / "manifest.json").write_text(json.dumps(manifest))
    series = json.loads((root / dp / "series.json").read_text())
    entry = series["rounds"][number - 1]
    member, = [item for item in entry["groups"] if item["group"] == 7]
    member["manifest"] = "round0001/group007/manifest.json"
    entry.update(round_index=1, groups=[member])
    series.update(expected_rounds=1, completed_rounds=1, rounds=[entry])
    (output / dp / "series.json").write_text(json.dumps(series))
select_series(output, 7, (1, 1))
print(output)
PY
