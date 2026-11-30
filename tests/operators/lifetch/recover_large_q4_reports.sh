#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Read only the archives. No replay imports, worktree or access to a device.
set -euo pipefail
repo=${1:?repository}
rev=${2:?report revision}
site=${3:?b20 or b24}
card=${4:?physical NPU 0-7}
[[ $# == 4 && $rev =~ ^[0-9a-f]{40}$ && $card =~ ^[0-7]$ ]] || exit 2
case "$site" in
    B20|b20) site=B20 ;;
    B24|b24) site=B24 ;;
    *) echo "Use b20 or b24." >&2; exit 2 ;;
esac
work=${PEER_G2_WORK:-/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold}
[[ -d "$work/peer-baseline" ]] || { echo "Missing archive directory: $work/peer-baseline" >&2; exit 1; }
tools_dir=$(mktemp -d "$work/.large-q4-report.XXXXXX")
trap 'rm -rf -- "$tools_dir"' EXIT
support=tests/operators/lifetch/support
for name in large_batch_placement large_matrix_staged_report tail_pair_archive_check; do
    git -C "$repo" show "${rev}:$support/$name.py" > "$tools_dir/$name.py"
done
python=
for candidate in "$work/peer-baseline/python-da318bdb/bin/python" /usr/local/python3.12.13/bin/python3 python3; do
    if "$candidate" -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then python=$candidate; break; fi
done
[[ -n $python ]] || { echo "Python 3.10 or newer is required for the archive report." >&2; exit 1; }
"$python" -B - "$tools_dir" "$work" "$site" "$card" "$rev" <<'PY'
import gzip
import json
from pathlib import Path
import platform
import sys

tools, work = (Path(x).resolve() for x in sys.argv[1:3])
site, card = sys.argv[3], int(sys.argv[4])
sys.path.insert(0, str(tools))
from large_batch_placement import field
from large_matrix_staged_report import BATCHES, write_bundle
from tail_pair_archive_check import completed_archives, report

base = work / "peer-baseline"
revisions = {"930500d8b154bd14d7920ce75e9e406eaf97c88e", sys.argv[5]}
host = platform.node()


def read_id(path):
    return path.read_text().strip() if path.is_file() else ""


machine = read_id(Path("/etc/machine-id"))
boot = read_id(Path("/proc/sys/kernel/random/boot_id"))


def local(root):
    if (field(root, "host"), field(root, "site"), field(root, "physical_npu")) != (host, site, str(card)):
        return False
    return bool((machine and field(root, "machine_id") == machine)
                or (boot and field(root, "boot_id") == boot))


def rank(root):
    return (bool(boot and field(root, "boot_id") == boot), root.stat().st_mtime_ns)


def ready(root, batch):
    cell = root / f"g7/bs{batch}/block1/fused"
    return (cell / "placement_verified").is_file() and (cell / "staged_clocks.json").is_file()


def publish(source, filename):
    dest = work / filename
    source.replace(dest)
    print(f"RETURN_FILE={dest} bytes={dest.stat().st_size}")


pairs = [p for p in completed_archives(work, site, card) if local(p)]
stages = sorted((r for revision in revisions
                 for r in base.glob(f"large-q4-staged-clocks-{site}-NPU{card}-{revision}-*")
                 if local(r) and field(r, "native") == revision), key=rank, reverse=True)
complete = next((r for r in stages if all(ready(r, b) for b in BATCHES)), None)
if complete is not None:
    print(f"STAGED_ARCHIVE={complete}")
    write_bundle(complete, destination_dir=work)
else:
    if stages:
        pending = [b for b in BATCHES if not ready(stages[0], b)]
        print("STAGED_PENDING_BS=" + ",".join(map(str, pending)) +
              " 三组诊断全部完成后，重新执行同一条命令即可合包。")
    else:
        print(f"STAGED_NOT_STARTED_OR_NOT_FOUND={site}-NPU{card}")
    if not pairs:
        raise SystemExit(f"No completed local G7 tail pair for {site} NPU{card}: {base}")
    pair = max(pairs, key=rank)
    data = report(pair, export=False)
    encoded = json.dumps(data, separators=(",", ":"), allow_nan=False).encode()
    src = tools / "pair.json.gz"
    src.write_bytes(gzip.compress(encoded, mtime=0))
    if gzip.decompress(src.read_bytes()) != encoded:
        raise SystemExit("Failed to verify compressed pair report")
    publish(src, f"{site}-NPU{card}-G7-tail-pair-evidence.json.gz")
PY
