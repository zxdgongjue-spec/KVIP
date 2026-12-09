#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
# Fetch on the A5 host and execute using its existing offline container.
set -euo pipefail

usage() {
    cat <<'EOF'
Usage: bash run_wave_stagger_host.sh --machine 12|20 --revision SHA [--sync-only] [-- RUNNER_ARGS]

The host fetches a pinned MR commit into a dedicated shared checkout.
--sync-only leaves the checkout ready without using Docker.
Runner arguments after -- are passed through unchanged.

KVIP_WAVE_REVISION       full MR commit if --revision is omitted
KVIP_A5_MACHINE          12 or 20 if --machine is omitted
KVIP_A5_ROOT             host shared root, default /home/w00568585/li-aligned-a5
KVIP_WAVE_REPO           host shared checkout, default KVIP-wave-stagger under the root
KVIP_A5_CONTAINER        existing runner container, default selected by --machine
KVIP_A5_CONTAINER_ROOT   container-side shared root, default same as KVIP_A5_ROOT
KVIP_WAVE_CONTAINER_REPO container-side checkout if the bind mount uses a different path
KVIP_A5_DEVICE           container-visible device ordinal, default 0
EOF
}

die() {
    printf '%s\n' "$*" >&2
    exit 1
}

machine=${KVIP_A5_MACHINE:-}
revision=${KVIP_WAVE_REVISION:-}
sync_only=0
while (( $# )); do
    case "$1" in
        --machine)
            [[ $# -ge 2 ]] || die '--machine requires 12 or 20'
            machine=$2
            shift 2
            ;;
        --revision)
            [[ $# -ge 2 ]] || die '--revision requires a full commit SHA'
            revision=$2
            shift 2
            ;;
        --sync-only) sync_only=1; shift ;;
        --help|-h) usage; exit 0 ;;
        --) shift; break ;;
        *) die "Unexpected host option: $1. Pass runner options after --." ;;
    esac
done

case "$machine" in
    12) default_container=kvaf_vllm_ascend ;;
    20) default_container=lifetch-aligned-a5 ;;
    *) die 'Pass --machine 12 or --machine 20.' ;;
esac
[[ $revision =~ ^[0-9a-f]{40}$ ]] || die 'Pass --revision with the full MR commit SHA.'
command -v git >/dev/null || die 'Git is required on the A5 host.'
if (( sync_only )); then
    [[ $# -eq 0 ]] || die '--sync-only does not accept runner arguments.'
else
    command -v docker >/dev/null || die 'Run this script on the A5 host, where Docker is available.'
fi

root=${KVIP_A5_ROOT:-/home/w00568585/li-aligned-a5}
[[ -d "$root" ]] || die "Shared host root does not exist: $root"
root=$(cd -- "$root" && pwd -P)
repo=${KVIP_WAVE_REPO:-$root/KVIP-wave-stagger}
container=${KVIP_A5_CONTAINER:-$default_container}
device=${KVIP_A5_DEVICE:-0}
[[ $device =~ ^[0-9]+$ ]] || die 'KVIP_A5_DEVICE must be a container-visible numeric ordinal.'

origin=https://gitcode.com/CacheOS/KVIP.git
branch=codex/lifetchv2-wave-stagger-a5
archive_base=4f2624d87b174312e00cb8306eb0a09da1f9ddeb
entry=tests/operators/lifetch/wave_stagger/run_a5.sh
mkdir -p -- "$repo"
repo=$(cd -- "$repo" && pwd -P)
if [[ ! -e "$repo/.git" ]]; then
    [[ -z $(find "$repo" -mindepth 1 -maxdepth 1 -print -quit) ]] ||
        die "Use an empty dedicated checkout directory: $repo"
    git -C "$repo" init --quiet
    git -C "$repo" remote add origin "$origin"
fi
[[ $(git -C "$repo" rev-parse --show-toplevel) == "$repo" ]] || die "Unexpected Git checkout root: $repo"
[[ $(git -C "$repo" config --local --get remote.origin.url) == "$origin" ]] || die "Unexpected Git origin: $repo"
[[ -z $(git -C "$repo" status --porcelain) ]] || die "Shared checkout has local changes: $repo"

printf 'SYNC repo=%s branch=%s revision=%s\n' "$repo" "$branch" "$revision"
if [[ $(git -C "$repo" rev-parse --is-shallow-repository) == true ]]; then
    git -C "$repo" fetch --unshallow --no-tags origin "refs/heads/$branch"
else
    git -C "$repo" fetch --no-tags origin "refs/heads/$branch"
fi
git -C "$repo" merge-base --is-ancestor "$revision" FETCH_HEAD ||
    die "Pinned revision is not in $branch: $revision"
if ! git -C "$repo" cat-file -e "${archive_base}^{commit}" 2>/dev/null; then
    git -C "$repo" fetch --no-tags origin "$archive_base"
fi
git -C "$repo" cat-file -e "${archive_base}^{commit}" ||
    die "The archived experiment base is missing: $archive_base"
git -C "$repo" -c advice.detachedHead=false switch --detach "$revision"
[[ $(git -C "$repo" rev-parse HEAD) == "$revision" && -r "$repo/$entry" ]] ||
    die "Pinned checkout or container entry is missing: $repo"
printf 'SYNC_COMPLETE repo=%s revision=%s\n' "$repo" "$revision"
if (( sync_only )); then exit 0; fi

container_root=${KVIP_A5_CONTAINER_ROOT:-$root}
container_repo=${KVIP_WAVE_CONTAINER_REPO:-$repo}
if [[ -z ${KVIP_WAVE_CONTAINER_REPO:-} && "$repo" == "$root/"* ]]; then
    container_repo="$container_root/${repo#"$root/"}"
fi
state=$(docker inspect -f '{{.State.Status}}' "$container") || die "Docker container not found: $container"
[[ $state == running ]] || die "The existing container $container must be running, current state: $state"
if ! docker exec "$container" test -r "$container_repo/$entry"; then
    docker inspect -f '{{range .Mounts}}{{println .Source "->" .Destination}}{{end}}' "$container"
    die "Container cannot read $container_repo/$entry. Set KVIP_WAVE_CONTAINER_REPO to the mounted path."
fi
container_head=$(docker exec "$container" git -C "$container_repo" rev-parse HEAD)
[[ $container_head == "$revision" ]] || die "Container checkout revision differs: $container_head"
docker exec "$container" git -C "$container_repo" cat-file -e "${archive_base}^{commit}" ||
    die "Container checkout lacks experiment base $archive_base"

docker_env=(
    -e "KVIP_A5_ROOT=$container_root"
    -e "KVIP_EXPECTED_HEAD=$revision"
    -e "KVIP_A5_DEVICE=$device"
    -e "KVIP_A5_RESULTS=${KVIP_A5_RESULTS:-$container_root/results}"
    -e "KVIP_KVAF_ROOT=${KVIP_KVAF_ROOT:-$container_root/KVAF-unified-813f1750}"
    -e "KVIP_PYTHON=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}"
)
for key in KVIP_LIDU_ROOT KVAF_SERVER KVIP_KVAF_UB_DEVICE KVIP_KVAF_CPU_LIST \
           KVIP_WAVE_ITERATIONS KVIP_WAVE_TIMEOUT_SECONDS KVIP_A5_TRACE_TICKS_PER_US; do
    if [[ -n ${!key-} ]]; then docker_env+=(-e "$key=${!key}"); fi
done
printf 'RUN_A5 machine=%s container=%s device=%s revision=%s\n' "$machine" "$container" "$device" "$revision"
exec docker exec "${docker_env[@]}" "$container" bash "$container_repo/$entry" "$@"
