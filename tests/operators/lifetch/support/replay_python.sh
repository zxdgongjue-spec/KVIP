# SPDX-License-Identifier: Apache-2.0
# Use the host's serving Python after the CANN environment has been sourced.
select_replay_python() {
    local work=$1 candidate py
    local -a candidates
    if [[ -n ${PEER_REPLAY_PYTHON:-} ]]; then
        candidates=("$PEER_REPLAY_PYTHON")
    else
        candidates=("$work/peer-baseline/python-da318bdb/bin/python" "${VIRTUAL_ENV:+$VIRTUAL_ENV/bin/python}"
                    "${PYTHON:-}" python3 python3.12 python /usr/local/python3.12.13/bin/python3)
    fi
    for candidate in "${candidates[@]}"; do
        [[ -n $candidate ]] && py=$(type -P -- "$candidate") && [[ -x $py ]] || continue
        echo "Checking replay interpreter: $py" >&2
        if "$py" -B -c '
import sys
if sys.version_info < (3, 12):
    sys.exit(f"Requires Python >=3.12; found {sys.version.split()[0]}")
import torch, torch_npu, numpy, acl
print(f"REPLAY_PYTHON={sys.executable} ({sys.version.split()[0]})", flush=True)
' >&2; then
            printf '%s\n' "$py"
            return
        fi
    done
    echo "No usable replay Python (>=3.12 with torch, torch_npu, numpy and acl). Set PEER_REPLAY_PYTHON to the serving interpreter." >&2
    return 1
}
