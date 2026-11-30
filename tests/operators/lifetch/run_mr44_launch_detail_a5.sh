#!/usr/bin/env bash
# SPDX-License-Identifier: Apache-2.0
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
python=${KVIP_PYTHON:-/usr/local/python3.12.13/bin/python3}
if [[ -z ${KVIP_PYTHON:-} && ! -x "$python" ]]; then
    python=python3
fi
exec "$python" -B "$here/support/run_mr44_launch_detail_a5.py" "$@"
