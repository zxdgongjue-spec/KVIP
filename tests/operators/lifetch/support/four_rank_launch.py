# SPDX-License-Identifier: Apache-2.0
"""Launch one isolated four-rank arm and retain its device transcript."""
from pathlib import Path
import subprocess
import sys


HERE = Path(__file__).resolve().parents[1]
DEFAULT_WORK = "/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold"


def run_four_ranks(env, label):
    print(f"\nBEGIN {label}", flush=True)
    roots = []
    with subprocess.Popen(["bash", str(HERE/"large_batch_npu4.sh"), "--four-ranks-candidate-only"],
                          env=dict(env, PEER_REPLAY_PYTHON=sys.executable),
                          stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            if line.startswith("RESULT_ROOT="):
                roots.append(Path(line.removeprefix("RESULT_ROOT=").strip()))
        if proc.wait():
            raise SystemExit(f"{label} failed (exit {proc.returncode}); see the worker log above")
    if len(roots) != 1 or not (roots[0]/"packed_summary.json").is_file():
        raise ValueError(f"Incomplete replay for {label}: {roots}")
    return roots[0]
