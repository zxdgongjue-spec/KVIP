# SPDX-License-Identifier: Apache-2.0
"""HBM admission for a whole packed replay, never inside a timed invocation."""
import argparse
import os
from pathlib import Path
import subprocess
import sys
import time


GIB = 1 << 30
CARDS = tuple(str(card) for card in range(8))
# Admission budgets, not measured peaks: independent states, reset snapshot,
# transport and graph/profiler pools must coexist on this card.
REQUIRED = {20: 24 * GIB, 24: 32 * GIB, 28: 32 * GIB, 32: 32 * GIB}


def allowed_cards(requested, env):
    visible = env.get("ASCEND_RT_VISIBLE_DEVICES")
    pinned = env.get("PEER_PHYSICAL_NPU")
    cards = requested or ([pinned] if pinned else visible.split(",") if visible else ["4"])
    if (len(set(cards)) != len(cards) or any(c not in CARDS for c in cards)
            or visible and not set(cards) <= set(visible.split(","))
            or pinned and cards != [pinned]):
        raise ValueError(f"Invalid permitted cards {cards}; visible={visible!r} pinned={pinned!r}")
    return cards


def read_hbm(rt, card):
    # CANN's old GetPhyDevIdByLogicDevId name is misleading. Both APIs
    # take the user index selected by set_device, which is 0 under this mask.
    map_physical = getattr(rt, "get_phy_dev_id_by_user_dev_id", None)
    if map_physical is None:
        map_physical = rt.get_phy_dev_id_by_logic_dev_id
    physical, rc = map_physical(0)
    if rc:
        raise RuntimeError(f"Cannot map visible index 0 to a physical device (ACL {rc}); expected NPU{card}")
    if physical != int(card):
        raise RuntimeError(f"NPU mapping mismatch: visible index 0 -> physical NPU{physical}; "
                           f"expected physical NPU{card}. Check devices mounted in vllm-cs.")
    rc = rt.set_device(0)
    if rc:
        raise RuntimeError(f"Cannot select physical NPU{card} (ACL {rc})")
    free, total, rc = rt.get_mem_info(1)  # ACL_HBM_MEM
    if rc:
        raise RuntimeError(f"acl.rt.get_mem_info(ACL_HBM_MEM) failed: {rc}")
    return free, total


def probe(card):
    # A fresh process maps just this physical card to logical 0 and releases
    # its context before the real worker. Never reset a shared physical card.
    cmd = ["bash", "-ec", """
if [[ -r /usr/local/Ascend/ascend-toolkit/set_env.sh ]]; then
    source /usr/local/Ascend/ascend-toolkit/set_env.sh
else
    source /usr/local/Ascend/cann-9.2.0/set_env.sh
fi
exec "$@"
""", "probe", sys.executable, "-B", str(Path(__file__).resolve()), "--probe"]
    result = subprocess.run(cmd, env=dict(os.environ, ASCEND_RT_VISIBLE_DEVICES=card, PEER_PHYSICAL_NPU=card),
                            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, timeout=60)
    receipts = [line.split() for line in result.stdout.splitlines() if line.startswith("HBM_BYTES ")]
    if result.returncode or len(receipts) != 1 or len(receipts[0]) != 3:
        raise RuntimeError(f"Could not read HBM on physical NPU{card} (rc={result.returncode}):\n{result.stdout}")
    free, total = map(int, receipts[0][1:])
    if not 0 <= free <= total or total <= 0:
        raise ValueError(f"Invalid HBM receipt on physical NPU{card}: {free}/{total}")
    return free, total


def admit(cards, batch, wait):
    if wait < 0:
        raise ValueError("HBM wait must be nonnegative")
    required = REQUIRED[batch]
    deadline = time.monotonic() + wait
    while True:
        readings, errors = [], []
        for card in cards:
            try:
                free, total = probe(card)
            except (RuntimeError, subprocess.TimeoutExpired) as error:
                print(f"HBM_PROBE_FAILED physical_NPU={card}: {error}", file=sys.stderr, flush=True)
                errors.append(card)
                continue
            print(f"HBM_CHECK physical_NPU={card} free_GiB={free/GIB:.2f} total_GiB={total/GIB:.2f} "
                  f"required_GiB={required/GIB:.0f} batch={batch}", flush=True)
            if free >= required:
                return card
            readings.append(f"NPU{card}={free/GIB:.2f} GiB")
        if not readings:
            raise SystemExit(f"No valid HBM receipt from the permitted cards {errors}; replay not started.")
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            raise SystemExit(f"HBM_NOT_READY: {', '.join(readings)}; need {required/GIB:.0f} GiB free "
                             "for this ten-state replay. Wait or use another permitted card/server.")
        time.sleep(min(30, remaining))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--probe", action="store_true")
    cli.add_argument("--batch", type=int, choices=REQUIRED)
    cli.add_argument("--wait", type=int, default=0)
    args = cli.parse_args()
    if args.probe:
        import acl
        card = os.environ["PEER_PHYSICAL_NPU"]
        if os.environ["ASCEND_RT_VISIBLE_DEVICES"] != card:
            raise ValueError("HBM probe and selected physical card differ")
        status = acl.init()
        if status:
            raise RuntimeError(f"acl.init failed: {status}")
        free, total = read_hbm(acl.rt, card)
        status = acl.finalize()
        if status:
            raise RuntimeError(f"acl.finalize failed: {status}")
        print(f"HBM_BYTES {free} {total}")
    else:
        if args.batch is None:
            cli.error("--batch is required for admission")
        admit(allowed_cards(None, os.environ), args.batch, args.wait)
