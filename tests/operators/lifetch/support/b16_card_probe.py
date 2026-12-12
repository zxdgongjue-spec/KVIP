# SPDX-License-Identifier: Apache-2.0
"""Verify the visible device before build, and query HBM in the active worker."""

import sys


def verify_mapping(acl, logical_device, physical_card):
    mapper = getattr(acl.rt, "get_phy_dev_id_by_user_dev_id", None) or acl.rt.get_phy_dev_id_by_logic_dev_id
    physical, rc = mapper(logical_device)
    if rc:
        raise RuntimeError(f"ACL physical device lookup failed for logical device {logical_device}: rc={rc}")
    if physical != physical_card:
        raise RuntimeError(f"physical card mismatch: requested {physical_card}, logical {logical_device} maps to {physical}")


def check_active_card(acl, logical_device, physical_card):
    verify_mapping(acl, logical_device, physical_card)
    free, _, rc = acl.rt.get_mem_info(1)
    if rc:
        raise RuntimeError(f"HBM probe failed on physical card {physical_card}: rc={rc}")
    print(f"ACTIVE_NPU={physical_card} logical_device={logical_device} free_GiB={free / 2**30:.2f}", flush=True)


if __name__ == "__main__":
    import acl

    card = int(sys.argv[1])
    print("CARD_PROBE step=init", flush=True)
    rc = acl.init()
    if rc:
        raise RuntimeError(f"acl.init failed: rc={rc}")
    try:
        print("CARD_PROBE step=map", flush=True)
        verify_mapping(acl, 0, card)
    finally:
        print("CARD_PROBE step=finalize", flush=True)
        rc = acl.finalize()
        if rc:
            raise RuntimeError(f"acl.finalize failed: rc={rc}")
    print(f"PHYSICAL_NPU={card} logical_device=0", flush=True)
