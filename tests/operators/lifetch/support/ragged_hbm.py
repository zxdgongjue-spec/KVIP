# SPDX-License-Identifier: Apache-2.0
"""Read target-card HBM in a disposable process before starting a real replay."""
import ctypes
import os
import subprocess
import sys
import time

GIB = 1 << 30
# For BS6/16/32 the fused ten-call tensors alone occupy roughly 1.2/3.2/6.3
# GiB on these fixtures. Leave working room for CANN, graph pools, allocation
# rounding and direct GET leases, including profiler/diagnostic replays. These
# are admission thresholds for these specific fixtures, not measured peaks.
MIN_FREE_GIB = {6: 8, 16: 12, 32: 16}


class HBMProbeTimeout(TimeoutError):
    """The isolated ACL process did not exit in time, so there is no valid receipt."""


def _physical(lib, name, device):
    fn = getattr(lib, name)
    fn.argtypes = [ctypes.c_int32, ctypes.POINTER(ctypes.c_int32)]
    fn.restype = ctypes.c_int
    target = ctypes.c_int32(-1)
    rc = fn(device, ctypes.byref(target))
    if rc:
        raise RuntimeError(f'{name}({device}) failed rc={rc}')
    return target.value


def _read_device(card, device):
    import acl

    rc = acl.init()
    if rc:
        raise RuntimeError(f'acl.init() failed rc={rc}')
    try:
        lib = ctypes.CDLL('libascendcl.so')
        kvaf_card = _physical(lib, 'aclrtGetPhyDevIdByLogicDevId', device)
        if hasattr(lib, 'aclrtGetPhyDevIdByUserDevId'):
            user_card = _physical(lib, 'aclrtGetPhyDevIdByUserDevId', device)
        elif not os.environ.get('ASCEND_RT_VISIBLE_DEVICES'):
            user_card = kvaf_card
        else:
            raise RuntimeError('Cannot confirm the user-device physical ID under restricted visibility')
        if kvaf_card != card or user_card != card:
            raise RuntimeError(f'NPU mapping changed: index={device} user={user_card} kvaf={kvaf_card} expected={card}')
        rc = acl.rt.set_device(device)
        if rc:
            raise RuntimeError(f'acl.rt.set_device({device}) failed rc={rc}')
        free, total, rc = acl.rt.get_mem_info(1)  # ACL_HBM_MEM
        if rc or not 0 <= free <= total or total <= 0:
            raise RuntimeError(f'acl.rt.get_mem_info(1) failed free={free} total={total} rc={rc}')
        print(f'RAGGED_HBM_BYTES {card} {free} {total}', flush=True)
    finally:
        acl.finalize()


def _probe(card, device):
    # Other stdout/stderr (e.g., device runtime diagnostics) must not be
    # mistaken for a valid memory receipt.
    try:
        cp = subprocess.run([sys.executable, '-B', __file__, str(card), str(device)], text=True,
                            capture_output=True, timeout=30)
    except subprocess.TimeoutExpired as exc:
        # Even a printed memory reading is unusable until the probe exits.
        raise HBMProbeTimeout(f'physical_NPU={card} device={device} timeout_s={exc.timeout}') from exc
    receipts = [line.split() for line in cp.stdout.splitlines() if line.startswith('RAGGED_HBM_BYTES ')]
    if (cp.returncode or len(receipts) != 1 or len(receipts[0]) != 4 or
            receipts[0][1] != str(card)):
        detail = (cp.stdout + cp.stderr).strip()[-1800:]
        raise RuntimeError(f'HBM probe failed for physical NPU{card} index={device} rc={cp.returncode}: {detail}')
    free, total = map(int, receipts[0][2:])
    if not 0 <= free <= total or total <= 0:
        raise ValueError('Invalid physical HBM receipt')
    return free, total


def before_attempt(*, card, device, batch, arm):
    """Wait for working room on the same card. The probe exits before timing."""
    # Intermediate cohorts inherit the admission threshold of the next larger batch.
    bucket = next((size for size in sorted(MIN_FREE_GIB) if 0 < batch <= size), None)
    if bucket is None:
        raise ValueError(f'Unsupported replay BS={batch}')
    floor_gib = int(os.environ.get('RAGGED_MIN_FREE_GIB', '0'))
    if floor_gib < 0:
        raise ValueError('RAGGED_MIN_FREE_GIB must be nonnegative')
    required = max(floor_gib, MIN_FREE_GIB[bucket]) * GIB
    wait = int(os.environ.get('RAGGED_HBM_WAIT_S', '300'))
    if wait < 0:
        raise ValueError('RAGGED_HBM_WAIT_S must be a nonnegative number of seconds')
    deadline = time.monotonic() + wait
    while True:
        try:
            free, total = _probe(card, device)
        except HBMProbeTimeout as exc:
            left = deadline - time.monotonic()
            if left > 0:
                print(f'RETRY_HBM_PROBE phase=before {exc} BS={batch} arm={arm} remaining_s={left:.0f}', flush=True)
                time.sleep(min(10, left))
                if time.monotonic() < deadline:
                    continue
            raise RuntimeError(f'HBM probe wait exhausted before worker start: {exc} BS={batch} arm={arm}') from exc
        info = (f'physical_NPU={card} BS={batch} arm={arm} free_GiB={free/GIB:.2f} '
                f'total_GiB={total/GIB:.2f} required_GiB={required // GIB}')
        if free >= required:
            print('HBM_READY ' + info, flush=True)
            return free, total
        left = deadline - time.monotonic()
        if left <= 0 or total < required:
            raise RuntimeError(f'HBM unavailable before worker start: {info}. '
                               'Resume on the same card when memory is available.')
        print(f'WAITING_FOR_HBM {info} remaining_s={left:.0f}', flush=True)
        time.sleep(min(10, left))


if __name__ == '__main__':
    _read_device(int(sys.argv[1]), int(sys.argv[2]))
