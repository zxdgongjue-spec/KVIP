# SPDX-License-Identifier: Apache-2.0
"""Run the section 5.3 matrix with same-card checkpoints and HBM recovery."""
from collections import deque
import argparse
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile

MEASUREMENT = 'ed43259d8b1ef4e87ab3099228d81bd3bb486232'
LAUNCHER = 'tests/operators/lifetch/ragged_q4_bench.sh'
FLOOR_GIB = 85
DEFAULT_WORK = '/home/c00982601/CacheOS/ubmem-validation/recent-index-threshold'
POSTCHECK = re.compile(
    r'RuntimeError: (bs\d+-seed\d+-\w+) (serial|fused|clocks): HBM outside measurement guard '
    r'before/after=\((\d+), (\d+)\)/\((\d+), (\d+)\); replay this arm on an idle card')


def rejected_hbm(lines, status, log):
    """Retry only the pinned reader's terminal post-measurement low-free exception."""
    if status != 1 or len(lines) != 2 or lines[-1] != f'FAILED rc=1 LOG={log}':
        return False
    match = POSTCHECK.fullmatch(lines[0])
    if match is None:
        return False
    before, total, after, total_after = map(int, match.groups()[2:])
    return total_after == total and 0 <= after < FLOOR_GIB * (1 << 30) <= before <= total


def run(repo, root, card, boot, *, start_or_resume=False, after_b16_42=None, after_b20_45=None, fast=False):
    if after_b16_42 is not None and after_b20_45 is not None:
        raise ValueError('Select one continuation range')
    if fast and after_b20_45 is None:
        raise ValueError('--fast requires --after-b20-45')
    controller, mode, log = MEASUREMENT, 's53-full', root / 'run.log'
    if after_b16_42 is not None or after_b20_45 is not None:
        if after_b20_45 is not None:
            controller, mode, first = after_b20_45, 's53-after-45', 46
        else:
            controller, mode, first = after_b16_42, 's53-remaining', 43
        if card != 4 or not re.fullmatch(r'[0-9a-f]{40}', controller):
            raise ValueError(f'Fixtures {first}–99 require physical NPU4 and a full controller commit SHA')
        suffix = '-fast' if fast else ''
        mode += suffix
        log = root / f's53-{first}-99{suffix}-run.log'
    manifest = root / 'section53_session.json'
    if manifest.exists():
        session = json.loads(manifest.read_text())
        if (session['boot_id'], session['physical_npu'], session['test_sha'], session['hbm_min_free_gib']) != (
                boot, card, MEASUREMENT, FLOOR_GIB):
            raise ValueError(f'Original same-card section 5.3 session does not match: {root}')
        print(f'RESUME_ROOT={root}', flush=True)
    elif start_or_resume:
        print(f'START_ROOT={root}', flush=True)
    else:
        sys.exit(f'No prior section 5.3 measurement on this card and boot: {root}')
    env = dict(os.environ, PEER_G2_WORK=str(root.parent.parent), RAGGED_MIN_FREE_GIB=str(FLOOR_GIB))
    env.setdefault('RAGGED_HBM_WAIT_S', '21600')
    with tempfile.TemporaryFile() as script:
        subprocess.run(['git', '-C', str(repo), 'show', f'{controller}:{LAUNCHER}'], stdout=script, check=True)
        while True:
            script.seek(0)
            trailer = deque(maxlen=2)
            # A separate process group lets a stop request reach this replay's shell and
            # controller only. The pinned controller takes care of its KVAF and worker children.
            with subprocess.Popen(['bash', '-s', '--', str(repo), controller, str(card), mode],
                                  stdin=script, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                                  start_new_session=True, universal_newlines=True) as proc:
                def stop(signum, frame):
                    try:
                        os.killpg(proc.pid, signum)
                    except ProcessLookupError:
                        pass
                    raise SystemExit(128 + signum)
                old_handlers = {s: signal.signal(s, stop) for s in (signal.SIGINT, signal.SIGTERM)}
                try:
                    for line in proc.stdout:
                        print(line, end='', flush=True)
                        if line.strip():
                            trailer.append(line.strip())
                    status = proc.wait()
                finally:
                    for s, previous in old_handlers.items():
                        signal.signal(s, previous)
            if not rejected_hbm(trailer, status, log):
                return status if status >= 0 else 128 - status
            print('RETRY_HBM rejected_current_graph=1 reuse_verified=1 '
                  f'physical_NPU={card} required_GiB={FLOOR_GIB}', flush=True)
            # The existing reader checks every verified.json and waits for admission at the
            # interrupted arm. That arm replaces its unverified worker.json before replay.


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('repo', type=Path)
    parser.add_argument('card', type=int, choices=range(8))
    parser.add_argument('--start-or-resume', action='store_true',
                        help='Start the requested matrix if this card has no session on the current boot')
    continuation = parser.add_mutually_exclusive_group()
    continuation.add_argument('--after-b16-42', metavar='CONTROLLER_SHA',
                              help='Run full-matrix inputs 43–99 on NPU4 with the original measurement revision')
    continuation.add_argument('--after-b20-45', metavar='CONTROLLER_SHA',
                              help='Run full-matrix inputs 46–99 on NPU4 with the original measurement revision')
    parser.add_argument('--fast', action='store_true', help='Measure the reduced policy set for inputs 46–99')
    args = parser.parse_args()
    work = Path(os.environ.get('PEER_G2_WORK', DEFAULT_WORK)).resolve()
    boot = Path('/proc/sys/kernel/random/boot_id').read_text().strip()
    folder = work / 'peer-baseline' / f'section53-q4-ten-{MEASUREMENT}-npu{args.card}-{boot}'
    sys.exit(run(args.repo.resolve(), folder, args.card, boot, start_or_resume=args.start_or_resume,
                 after_b16_42=args.after_b16_42, after_b20_45=args.after_b20_45, fast=args.fast))
