# SPDX-License-Identifier: Apache-2.0
"""Freeze whole fixtures on two cards, preserving the order of the original matrix."""
import fcntl
import json
from pathlib import Path
import re

from reporting import atomic_json
from section53_inputs import fixtures, POLICIES


def _receipt_count(directory, key, card, revision, boot):
    """Use checkpoint identities solely for assignment. The runner verifies its own receipts."""
    bs, seed, mix = key
    case = f'bs{bs}-seed{seed}-{mix}'
    verified = 0
    for path in (directory / case).glob('block[12]/*/verified.json'):
        try:
            data = json.loads(path.read_bytes())
        except (OSError, ValueError):
            continue
        if not isinstance(data, dict):
            continue
        arm, policy = data.get('arm'), data.get('policy')
        if (arm == 'serial' and policy == 'native') or (arm == 'fused' and policy in POLICIES):
            if (data.get('test_sha') == revision and data.get('boot_id') == boot
                    and data.get('physical_npu') == card and data.get('correctness') == 'PASS'
                    and data.get('checked_calls') == 10 and data.get('graph_calls') == 10
                    and (data.get('bs'), data.get('seed'), data.get('mix')) == key
                    and data.get('case') == case and data.get('source_receipt') == str(path)
                    and path.parent.name == f'{arm}-{policy}'
                    and path.parent.parent.name == f'block{data.get("block")}'):
                verified += 1
    return verified


def _assign(keys, pilot_size, counts):
    # Parts are indices into cards. Anchor current work before assigning free fixtures.
    owners = [None] * len(keys)
    for idx, (first, second) in enumerate(counts):
        if first or second:
            owners[idx] = idx % 2 if first == second else int(second > first)

    def fill(start, end, first_target):
        unlocked = [i for i in range(start, end) if owners[i] is None]
        for i in unlocked:
            owners[i] = i % 2
        excess = owners[start:end].count(0) - first_target
        transfer = 0 if excess > 0 else 1
        # Keep early unclaimed fixtures in their natural alternating order.
        for i in reversed(unlocked):
            if excess == 0:
                break
            if owners[i] == transfer:
                owners[i] = 1 - transfer
                excess += 1 if transfer else -1

    fill(0, pilot_size, (pilot_size + 1) // 2)
    fill(pilot_size, len(keys), (len(keys) + 1) // 2 - owners[:pilot_size].count(0))
    return owners


def partition(root: Path, mode: str, part: int, cards: tuple, orchestration_revision: str):
    """Return (original index, fixture) for the requested part of a persistent full plan."""
    cards = tuple(cards)
    if (len(cards) != 2 or len(set(cards)) != 2 or not all(isinstance(i, int) and 0 <= i <= 7 for i in cards)
            or part not in (1, 2) or not re.fullmatch('[0-9a-f]{40}', orchestration_revision)):
        raise ValueError('Expected two distinct physical cards, part 1 or 2, and a full orchestration commit')
    directory = Path(root).resolve()
    match = re.fullmatch(r'section53-q4-ten-([0-9a-f]{40})-npu([0-7])-([0-9a-f-]+)', directory.name)
    if match is None or int(match[2]) != cards[part-1]:
        raise ValueError(f'Section 5.3 result root does not match part {part} on NPU{cards[part-1]}: {directory}')
    revision, boot = match[1], match[3]
    keys = fixtures('s53-full')
    requested = fixtures(mode)
    if keys[:len(requested)] != requested:
        raise ValueError(f'Mode {mode} is not a prefix of the full matrix')
    directory.parent.mkdir(parents=True, exist_ok=True)
    stem = f'section53-split-{revision}-{orchestration_revision}-cards{cards[0]}-{cards[1]}-{boot}'
    path = directory.parent / f'{stem}.json'
    identity = dict(version=1, boot_id=boot, measurement_revision=revision,
                    orchestration_revision=orchestration_revision, cards=list(cards), keys=[list(k) for k in keys])
    with path.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if path.exists():
            plan = json.loads(path.read_text())
            owners = plan['owners']
            if (any(plan.get(k) != v for k, v in identity.items()) or len(owners) != len(keys)
                    or any(card not in cards for card in owners)):
                raise ValueError(f'Foreign or invalid dual-card fixture plan: {path}')
        else:
            runs = [directory.parent / f'section53-q4-ten-{revision}-npu{card}-{boot}' for card in cards]
            counts = [tuple(_receipt_count(run, key, card, revision, boot) for run, card in zip(runs, cards))
                      for key in keys]
            slots = _assign(keys, len(fixtures('s53-pilot')), counts)
            owners = [cards[slot] for slot in slots]
            atomic_json(path, dict(identity, owners=owners))
    chosen = [(i, key) for i, key in enumerate(requested) if owners[i] == cards[part-1]]
    print(f'SPLIT_MANIFEST={path} part={part}/2 physical_NPU={cards[part-1]} '
          f'fixtures={len(chosen)}/{len(requested)}', flush=True)
    return chosen
