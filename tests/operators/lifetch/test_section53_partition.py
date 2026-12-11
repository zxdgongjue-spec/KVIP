# SPDX-License-Identifier: Apache-2.0
from concurrent.futures import ThreadPoolExecutor
import json

import pytest

import section53_partition as split

SHA = 'a' * 40
READER = 'b' * 40
BOOT = '00112233-4455-6677-8899-aabbccddeeff'
CARDS = (0, 4)
KEYS = split.fixtures('s53-full')


def root(tmp, part):
    return tmp / f'section53-q4-ten-{SHA}-npu{CARDS[part-1]}-{BOOT}'


def get(tmp, part, mode='s53-full'):
    return split.partition(root(tmp, part), mode, part, CARDS, READER)


def receipt(tmp, idx, part, block=1, arm='fused', policy='joint', **changes):
    bs, seed, mix = KEYS[idx]
    case = f'bs{bs}-seed{seed}-{mix}'
    p = root(tmp, part) / case / f'block{block}' / f'{arm}-{policy}' / 'verified.json'
    p.parent.mkdir(parents=True, exist_ok=True)
    d = dict(test_sha=SHA, physical_npu=CARDS[part-1], boot_id=BOOT, bs=bs, seed=seed, mix=mix,
             case=case, source_receipt=str(p), correctness='PASS', arm=arm, policy=policy,
             block=block, graph_calls=10, checked_calls=10)
    p.write_text(json.dumps(dict(d, **changes)))


def test_concurrent_first_start_preserves_original_order_and_pilot(tmp_path):
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = list(pool.map(lambda p: get(tmp_path, p), (1, 2)))
    assert (a, b) == (list(enumerate(KEYS))[::2], list(enumerate(KEYS))[1::2])
    assert (len(a), len(b)) == (50, 49)
    assert len(list(tmp_path.glob('section53-split-*.json'))) == 1
    assert get(tmp_path, 1, 's53-pilot') == a[:10]
    assert get(tmp_path, 2, 's53-pilot') == b[:10]
    assert get(tmp_path, 1, 's53-figure') == a[:1]
    assert get(tmp_path, 2, 's53-figure') == []


def test_pin_verified_only_more_receipts_then_balance_both_modes(tmp_path):
    receipt(tmp_path, 1, 1)
    receipt(tmp_path, 2, 2)
    receipt(tmp_path, 5, 1)
    receipt(tmp_path, 5, 2)
    receipt(tmp_path, 5, 1, block=2)
    receipt(tmp_path, 7, 1)
    receipt(tmp_path, 7, 2)
    receipt(tmp_path, 8, 2, correctness='FAIL')
    receipt(tmp_path, 10, 2, physical_npu=0)
    a = dict(get(tmp_path, 1))
    b = dict(get(tmp_path, 2))
    assert {1, 5, 8, 10} <= a.keys() and {2, 7} <= b.keys()
    assert len(a) == 50 and len(set(a) & set(b)) == 0
    assert set(a) | set(b) == set(range(99))
    assert len(get(tmp_path, 1, 's53-pilot')) == len(get(tmp_path, 2, 's53-pilot')) == 10
    # A later foreign-part checkpoint must never change the frozen assignment.
    receipt(tmp_path, 5, 2, block=2)
    receipt(tmp_path, 5, 2, policy='short')
    assert dict(get(tmp_path, 1)) == a


def test_pilot_all_started_on_same_card_and_full_rebalances(tmp_path):
    for i in range(20):
        receipt(tmp_path, i, 1)
    assert get(tmp_path, 2, 's53-pilot') == []
    assert get(tmp_path, 1, 's53-pilot') == list(enumerate(KEYS[:20]))
    assert (len(get(tmp_path, 1)), len(get(tmp_path, 2))) == (50, 49)


def test_rejects_foreign_root_and_damaged_manifest(tmp_path):
    with pytest.raises(ValueError):
        split.partition(root(tmp_path, 2), 's53-full', 1, CARDS, READER)
    get(tmp_path, 2)
    plan, = tmp_path.glob('section53-split-*.json')
    data = json.loads(plan.read_text())
    data['owners'][0] = 5
    plan.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        get(tmp_path, 1)
