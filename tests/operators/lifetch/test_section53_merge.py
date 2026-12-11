# SPDX-License-Identifier: Apache-2.0
import json

import pytest

from reporting import atomic_json
import section53_merge as merge
from section53_report import ARMS, publish
from test_section53_report import record


SHA, CTRL = 'a'*40, 'b'*40


def make_pair(tmp_path, monkeypatch):
    jobs = [(4, 11, 'uniform05'), (4, 29, 'shuffled')]
    monkeypatch.setattr(merge, 'fixtures', lambda mode: jobs)
    roots, outputs = [], []
    for i, (card, (bs, seed, mix)) in enumerate(zip((0, 4), jobs), 1):
        root = tmp_path / f'section53-q4-ten-{SHA}-npu{card}-boot'
        sub = root / f'shard-{CTRL}-cards-0,4-part{i}'
        session = dict(test_sha=SHA, host='b20', boot_id='boot', physical_npu=card, main_sha='main',
                       geometry={'cores':4}, product_hashes={'op':'test'}, products_provider='v2',
                       hbm_min_free_gib=85, cpu_binding=['test'])
        atomic_json(root/'section53_session.json', session)
        rows = []
        for b in (1, 2):
            for arm, policy in ARMS:
                alias = 'short' if (arm, policy) == ('fused', 'joint') else None
                source = alias or policy
                obj = dict(record(b, arm, policy, 100, alias=alias), bs=bs, seed=seed, mix=mix)
                path = root / f'bs{bs}-seed{seed}-{mix}' / f'block{b}' / f'{arm}-{source}'/'verified.json'
                obj['source_receipt'] = str(path)
                if alias is None:
                    atomic_json(path, dict(obj, **session))
                rows.append(obj)
        outputs.append(publish(sub, rows, 's53-full', 'complete', [jobs[i-1]])[0])
        roots.append(root)
    return roots, outputs


def test_complete_and_incomplete(tmp_path, monkeypatch):
    roots, paths = make_pair(tmp_path, monkeypatch)
    args = (roots[1], 's53-full', (0, 4), CTRL)
    peer = json.loads(paths[0].read_text())
    atomic_json(paths[0], dict(peer, status='in_progress'))
    assert merge.merge_if_ready(*args) is None
    atomic_json(paths[0], peer)
    result, report = merge.merge_if_ready(*args)
    data = json.loads(result.read_text())
    assert data['complete_inputs'] == 2
    assert [c['physical_npu'] for c in data['planned_fixtures']] == [0,4]
    assert {c['physical_npu'] for c in data['comparisons']} == {0,4}
    assert all(c['physical_npu'] == (0 if c['seed'] == 11 else 4) for c in data['records'])
    assert '| 4 | 29 | shuffled | 4 |' in report.read_text()
    assert merge.merge_if_ready(roots[0], 's53-full', (0,4), CTRL) == (result, report)


@pytest.mark.parametrize('fault', ['overlap','foreign_receipt','foreign_product'])
def test_rejects_mixing_cards(tmp_path, monkeypatch, fault):
    roots, paths = make_pair(tmp_path, monkeypatch)
    p = paths[1]
    data = json.loads(p.read_text())
    if fault == 'overlap':
        data['planned_fixtures'] = json.loads(paths[0].read_text())['planned_fixtures']
    elif fault == 'foreign_receipt':
        data['records'][0]['source_receipt'] = json.loads(paths[0].read_text())['records'][0]['source_receipt']
    else:
        p = roots[1]/'section53_session.json'
        data = dict(json.loads(p.read_text()), product_hashes={'op':'wrong'})
    atomic_json(p, data)
    with pytest.raises(ValueError):
        merge.merge_if_ready(roots[0], 's53-full', (0,4), CTRL)
