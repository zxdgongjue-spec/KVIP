# SPDX-License-Identifier: Apache-2.0
import json
import pytest
from de_direction_orders import plans
from ragged_inputs.case_input import HERE


def original_layouts():
    cases = json.loads((HERE / 'cases.json').read_text())['cases']
    return [[dict(owner=owner, length=n, fully_resident=n <= c['resident_capacity'])
             for owner, n in zip(c['owners'], c['lengths'])] for c in cases if c['name'] in ('D', 'E')]


def test_permute_rounds_then_isolate_intra_round_order():
    d, e = original_layouts()
    variants = plans(d, e)
    def groups(rows):
        return [[r['owner'] for r in rows[i:i+4]] for i in range(0, len(rows), 4)]
    for a, b in [('d_forward', 'd_reverse'), ('e_forward', 'e_reverse')]:
        assert groups(variants[a])[:6][::-1] == groups(variants[b])[:6]
        assert groups(variants[a])[6:] == groups(variants[b])[6:]
    assert groups(variants['e_forward']) == groups(e)
    assert {id(row) for row in variants['e_forward']} == {id(row) for row in d}
    assert [set(g) for g in groups(variants['descending'])] == [set(g) for g in groups(variants['d_reverse'])]
    assert groups(variants['descending']) != groups(variants['d_reverse'])
    for name in ('d_forward', 'e_reverse'):
        totals = [sum(r['length'] for r in variants[name][i:i+4]) for i in range(0, 24, 4)]
        assert totals == sorted(totals)


def test_reject_nonmatching_resident_suffix():
    d,e = original_layouts()
    e[-1],e[-2] = e[-2],e[-1]
    with pytest.raises(ValueError, match='resident rounds'):
        plans(d,e)
