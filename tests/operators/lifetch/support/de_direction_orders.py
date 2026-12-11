# SPDX-License-Identifier: Apache-2.0
"""Regroup the 24 offloaded D/E requests, keeping the eight resident rows last."""

POLICIES = ('d_forward', 'd_reverse', 'e_forward', 'e_reverse', 'descending')


def _chunks(rows):
    return [rows[i:i + 4] for i in range(0, len(rows), 4)]


def plans(d, e):
    by_owner = {r['owner']: r for r in d}
    if (len(d) != 32 or len(e) != 32 or len(by_owner) != 32
            or set(by_owner) != {r['owner'] for r in e}):
        raise ValueError('Expected the same 32 distinct owners in D and E')
    # Materialize E's order with D's objects, to retain original model slots.
    e = [by_owner[r['owner']] for r in e]
    for layout in (d, e):
        if [r['fully_resident'] for r in layout] != [False] * 24 + [True] * 8:
            raise ValueError('Expected six offloaded rounds and two resident rounds')
    if [r['owner'] for r in d[24:]] != [r['owner'] for r in e[24:]]:
        raise ValueError('The two resident rounds must be identical')
    if any(a['length'] > b['length'] for a, b in zip(d[:23], d[1:24])):
        raise ValueError('Expected nondecreasing lengths in archived D')
    def reverse_rounds(rows):
        return [r for group in reversed(_chunks(rows[:24])) for r in group] + rows[24:]
    return dict(d_forward=list(d), d_reverse=reverse_rounds(d), e_forward=e,
                e_reverse=reverse_rounds(e),
                descending=sorted(d[:24], key=lambda r: -r['length']) + d[24:])
