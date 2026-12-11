# SPDX-License-Identifier: Apache-2.0
"""Owner-addressed Q4 fixtures for the microbatch scheduling experiment."""
import numpy as np

from ragged_common import PAGE
from ragged_inputs.score_fixture import QUERIES, TOPK, make_row, visible_lengths

BS = (8, 12, 16, 20, 24, 28, 32)
SEEDS = (11, 29, 47)
MIXES = ('short_high', 'long_high', 'shuffled', 'uniform')
RATES = (5, 10, 15, 20)
RESIDENT = 16 * 1024
SHARED = 1664
PRIVATE = TOPK - SHARED
UNION = SHARED + QUERIES * PRIVATE  # The scheduler knows 3200 before seeing any scores.

# Rows R1..R12 in the input order of figure 5-3. Its 256 and 64 GETs
# correspond to 8% and 2% of the controlled offloaded union, respectively.
_FIGURE_LENGTHS_K = (8, 64, 32, 8, 64, 32, 8, 80, 64, 8, 80, 64)
_FIGURE_RATES = (0, 2, 8, 0, 2, 8, 0, 2, 8, 0, 2, 8)


def _batch_layout(bs, seed, mix):
    if mix == 'figure':
        if (bs, seed) != (12, 0):
            raise ValueError("the figure fixture uses bs=12, seed=0")
        return np.array(_FIGURE_LENGTHS_K) * 1024, _FIGURE_RATES, range(bs)
    if bs not in BS or mix not in MIXES:
        raise ValueError(f'unsupported batch size or mix: {bs}, {mix}')
    rng = np.random.default_rng([bs, seed])
    # Match the earlier seven log-length strata. Quantize the dense 64K–128K
    # stratum so equal lengths cross four-request microbatch boundaries.
    small = max(1, (bs + 5) // 10)
    resident = bs // 4
    tail = bs // 16
    middle = bs - resident - 3 * small - tail
    levels = np.sort(rng.choice([72, 80, 88, 96, 104, 112, 120], size=2, replace=False))
    middle_low = middle if middle <= 8 else (middle + 1) // 2
    lengths = np.concatenate((
        rng.choice([1, 2, 3], small), rng.choice([6, 8, 12], resident - small),
        rng.choice([20, 24, 28], small), rng.choice([40, 48, 56], small),
        np.repeat(levels, [middle_low, middle - middle_low]),
        rng.choice([160, 192, 224], small), rng.choice([320, 384, 512], tail),
    )) * 1024
    rng.shuffle(lengths)  # Assign lengths to stable owners independently of arrival.
    arrival = rng.permutation(bs)
    off = np.flatnonzero(lengths > RESIDENT)
    # The negative-control seed retains the length strata with distinct token
    # lengths. Length-first scheduling then has no equal-length ties to break.
    if seed == 47:
        lengths[off] -= off + 1
    # Break length ties independently of arrival order. All three mixed profiles
    # assign the same multiset of rates to the same offloaded owners.
    by_length = off[np.argsort(lengths[off], kind='stable')]
    rates = np.sort(np.resize(RATES, len(off)))
    if mix == 'short_high':
        rates = rates[::-1]
    elif mix == 'shuffled':
        rng.shuffle(rates)
    elif mix == 'uniform':
        rates.fill(10)
    assigned = np.zeros(bs, dtype=np.int32)
    assigned[by_length] = rates
    return lengths, assigned, arrival


def _offloaded_scores(length, rng):
    ends = visible_lengths(length)
    # Select from the shortest visible prefix. Force one shared winner in the
    # terminal 128-token ring so its local-slot path is exercised in every row.
    ids = np.empty(UNION, dtype=np.int32)
    ids[0] = ends[0] - 1
    ids[1:] = rng.choice(ids[0], size=UNION - 1, replace=False)
    key4 = rng.integers(0, 16, (length, QUERIES), dtype=np.int8)
    winners = []
    for q, private in enumerate(ids[SHARED:].reshape(QUERIES, PRIVATE)):
        selected = np.sort(np.concatenate((ids[:SHARED], private)))
        key4[selected, q] = rng.choice([16, 24, 32, 48, 64], TOPK)
        key4[ends[q]:, q] = 96  # A missing causal mask would select future tokens.
        winners.append(selected)
    return key4, winners, ids


def _offloaded_cache(length, ids, count, rng):
    end = length - PAGE
    history_hits = rng.permutation(ids[ids < end])
    background = np.ones(end, dtype=bool)
    background[history_hits] = False
    filler_count = RESIDENT - len(history_hits)
    # Reserve the same fillers and slot order for every profile. A higher rate
    # changes only the extra missing winners' slots, preserving all other hits.
    fillers = rng.choice(np.flatnonzero(background), filler_count + UNION * max(RATES) // 100,
                         replace=False).astype(np.int32)
    slots = rng.permutation(RESIDENT).astype(np.int32)
    hot = np.empty(RESIDENT, dtype=np.int32)
    hot[slots] = np.concatenate((history_hits, fillers[:filler_count]))
    hot[slots[:count]] = fillers[filler_count:filler_count + count]
    candidates = slots[len(history_hits):len(history_hits) + TOPK]
    return hot, candidates, np.sort(history_hits[:count])


def rows_for(bs: int, seed: int, mix: str) -> list[dict]:
    """Build one full batch in arrival order, with dense stable owner IDs 1..bs.

    ``estimated_get`` is public forecast metadata derived from the assigned rate.
    ``expected_unique_get`` is an oracle for correctness checks after execution.
    """
    return build_rows(bs, seed, *_batch_layout(bs, seed, mix))


def build_rows(bs, seed, lengths, rates, arrival):
    """Materialize one immutable set of model, cache and transport inputs."""
    rows = []
    page_start = 0
    for owner, (length, target_rate) in enumerate(zip(lengths, rates), start=1):
        length, target_rate = int(length), int(target_rate)
        estimated_get = UNION * target_rate // 100
        resident = length <= RESIDENT
        row_seed = np.random.SeedSequence([bs, seed, owner])
        if resident:
            key4, winners = make_row(length, row_seed)
            hot = np.arange(length, dtype=np.int32)
            candidates = misses = np.empty(0, dtype=np.int32)
        else:
            score_seed, cache_seed = row_seed.spawn(2)
            key4, winners, ids = _offloaded_scores(length, np.random.default_rng(score_seed))
            hot, candidates, misses = _offloaded_cache(length, ids, estimated_get,
                                                       np.random.default_rng(cache_seed))
        page_end = page_start + (length + PAGE - 1) // PAGE
        rows.append(dict(owner=owner, source_id=owner, length=length, fully_resident=resident,
                         target_rate=target_rate, estimated_get=estimated_get,
                         query_ends=visible_lengths(length), abc=(0, 0) if resident else (length - PAGE, length),
                         page_table=np.arange(page_start, page_end, dtype=np.int32), key4=key4,
                         expected_topk=winners, hot_slot_to_token=hot, lru_candidate_slots=candidates,
                         expected_unique_get=misses))
        page_start = page_end
    return [rows[i] for i in arrival]
