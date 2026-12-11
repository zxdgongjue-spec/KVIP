# SPDX-License-Identifier: Apache-2.0
"""Read clock markers from one diagnostic LIFetchV2 launch."""

_WORD_MASK = (1 << 32) - 1
_CLOCK_MASK = (1 << 64) - 1
_HALF_PERIOD = 1 << 63
_COMPLETED = 5
_MARKER = 0x52474331


def _clock(words, low):
    # Completion is an int32 tensor. Either word may have its sign bit set.
    return ((int(words[low + 1]) & _WORD_MASK) << 32) | (int(words[low]) & _WORD_MASK)


def _elapsed(stamp, origin):
    # These events belong to one launch and are less than half a counter period apart.
    return ((stamp - origin + _HALF_PERIOD) & _CLOCK_MASK) - _HALF_PERIOD


def fetch_clocks(post_trace, receipts, *, origin_ticks=None, origin_name="first_li_score_begin"):
    """Measure SQ doorbell and successful CQE observation relative to first LI.

    post_trace is PostTrace[batch][4] and receipts is the first nine (or
    more) int32 words per Fetch lane, copied after the same completed launch.
    For ragged batches pass the first genuine producer clock, or the first Post
    start when the entire batch bypassed scoring. Time values are in ticks.
    """
    queries = [query for row in post_trace for query in row]
    if not queries or not len(receipts):
        raise ValueError("missing LI trace or Fetch receipts")
    if origin_ticks is None:
        starts = [int(query[7]) & _CLOCK_MASK for query in queries]
        if not all(starts):
            raise ValueError("missing LI score start")
        origin = min(starts, key=lambda stamp: _elapsed(stamp, starts[0]))
    else:
        origin = int(origin_ticks) & _CLOCK_MASK
        if not origin or origin_name not in ("first_li_score_begin", "first_post_start_no_scores"):
            raise ValueError("invalid clock origin")
    # Every post service records this join after observing every Fetch receipt.
    joined = min(_elapsed(int(query[5]), origin) for query in queries)
    lanes = []
    for lane, words in enumerate(receipts):
        if len(words) < 9 or int(words[8]) != _MARKER:
            raise ValueError(f"lane {lane} lacks the diagnostic GET/CQ marker")
        stage, error, reads = map(int, words[:3])
        if stage != _COMPLETED or error or reads < 0:
            raise ValueError(f"invalid lane {lane} receipt: stage={stage}, error={error}, reads={reads}")
        doorbell, cq = _clock(words, 4), _clock(words, 6)
        if reads:
            first, last = _elapsed(doorbell, origin), _elapsed(cq, origin)
            if not doorbell or not cq or not 0 <= first <= last <= joined:
                raise ValueError(f"lane {lane} GET/CQ timestamps disagree with LI start or post join")
        else:
            if doorbell or cq:
                raise ValueError(f"idle lane {lane} contains GET/CQ timestamps")
            first = last = None
        lanes.append(dict(lane=lane, reads=reads, first_get_ticks=first, last_cq_ticks=last))
    active = [item for item in lanes if item["reads"]]
    first = min((item["first_get_ticks"] for item in active), default=None)
    last = max((item["last_cq_ticks"] for item in active), default=None)
    return dict(origin=origin_name, origin_ticks=origin, first_get_ticks=first,
                last_cq_ticks=last, get_to_cq_ticks=last - first if active else None,
                reads=sum(item["reads"] for item in active), lanes=lanes)
