# SPDX-License-Identifier: Apache-2.0
"""Bound incomplete prefetch payload per row before reserving slots or publishing membership."""
import hashlib
from pathlib import Path
from tempfile import TemporaryDirectory

POOLS = (8192, 10240, 12288, 14336, 16384)
BATCHES = (20, 24, 28, 32)


def stage_prefetch_credit(source, tree, pool_tokens):
    from four_rank_controlled import stage_li_source

    if type(pool_tokens) is not int or pool_tokens not in POOLS:
        raise ValueError("Invalid prefetch credit pool")
    copied, header = stage_li_source(source, tree)
    base = Path(__file__).resolve().parent
    header_files = {
        "prefetch_cq_admission.h": base / "prefetch_cq_admission.h",
        "credit_ready_prefix.h": base / "last_window_gate_native/ready_prefix.h",
    }
    text = header.read_text()
    include = '#include "kvaf_batch_get_device.h"'
    anchor = "        cfg.SetValue(40,0);\n        const uint32_t setWords"
    if text.count(anchor) != 1 or text.count(include) != 1:
        raise ValueError("Missing natural batched prefetch selection")
    text = text.replace(include, include + '\n#include "prefetch_cq_admission.h"')
    text = text.replace(anchor, f"""        available=prefetch_credit::Available(ctx,state,b,epoch,requests,pending,{pool_tokens}U/rt_batch,
                available,counts[0]+counts[1]+counts[2]+counts[3]);
""" + anchor)
    # UnionColdTopk will trim the bitmap to exactly this prefix. If no credit
    # remains, count==0 skips the coverage, mapping, quota and SQ updates.
    header.write_text(text)
    digest = hashlib.sha256(text.encode())
    for name, src in header_files.items():
        body = src.read_bytes()
        (header.parent / name).write_bytes(body)
        digest.update(body)
    (copied / "prefetch_credit.sha256").write_bytes(digest.digest())
    return copied


def attach_prefetch_credit(states, pool_tokens=12288):
    from large_two_cold import attach, build

    first = states[0]
    source, normal, sdk, soc, policy = first.large_window_build_args
    if (first.batch not in BATCHES or policy != "four-ranks" or not first.large_window_launch.matrix_li
            or any(s.batch != first.batch for s in states)):
        raise ValueError("Credit experiment requires one fixed large-BS four-window matrix")
    with TemporaryDirectory(prefix="kvip-prefetch-credit-") as tmp:
        copied = stage_prefetch_credit(source, Path(tmp), pool_tokens)
        launch = build(copied, normal, sdk, soc, policy)
    launch.prefetch_pool_tokens = pool_tokens
    for state in states:
        attach(state, launch)
    return dict(prefetch_pool_tokens=pool_tokens, prefetch_row_credit_tokens=pool_tokens // first.batch)


def read_prefetch_credit(states, traffic):
    first = states[0]
    pool = first.large_window_launch.prefetch_pool_tokens
    if pool not in POOLS or len(traffic) != len(states):
        raise ValueError("Invalid prefetch credit run")
    limit = pool // first.batch
    probes = [0]*4
    rows_peeked = [0]*4
    ready_tokens = [0]*4
    clipped = [0]*4
    restricted_rows = [0]*4
    peak_incomplete = [0]*4
    for state, call in zip(states, traffic, strict=True):
        rows = state.rotating.rows.cpu().tolist()
        if len(rows) != first.batch or len(call["row_window_prefetch"]) != len(rows):
            raise ValueError("Credit row count does not match measured traffic")
        for row, expected in zip(rows, call["row_window_prefetch"], strict=True):
            if row[16:20] != list(expected) or row[11] != 0:
                raise ValueError("Invalid native credit receipt or window token list")
            counts = row[16:20]
            for w, sent in enumerate(counts):
                raw = row[52+w]
                observed, tries = raw & 255, raw >> 8
                previous = [n for n in counts[:w] if n]
                retired = sum(previous[:observed])
                incomplete = sum(previous) - retired
                possible = min(256, 1024-sum(previous), sent+row[48+w])
                expected_send = min(possible, max(0, limit - incomplete))
                if (not 0 <= observed <= len(previous) or
                        (tries and tries != min(observed+1, len(previous))) or
                        (not tries and observed) or sent != expected_send):
                    raise ValueError(f"Invalid prefetch admission receipt W{w+1}: {previous}, {raw}, {sent}, {possible}")
                # If this window has no work, it need not probe a queue that was
                # admitted using an earlier ready prefix. No new traffic is added.
                if sent:
                    peak_incomplete[w] = max(peak_incomplete[w], incomplete+sent)
                probes[w] += tries
                rows_peeked[w] += bool(tries)
                ready_tokens[w] += retired
                clipped[w] += possible-sent
                restricted_rows[w] += possible>sent
    return dict(calls=len(states), pool_tokens=pool, row_limit_tokens=limit, CQ_reads_by_window=probes,
                rows_peeked_by_window=rows_peeked, ready_prefix_tokens_at_peeks_by_window=ready_tokens,
                withheld_tokens_at_this_window=clipped, rows_restricted_by_window=restricted_rows,
                peak_row_unconfirmed_at_nonempty_post=peak_incomplete)
