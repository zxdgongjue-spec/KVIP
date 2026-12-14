# SPDX-License-Identifier: Apache-2.0
"""Compare embedded AIV Fetch with whole-batch and pipelined CCU graphs."""
import argparse
from dataclasses import fields, replace
import hashlib
import importlib.util
import json
import os
import subprocess
import tempfile
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from reporting import atomic_json, timing_summary
from workloads import BLOCK, QUERIES, ROOT, TOKEN_BYTES, TOPK, ReplayPagePlan, ReplayRound, ReplaySequence

ARMS = ("aiv", "ccu-fixed", "ccu")
# resolver2 and the persistent-suite candidates leave a pair of AIVs for the resolver.
CHUNK_ROWS = {"ccu-serial4": 4, "ccu-overlap4": 4, "ccu-overlap8": 8,
              "ccu-overlap4-prime2": 4, "ccu-overlap4-resolver2": 4}
OPTIMIZE_ARMS = ("aiv", "ccu", *CHUNK_ROWS)
HISTORICAL = {
    "aiv": ("1ad360fc8460334e1f1ffc28825ac84d9060f848", "d64027e9e6c62cd0f06d83c98880fa0c18f3cf0a"),
    "ccu": ("3fbf689b9025dcd43d30480d97a619018f871e6c", "275cbbc499849943e788510428490cb9b43588fd"),
    "ccu-overlap4": ("a6cf2de054a6585a43cf757e473168cedc730caa", "d012a505945eb91c6764a71ff7321295c377dcb8"),
}
AUDIT_ARMS = (*(f"historical-{arm}" for arm in HISTORICAL), *OPTIMIZE_ARMS)
CAUSE_ARMS = ("historical-aiv", "aiv", "historical-ccu", "ccu-fixed", "ccu", "historical-ccu-overlap4",
              "ccu-overlap4", "ccu-serial4", "ccu-overlap4-local", "ccu-overlap4-unordered", "ccu-wave32")
CAUSE_CHUNKS = {"ccu-overlap4-local": 4, "ccu-overlap4-unordered": 4}
PERSISTENT_CANDIDATES = ("ccu-stagger4-8-8", "ccu-persistent4", "ccu-persistent4-w6")
PERSISTENT_ARMS = ("historical-aiv", "aiv", "historical-ccu", "ccu", "historical-ccu-overlap4",
                   "ccu-overlap4", "ccu-overlap4-resolver2", *PERSISTENT_CANDIDATES)
OPTIMIZED_GROUPS = {
    "ccu-persistent4-8-8": (4, 8, 8),
    "ccu-persistent4-16": (4, 16),
    "ccu-persistent8-12": (8, 12),
    "ccu-lookahead4": (4,) * 5,
    "ccu-lookahead4-8-8": (4, 8, 8),
    "ccu-prepared4": (4,) * 5,
    "ccu-prepared4-8-8": (4, 8, 8),
}
OPTIMIZED_ARMS = (*PERSISTENT_ARMS, *OPTIMIZED_GROUPS)
TARGETED_CANDIDATES = ("ccu-early4", "ccu-worker4", "ccu-early-worker4", "ccu-early-worker4-wide")
TARGETED_ARMS = ("historical-aiv", "historical-ccu", "ccu-lookahead4", *TARGETED_CANDIDATES)
SPLIT_FIRST_CANDIDATES = ("ccu-split-first4", "ccu-rolling4", "ccu-split-first4-rolling")
SPLIT_FIRST_ARMS = (*TARGETED_ARMS[:3], *SPLIT_FIRST_CANDIDATES)
MIX_CCU_CANDIDATES = ("ccu-mix4", "ccu-mix4-tail", "ccu-mix4-tail-rolling")
MIX_CCU_ARMS = (*SPLIT_FIRST_ARMS[:4], *MIX_CCU_CANDIDATES)
MIX_CCU_PATCHES = ("kvaf-ccu-tail", "kvaf-ccu-mix-device", "kvaf-ccu-mix-host",
                   "kvaf-ccu-die-init", "kvaf-ccu-split-entry", "kvaf-ccu-post-stripe", "kvaf-ccu-post-chain")
POST_CCU_PAIRS = {"ccu-post4-tail": "ccu-mix4-tail", "ccu-post4-tail-rolling": "ccu-mix4-tail-rolling"}
POST_CCU_FAST_CHAIN = ("ccu-post6-fastchain", "ccu-post6-align")
POST_CCU_CHAIN = ("ccu-post6-chain", "ccu-post6-reset", "ccu-post6-rotate", *POST_CCU_FAST_CHAIN)
POST_CCU_PREFILLED = ("ccu-post6-stream", "ccu-post6-chain")
POST_CCU_SIX = ("ccu-post6-stream", *POST_CCU_CHAIN[:3], "ccu-post6-publish", *POST_CCU_FAST_CHAIN)
POST_CCU_STRIPED = ("ccu-post4-stripe", "ccu-post4-stream", *POST_CCU_SIX)
POST_CCU_ARMS = (*TARGETED_ARMS[:3], *POST_CCU_PAIRS.values(), *POST_CCU_PAIRS, *POST_CCU_STRIPED)
POST_CCU_LEGACY_ARMS = POST_CCU_ARMS[:-len(POST_CCU_FAST_CHAIN)]
FLOW_CCU_CANDIDATES = ("ccu-post6-overlap", "ccu-post6-gsa8", "ccu-post6-flow", "ccu-post6-credit16")
FLOW_CCU_ARMS = (*TARGETED_ARMS[:3], "ccu-post6-publish", "ccu-post6-fastchain", *FLOW_CCU_CANDIDATES)
FLOW_CCU_PREFILLED = ("ccu-post6-fastchain", "ccu-post6-flow", "ccu-post6-credit16")
FLOW_CCU_PATCH = "kvaf-ccu-post-flow"
SCALE_CCU_SEVEN = ("ccu-post7-overlap", "ccu-post7-balance", "ccu-post7-pivot")
SCALE_CCU_CANDIDATES = ("ccu-post6-balance", *SCALE_CCU_SEVEN)
SCALE_CCU_ARMS = (*TARGETED_ARMS[:3], "ccu-post6-overlap", *SCALE_CCU_CANDIDATES)
SCALE_CCU_PREFILLED = SCALE_CCU_ARMS[3:]
SCALE_CCU_PATCH = "kvaf-ccu-post-scale"
STREAM_CCU_PATCH = "kvaf-ccu-post-stream"
STREAM_CCU_TUNE_PATCH = "kvaf-ccu-post-tune"
# The original stream is the (16, 0) cell. The grid changes neither
# descriptor order nor rotation, so both axes can be compared independently.
STREAM_CCU_GRID = {f"ccu-post7-c{credit}-a{ahead}": (credit, ahead)
                   for credit in (8, 16, 32) for ahead in (0, 4, 8, 15) if ahead <= credit and (credit, ahead) != (16, 0)}
STREAM_CCU_BLOCKS = {"ccu-post7-stripe1": 1, "ccu-post7-stripe8": 8,
                     "ccu-post7-stream1": 1, "ccu-post7-stream8": 8}
STREAM_CCU_CARRY = ("ccu-post7-stream", "ccu-post7-stream1", "ccu-post7-stream8", *STREAM_CCU_GRID)
STREAM_CCU_CANDIDATES = ("ccu-post7-stripe1", "ccu-post7-stripe8", "ccu-post7-rolling", *STREAM_CCU_CARRY)
STREAM_CCU_ARMS = (*TARGETED_ARMS[:3], "ccu-post7-balance", *STREAM_CCU_CANDIDATES)
STREAM_CCU_PREFILLED = STREAM_CCU_ARMS[3:]
# Hold the winning one-read distribution fixed. Low nibble = packet size,
# bit 4 stripes the last partial tile, bit 5 fuses the Post publication.
# Values are private lease tags, read back from the device on every replay.
STRIPE_CCU_GRID = {f"ccu-post7-full-c{credit}-a{ahead}": (credit, ahead)
                   for credit, ahead in ((16, 0), (8, 0), (32, 0), (32, 4), (16, 8))}
STRIPE_POST_ORDERS = {"ccu-post7-ragged": 0x11, "ccu-post7-fused": 0x21, "ccu-post7-fused-ragged": 0x31}
STRIPE_JOIN_ORDERS = {
    "ccu-post7-join": 1, "ccu-post7-join-ragged": 0x11, "ccu-post7-join-fused": 0x21,
    "ccu-post7-join-full": 0x31, **dict.fromkeys(STRIPE_CCU_GRID, 0x31)}
STRIPE_CCU_ORDERS = {**STRIPE_POST_ORDERS, **STRIPE_JOIN_ORDERS}
STRIPE_CCU_PREFILLED = ("ccu-post7-stripe1", *STRIPE_POST_ORDERS, "ccu-post7-stream1", *STRIPE_JOIN_ORDERS)
STRIPE_CCU_ARMS = (*TARGETED_ARMS[:3], *STRIPE_CCU_PREFILLED)
# Graph-only orders keep the seven-way packet, ragged tail and fused publish.
# Low two dimension bits select the amount of work to finish before a gate.
BANK_LAYOUTS = {"early": 0x131, "bank64": 0xF1, "bank448": 0x71, "bank896": 0xB1, "early896": 0x1B1}
BANK_GRID = {f"ccu-post7-bank896-c{c}-a{a}": (c, a) for c, a in ((16, 0), (8, 0), (8, 8), (16, 15))}
BANK_ORDERS = {f"ccu-post7-{key}{suffix}": tag
               for key, tag in BANK_LAYOUTS.items() for suffix in ("", "-c16-a8")}
BANK_ORDERS.update(dict.fromkeys(BANK_GRID, BANK_LAYOUTS["bank896"]))
BANK_STREAM = {**{k: (16, 8) for k in BANK_ORDERS if k.endswith("-c16-a8")}, **BANK_GRID}
BANK_CCU_PREFILLED = ("ccu-post7-join-full", "ccu-post7-full-c16-a8", *BANK_ORDERS)
BANK_CCU_ARMS = (*TARGETED_ARMS[:3], *BANK_CCU_PREFILLED)
FAST_CCU_PATCH = "kvaf-ccu-post-prefetch"
FAST_ORDERS = {"ccu-post7-fast896-c16-a15": 0x3B1, "ccu-post7-fast128-c16-a15": 0x331}
FAST_CCU_ARMS = ("historical-aiv", "ccu-post7-bank896-c16-a15", *FAST_ORDERS)
PIPELINE_ORDERS = {"ccu-post7-local-c16-a15": 0x731, "ccu-post7-fast448-c16-a15": 0x371}
HYBRID_ORDERS = {f"ccu-hybrid-t{tickets}": tickets for tickets in (1, 2, 3)}
UNIFIED_ORDERS = {"ccu-hybrid-dual": 4, "ccu-hybrid-lead": 5}
# Both graph layouts start with the same geometry. The official worker
# resolves the per-case ticket policy before it builds the graph.
TAIL_ORDERS = {"ccu-hybrid-flat": 4, "ccu-hybrid-fanin": 4}
ALL_HYBRID = {**HYBRID_ORDERS, **UNIFIED_ORDERS, **TAIL_ORDERS}
STAGED_ORDERS = {**FAST_ORDERS, **PIPELINE_ORDERS, **dict.fromkeys(ALL_HYBRID, 0x731)}
POST_ORDERS = {**STREAM_CCU_BLOCKS, **STRIPE_CCU_ORDERS, **BANK_ORDERS, **STAGED_ORDERS}
POST_TUNING = {**STREAM_CCU_GRID, **STRIPE_CCU_GRID, **BANK_STREAM, **dict.fromkeys(STAGED_ORDERS, (16, 15))}
POST_OPTIMIZED_CHAINS = (*FLOW_CCU_CANDIDATES, *SCALE_CCU_CANDIDATES, *STREAM_CCU_CANDIDATES,
                         *STRIPE_CCU_ORDERS, *BANK_ORDERS, *STAGED_ORDERS)
FOCUSED_SUITES = {"targeted": TARGETED_ARMS, "split-first": SPLIT_FIRST_ARMS,
                  "mix-ccu": MIX_CCU_ARMS, "post-ccu": POST_CCU_ARMS, "flow-ccu": FLOW_CCU_ARMS,
                  "scale-ccu": SCALE_CCU_ARMS, "stream-ccu": STREAM_CCU_ARMS, "stripe-ccu": STRIPE_CCU_ARMS,
                  "bank-ccu": BANK_CCU_ARMS, "fast-ccu": FAST_CCU_ARMS}
CALLS = 10
QUERY_DIGEST_FIELDS = ("selected_sha256", "logical_kv_sha256", "topk_order_sha256", "physical_slots_sha256")


def post_alignment_for_order(order):
    if type(order) is int:
        if order == 0x331:
            return 128
        if order in (0, 1, 8, 17, 33, 49, 0x131, 0x731):
            return 0
        if order in (0x71, 0xB1, 0xF1, 0x171, 0x1B1, 0x1F1, 0x371, 0x3B1):
            return {0x71: 448, 0xB1: 896, 0xF1: 64}[order & 255]
    raise ValueError(f"Invalid Post order {order}")


def post_partitions(counts, alignment=384, *, local=False):
    """Keep the public ledger intact and carry only a short suffix between leases."""
    if (len(counts) != 20 and not ((alignment in (448, 896) or local) and len(counts) in (16, 24, 32))) or any(n < 0 for n in counts):
        raise ValueError("Expected twenty Post row counts or an official batch")
    if type(alignment) is not int or alignment not in (64, 128, 384, 448, 896):
        raise ValueError("Invalid Post alignment")
    stride = alignment
    cuts = [0] + [sum(counts[:i]) // stride * stride for i in range(4, len(counts), 4)] + [sum(counts)]
    if alignment != 384 and any(b - a > 32768 for a, b in zip(cuts, cuts[1:])):
        raise ValueError("Aligned Post exceeds the four-row lease capacity")
    return dict(rows=[sum(counts[i:i+4]) for i in range(0, len(counts), 4)],
                aligned=[b - a for a, b in zip(cuts, cuts[1:])], whole=[sum(counts)])


def check_post_headers(groups, previous, counts, aligned, workers=6, stripe_block=None):
    """Check header ownership and fresh device sequence on each clean and retained replay."""
    from b16_stage_diagnostics import fast_worker_reads, striped_worker_reads
    width = post_alignment_for_order(stripe_block) if stripe_block is not None else 0
    if workers not in (6, 7) or (workers == 7 and bool(width) != aligned):
        raise ValueError("Invalid worker count for Post CCU publication")
    lengths = post_partitions(counts, width or 384, local=stripe_block == 0x731)["aligned" if aligned else "rows"]
    if not isinstance(groups, list) or len(groups) != len(lengths):
        raise ValueError("Missing Post CCU group headers")
    for i, (group, length) in enumerate(zip(groups, lengths)):
        if stripe_block is not None and (workers != 7 or type(group.get("stripe_block")) is not int or
                                         group["stripe_block"] != stripe_block):
            raise ValueError(f"Unexpected Post stripe_block at group {i + 1}")
        seq = group.get("sequence")
        loads = (fast_worker_reads(lengths, i) if width == 128 else striped_worker_reads(length, workers))
        if (type(seq) is not int or seq <= 0 or (previous and seq != previous[i]["sequence"] + 1)
                or group.get("reads") != length or group.get("worker_reads") != loads
                or group.get("active_workers") != sum(n > 0 for n in loads)):
            raise ValueError(f"Incorrect Post CCU publication at group {i + 1}")


def digest_arrays(arrays):
    digest = hashlib.sha256()
    for name, array in arrays:
        value = np.ascontiguousarray(array)
        digest.update(json.dumps([name, value.dtype.str, value.shape]).encode())
        if value.size:
            digest.update(memoryview(value).cast("B"))
    return digest.hexdigest()


def query_output_evidence(tokens, physical_slots, actual_kv):
    """Hash per-query results read from the output HBM buffer after replay."""
    order = np.argsort(tokens)
    sorted_ids = tokens[order]
    logical = ("logical_token", sorted_ids)
    return dict(
        selected_sha256=digest_arrays([logical]),
        logical_kv_sha256=digest_arrays([logical, ("actual_kv", actual_kv[order])]),
        topk_order_sha256=digest_arrays([("logical_token", tokens)]),
        physical_slots_sha256=digest_arrays([logical, ("physical_slot", physical_slots[order])]),
    )


def cache_row_evidence(row, forward, inverse, output, physical_slots, torch):
    """Check the complete live cache and hash its readback in logical-token order."""
    if np.any(forward < -1) or np.any(forward >= len(inverse)):
        raise AssertionError(f"Invalid forward cache slot at row {row}")
    tokens = np.flatnonzero(forward >= 0)
    slots = forward[tokens]
    if (np.any(inverse < -1) or np.count_nonzero(inverse >= 0) != len(tokens)
            or not np.array_equal(inverse[slots], tokens)):
        raise AssertionError(f"Forward/inverse live cache membership disagrees at row {row}")
    physical = physical_slots(row, torch.from_numpy(slots)).numpy()
    if np.any(physical < 0) or np.any(physical >= len(output)):
        raise AssertionError(f"Live cache physical slot outside output buffer at row {row}")
    return digest_arrays([("logical_token", tokens), ("actual_kv", output[physical])])


def read_input(path, group):
    """Accept the existing eight-rank case, merged manifest, or mmap donor bank."""
    path = path.resolve()
    base = path.parent if path.is_file() else path
    bank = base / "source.json"
    if bank.exists():
        index = json.loads(bank.read_text())
        if index["group"] != group or index["source_round"] != 1:
            raise ValueError("Prepared bank group or round differs from the requested donor")
        ranks = [ref["dp_rank"] for ref in index["refs"]]
        if ranks != list(range(8)):
            raise ValueError("Incomplete prepared donor bank")
        values = dict(index["attributes"])
        values["identities"] = tuple(map(tuple, values["identities"]))
        values["page_keys"] = tuple(tuple(None if k is None else tuple(k) for k in row)
                                    for row in values["page_keys"])
        values["source_paths"] = tuple(values["source_paths"])
        for name in index["arrays"]:
            if name not in ReplayRound.__dataclass_fields__:
                raise ValueError(f"Unexpected donor array {name}")
            values[name] = np.load(base / (name + ".npy"), allow_pickle=False, mmap_mode="r")
        source = ReplayRound(**values)
    elif (base / "manifest.json").exists():
        from b16_merged_capture import merged_refs, merged_round
        manifest = base / "manifest.json"
        source = merged_round(merged_refs(manifest, json.loads(manifest.read_text()), group))
    else:
        sequence = ReplaySequence(base, group, (1, 1))
        if [ref.dp_rank for ref in sequence.rounds[0]] != list(range(8)):
            raise ValueError("Expected eight captured DP ranks")
        source = next(iter(sequence))
    geometry = source.geometry
    if (tuple(geometry[k] for k in ("batch", "heads", "history", "resident", "token_bytes", "output_stride"))
            != (16, 32, 131328, 16384, 656, 16896) or source.query_ends.shape != (16, 4)
            or not np.all(np.diff(source.query_ends, axis=1) == 1)):
        raise ValueError(f"Expected the captured BS16 128K Q4 donor geometry, got {geometry}")
    return source


def expand_bs20(source, phase):
    if phase not in range(4):
        raise ValueError("Donor phase must be 0..3")
    donors = list(range(16)) + list(range(phase, 16, 4))
    arrays = {f.name: getattr(source, f.name)[donors] for f in fields(source)
              if isinstance(getattr(source, f.name), np.ndarray)}
    identities = tuple((i // 16, *source.identities[row]) for i, row in enumerate(donors))
    keys = tuple(tuple(None if key is None else (i // 16, *key) for key in source.page_keys[row])
                 for i, row in enumerate(donors))
    return replace(source, **arrays, geometry=dict(source.geometry, batch=len(donors)),
                   identities=identities, page_keys=keys), donors


class Probe:
    def __init__(self, arm):
        self.arm = arm
        self.hybrid_tickets = ALL_HYBRID.get(arm, 0)
        self.uses_ccu = arm != "aiv"
        single_mix = arm in OPTIMIZED_GROUPS or arm in (*TARGETED_CANDIDATES, "ccu-persistent4", "ccu-persistent4-w6")
        self.split_first = arm in ("ccu-split-first4", "ccu-split-first4-rolling")
        self.post_stripe = arm in (*POST_CCU_STRIPED, *POST_OPTIMIZED_CHAINS)
        self.post_chain = arm in (*POST_CCU_CHAIN, *POST_OPTIMIZED_CHAINS)
        self.post_overlap = arm in (*SCALE_CCU_PREFILLED, *STREAM_CCU_CANDIDATES, *STRIPE_CCU_ORDERS, *BANK_ORDERS, *STAGED_ORDERS,
                                    "ccu-post6-flow", "ccu-post6-credit16")
        self.post_gsa8 = arm in ("ccu-post6-gsa8", "ccu-post6-flow", "ccu-post6-credit16")
        self.flow_suite = False
        self.scale_suite = False
        self.stream_suite = False
        self.fast_suite = False
        self.post_prefetch = arm in STAGED_ORDERS
        self.post_stream = arm in STREAM_CCU_CARRY or arm in POST_TUNING
        self.post_credit, self.post_ahead = POST_TUNING.get(arm, (16, 0))
        self.stripe_block = POST_ORDERS.get(arm, 0)
        self.direct_join = arm in STRIPE_JOIN_ORDERS or arm in BANK_ORDERS or arm in STAGED_ORDERS
        self.post_pivot = arm == "ccu-post7-pivot"
        self.post_rotate = arm in ("ccu-post6-rotate", "ccu-post6-balance", "ccu-post7-pivot",
                                   *STREAM_CCU_PREFILLED, *STRIPE_CCU_ORDERS, *BANK_ORDERS, *STAGED_ORDERS)
        self.combined_reset = self.post_chain and arm != "ccu-post6-chain"
        self.prefilled = arm in POST_CCU_PREFILLED
        self.prefill_whole = arm == POST_CCU_PREFILLED[0]
        self.fast_publish = arm in ("ccu-post6-publish", *POST_CCU_FAST_CHAIN, *POST_OPTIMIZED_CHAINS)
        self.post_alignment = 384 if arm == "ccu-post6-align" else post_alignment_for_order(self.stripe_block)
        self.post_aligned = bool(self.post_alignment)
        self.post_headers = []
        self.post_ccu = self.post_stripe or arm in POST_CCU_PAIRS
        self.mix_ccu = self.post_ccu or arm in MIX_CCU_CANDIDATES
        self.fused_tail = self.post_ccu or arm in POST_CCU_PAIRS.values()
        self.rolling_cke = arm in ("ccu-rolling4", "ccu-split-first4-rolling", "ccu-mix4-tail-rolling",
                                    "ccu-post4-tail-rolling", "ccu-post6-credit16", "ccu-post7-rolling",
                                    *STREAM_CCU_CARRY, *POST_TUNING)
        self.persistent = single_mix or arm in SPLIT_FIRST_CANDIDATES or self.mix_ccu
        self.prepared_addresses = arm in OPTIMIZED_GROUPS and arm.startswith("ccu-prepared")
        self.early_resolver_wait = arm in ("ccu-early4", "ccu-early-worker4", "ccu-early-worker4-wide")
        self.worker_lookahead = arm in ("ccu-worker4", "ccu-early-worker4", "ccu-early-worker4-wide",
                                        "ccu-post4-stream", *POST_CCU_SIX, *POST_OPTIMIZED_CHAINS)
        wide = arm == "ccu-early-worker4-wide"
        six = arm in ("ccu-persistent4-w6", *POST_CCU_SIX, *FLOW_CCU_CANDIDATES, "ccu-post6-balance")
        seven = arm in (*SCALE_CCU_SEVEN, *STREAM_CCU_CANDIDATES, *STRIPE_CCU_ORDERS, *BANK_ORDERS, *STAGED_ORDERS)
        self.ccu_workers = 7 if seven else (6 if six else (3 if wide else 4))
        self.post_step = (3 if self.ccu_workers == 7 else 1) if self.post_rotate else 0
        self.wave_reads = 128 if wide else (32 if arm == "ccu-wave32" else 64)
        self.sq_wqe_blocks = 1024 if wide else 512
        self.resolver_lookahead = (self.mix_ccu or self.prepared_addresses or arm.startswith("ccu-lookahead")
                                   or arm in (*TARGETED_CANDIDATES, *SPLIT_FIRST_CANDIDATES))
        four_row_rounds = self.persistent or arm in ("ccu-stagger4-8-8", "ccu-overlap4-resolver2")
        self.chunk_rows = 4 if four_row_rounds else CHUNK_ROWS.get(arm, CAUSE_CHUNKS.get(arm, 0))
        self.unordered_rows = arm == "ccu-overlap4-unordered"
        # The two-lane MIX resolver is absent when Post writes the descriptors directly.
        self.producer_aics = 31 if four_row_rounds and not self.mix_ccu else 32
        self.fetch_aiv_count = 2 if arm in MIX_CCU_CANDIDATES else (4 if self.hybrid_tickets or arm in ("aiv", "ccu-fixed") else 0)
        self.serial_chunks = arm == "ccu-serial4"
        self.prime_waves = 2 if arm == "ccu-overlap4-prime2" else 8
        self.legacy_chunk_abi = False
        self.root_cause = False
        self.targeted = False
        self.post_suite = False
        self.rolling_control = False
        self.persistent_suite = False
        self.diagnostic_samples = []
        self.producer_only = None
        self.transport_probe = None
        self.frozen_ledger = None
        self.collect_diagnostics = False
        self.diagnostic = None
        self.checks = []
        self.query_evidence = []
        self.cache_evidence = []
        self.retained = False

    def enable_flow_suite(self):
        self.flow_suite = True
        self.prefilled = self.arm in FLOW_CCU_PREFILLED
        self.prefill_whole = False
        return self

    def enable_scale_suite(self):
        self.scale_suite = True
        self.prefilled = self.arm in SCALE_CCU_PREFILLED
        self.prefill_whole = False
        return self

    def enable_stream_suite(self):
        self.enable_scale_suite()
        self.stream_suite = True
        self.prefilled = self.arm in (*STREAM_CCU_PREFILLED, *STRIPE_CCU_ORDERS, *BANK_ORDERS)
        return self

    def enable_fast_suite(self):
        self.enable_stream_suite()
        self.fast_suite = True
        self.prefilled = False
        return self

    def microcode_flags(self, split_suite, mix_suite):
        flags = {}
        if split_suite or mix_suite:
            flags["rolling_cke"] = self.rolling_cke
        if mix_suite:
            flags.update(mix_gate=self.mix_ccu, fused_tail=self.fused_tail)
        if self.post_chain:
            flags.update(post_chain=True, post_rotate=self.post_rotate)
            if self.flow_suite or self.scale_suite or self.post_overlap or self.post_gsa8:
                flags.update(post_overlap=self.post_overlap, post_gsa8=self.post_gsa8)
            if self.scale_suite:
                flags.update(post_step=self.post_step, post_pivot=self.post_pivot)
            if self.stream_suite:
                flags.update(post_stream=self.post_stream, post_credit=self.post_credit, post_ahead=self.post_ahead)
            if self.fast_suite:
                flags.update(post_prefetch=self.post_prefetch)
        return flags

    def export_ranges(self, batch):
        if self.arm in OPTIMIZED_GROUPS:
            widths = OPTIMIZED_GROUPS[self.arm]
            if batch != sum(widths):
                raise ValueError("Optimized CCU comparisons require the complete BS20 ledger")
            start, ranges = 0, []
            for width in widths:
                ranges.append((start, start + width))
                start += width
            return ranges
        if self.arm == "ccu-stagger4-8-8":
            return [(0, min(4, batch))] + [(i, min(i + 8, batch)) for i in range(4, batch, 8)]
        width = self.chunk_rows or batch
        return [(i, min(i + width, batch)) for i in range(0, batch, width)]

    @staticmethod
    def ccu_get_resources(kvaf, kernel_path, capacity):
        # The SDK selects its CCU transport resources internally. Explicit Jetty
        # settings are accepted only for URMA AIV or AICPU Gather.
        return kvaf.ExecutionResources(request_capacity=capacity, kernel_path=str(kernel_path))

    @staticmethod
    def check_row_publication(record, counts, *, unordered=False):
        counts = np.asarray(counts, dtype=np.int64)
        if unordered:
            total = int(counts.sum())
            if (record.shape != (len(counts), 3) or np.any(record[:, 2] != 1)
                    or np.any(record[:, 1] != counts) or np.any(record[:, 0] < 0)
                    or np.any(record[:, 0].astype(np.int64) + counts > total)):
                raise AssertionError("Invalid unordered Post row publication")
            nonempty = record[counts != 0]
            ordered = nonempty[np.argsort(nonempty[:, 0])]
            if not np.array_equal(ordered[:, 0], np.cumsum(ordered[:, 1], dtype=np.int64) - ordered[:, 1]):
                raise AssertionError("Unordered Post descriptor ranges overlap or have holes")
            return
        expected = np.column_stack((np.cumsum(counts) - counts, counts, np.ones_like(counts)))
        if not np.array_equal(record, expected):
            raise AssertionError(f"Post descriptor prefix / count / ready differs: {record.tolist()}")

    @staticmethod
    def check_fetch_queues(before, after, expected):
        # KvafBatchGetQueueState is persistent across graph replays. SQ counts
        # WQEs, CQ counts signalled groups, and each active Jetty completes one batch.
        if len(before) != len(after) or not before:
            raise AssertionError("AIV transport queue snapshot is incomplete")
        reads = 0
        for previous, current in zip(before, after):
            magic, initialized, sq, cq, batches, error, poisoned = current
            posted = sq - previous[2]
            completed = cq - previous[3]
            if ((magic, initialized) != (0x4B564151, 1) or error or poisoned or posted < 0
                    or posted == 0 and (completed != 0 or batches != previous[4])
                    or posted > 0 and (not 0 < completed <= posted or batches != previous[4] + 1)):
                raise AssertionError(f"AIV Jetty failed to complete GETs: {previous} -> {current}")
            reads += posted
        if reads != expected:
            raise AssertionError(f"AIV transport posted {reads} WQEs for {expected} misses")

    def check_replay(self, step, picked, placed, mapping, inverse, output, counts, payload,
                     physical_slots, torch, resident):
        maps = mapping.cpu().long()
        inverse_rows = inverse.cpu().long()
        kv = output.cpu()
        evidence = []
        cache = []
        for row in range(len(counts)):
            ids, slots = picked[row].reshape(-1).long(), placed[row].reshape(-1).long()
            if not bool(((slots >= 0) & (slots < resident)).all()):
                raise AssertionError(f"Invalid output slot at row {row}")
            if not torch.equal(maps[row][ids], slots) or not torch.equal(inverse_rows[row][slots], ids):
                raise AssertionError(f"Forward/inverse Index and published slots disagree at row {row}")
            physical = physical_slots(row, slots)
            actual_kv = kv[physical]
            if not torch.equal(actual_kv, payload[row, ids]):
                raise AssertionError(f"Fetched KV bytes disagree with the captured page mapping at row {row}")
            if step is not None:
                cache.append(cache_row_evidence(row, maps[row].numpy(), inverse_rows[row].numpy(),
                                                kv.numpy(), physical_slots, torch))
                query_tokens = picked[row].numpy()
                query_slots = physical.numpy().reshape(query_tokens.shape)
                query_kv = actual_kv.numpy().reshape(*query_tokens.shape, kv.shape[-1])
                evidence.append([query_output_evidence(ids, slots, records)
                                 for ids, slots, records in zip(query_tokens, query_slots, query_kv)])
        signature = digest_arrays((name, tensor.numpy()) for name, tensor in (
            ("topk", picked), ("slots", placed), ("forward", maps), ("inverse", inverse_rows), ("kv", kv)))
        if step is None:
            if any(counts) or not self.checks or signature != self.checks[-1]["result_sha256"]:
                raise AssertionError("Retained graph replay changed results or issued GETs")
            self.retained = True
            return
        if step != len(self.checks) or not sum(counts):
            raise AssertionError("Measured replay is out of order or contains no GETs")
        self.checks.append(dict(counts=list(counts), result_sha256=signature))
        self.query_evidence.append(evidence)
        self.cache_evidence.append(cache)


def operator_files_digest(checkout):
    source = checkout / "csrc/operators/lifetchv2"
    digest = hashlib.sha256()
    for file in sorted(p for p in source.rglob("*") if p.is_file()):
        digest.update(file.relative_to(source).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(file.read_bytes()).digest())
    return digest.hexdigest()


def prepare_audit(directory, repo=ROOT, *, targeted=False, fast_ccu=False):
    """Export exact operator trees once, including for a depth-one B16 checkout."""
    directory = Path(directory).resolve()
    directory.mkdir(exist_ok=False, parents=True)
    def git(source, *args):
        return subprocess.check_output(["git", "-C", str(source), *args], text=True).strip()

    current = git(repo, "rev-parse", "HEAD")
    historical = {k: HISTORICAL[k] for k in ("aiv", "ccu")} if targeted else HISTORICAL
    if fast_ccu:
        historical = {"aiv": HISTORICAL["aiv"]}
    revisions = dict.fromkeys([current, *(rev for rev, _ in historical.values())])
    missing = [rev for rev in revisions if subprocess.run(
        ["git", "-C", str(repo), "cat-file", "-e", rev + "^{commit}"], stderr=subprocess.DEVNULL).returncode]
    if missing:
        history = directory / "history.git"
        subprocess.run(["git", "init", "--bare", "--quiet", str(history)], check=True)
        remote = git(repo, "remote", "get-url", "origin")
        fetch = ["git", "-c", "http.version=HTTP/1.1", "-C", str(history), "fetch", "--no-tags"]
        for rev in missing:
            if subprocess.run([*fetch, "--depth=1", remote, rev]).returncode:
                subprocess.run([*fetch, "--depth=64", remote, "refs/heads/test/b16-ccu-lifetch"], check=True)
            git(history, "rev-parse", "--verify", rev + "^{commit}")
    sources = {}
    for rev in revisions:
        source = history if rev in missing else repo
        tree = git(source, "rev-parse", rev + ":csrc/operators/lifetchv2")
        checkout = directory / rev
        checkout.mkdir()
        with tempfile.TemporaryDirectory(dir=directory) as temporary:
            archive = Path(temporary) / "source.tar"
            git(source, "archive", "--format=tar", "--output=" + str(archive), rev,
                "csrc/operators/lifetchv2", "python/kvip/runtime/build.py")
            subprocess.run(["tar", "-xf", str(archive), "-C", str(checkout)], check=True)
        builder = checkout / "python/kvip/runtime/build.py"
        sources[rev] = dict(revision=rev, tree=tree, source_sha256=operator_files_digest(checkout),
                            builder_sha256=hashlib.sha256(builder.read_bytes()).hexdigest())
    for arm, (rev, tree) in historical.items():
        if sources[rev]["tree"] != tree:
            raise ValueError(f"{arm}: unexpected historical operator tree for {rev}")
    if len({s["builder_sha256"] for s in sources.values()}) != 1:
        raise ValueError("Audit operator snapshots require the same build.py")
    atomic_json(directory / "sources.json", dict(current=current, sources=sources))
    return current


def audit_builder(directory, arm, historical):
    index = json.loads((directory / "sources.json").read_text())
    rev = HISTORICAL[arm][0] if historical else index["current"]
    source = index["sources"][rev]
    checkout = directory / rev
    path = checkout / "python/kvip/runtime/build.py"
    if operator_files_digest(checkout) != source["source_sha256"]:
        raise ValueError(f"Prepared operator source changed for {rev}")
    if hashlib.sha256(path.read_bytes()).hexdigest() != source["builder_sha256"]:
        raise ValueError(f"Prepared build helper changed for {rev}")
    spec = importlib.util.spec_from_file_location("b16_operator_build", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.build_libraries, directory / "build" / rev, source, index["current"]


def prebuild_post(directory, build_dir, soc, *, fast_ccu=False):
    """Finish cold builds before any worker imports torch or opens the peer."""
    from kvip.runtime.build import kvaf_build_paths

    cann, headers = kvaf_build_paths(build_dir)
    directory = directory.resolve()
    records = {}
    for arm, historical in (("aiv", True), ("ccu", True), ("ccu-post4-tail", False)):
        if fast_ccu and historical and arm == "ccu":
            continue
        build, cache, source, _ = audit_builder(directory, arm, historical)
        revision = source["revision"]
        print(f"PREBUILD revision={revision} soc={soc} jobs=1 directory={cache}", flush=True)
        (library,) = build(cache_dir=cache, cann=cann, headers=headers, soc=soc, operator="lifetchv2", jobs=1)
        digest = hashlib.sha256(library.read_bytes()).hexdigest()
        records[revision] = dict(source=source, directory=library.parent.name, sha256=digest)
        print(f"PREBUILT revision={revision} sha256={digest} library={library}", flush=True)
    atomic_json(directory / "prebuilt.json", records)


def post_library(cache, source, cann, headers, soc):
    """Only consume this run's verified binary. Never start a compiler in an active worker."""
    record = json.loads((cache.parent.parent / "prebuilt.json").read_text())[source["revision"]]
    directory = (cache / record["directory"]).resolve()
    if record["source"] != source or directory.parent != cache.resolve():
        raise ValueError("Post prebuild revision or directory differs from audit")
    options = dict(RUN_MODE="npu", ASCEND_CANN_PACKAGE_PATH=str(cann), SOC_VERSION=soc,
                   KVAF_INCLUDE=str(headers))
    if json.loads((directory / "complete.json").read_text()) != options:
        raise ValueError("Post prebuild CANN, SoC or SDK differs from active worker")
    library = directory / "liblifetchv2_bridge.so"
    if library.is_symlink() or hashlib.sha256(library.read_bytes()).hexdigest() != record["sha256"]:
        raise ValueError("Post prebuilt operator checksum differs")
    return library


READY_NUMBERS = ("workers", "aiv_cores", "wave_reads", "prime_waves", "pipeline",
                 "sq_wqe_blocks", "sq_depth", "cq_depth")
READY_FIELDS = ("mode", "resolver", *READY_NUMBERS)


def mix_entries(fused_tail, rolling_cke, workers=4, post_chain=False, post_rotate=False,
                post_overlap=False, post_gsa8=False, post_pivot=False, post_stream=False, post_credit=16, post_ahead=0,
                post_prefetch=False):
    # Ordinary 64-read workers precede the graph-only MIX entries.
    count = (956 if fused_tail else 607) + 16 * int(rolling_cke) + 14 * int(post_chain)
    # GSA8 reorders existing loads. Credit16 carries the two banks with a single live flag.
    count += 10 * int(post_rotate) + (31 if rolling_cke else 35) * int(post_overlap)
    # Pivot chooses the idle register bank, restores eight header words, then reuses phase 1.
    count += 15 * int(post_pivot)
    if (post_credit, post_ahead) != (16, 0) and (not post_stream or
                                                (post_credit, post_ahead) not in STREAM_CCU_GRID.values()):
        raise ValueError("Unsupported CCU credit or address lookahead")
    if post_stream:
        if (workers, post_chain, post_rotate, post_overlap, rolling_cke, post_gsa8, post_pivot, fused_tail) != (
                7, True, True, True, True, False, False, True):
            raise ValueError("Unsupported CCU stream entry")
        # One initial seed and one final drain for all five groups.
        count = 974 if post_credit == 8 else 966
    if post_prefetch:
        if (workers != 7 or not post_chain or not post_rotate or not post_overlap or post_gsa8 or post_pivot
                or not fused_tail or rolling_cke != post_stream):
            raise ValueError("Unsupported Post prefetch program")
        count += 21
    return dict(ordinary_count=600, mix_start=600 * workers, mix_count=count)


def read_ccu_ready(log, key, *, uses_ccu, rolling_cke=None, mix_gate=None, fused_tail=None,
                   post_chain=None, post_rotate=None, post_overlap=None, post_gsa8=None, post_step=None, post_pivot=None,
                   post_stream=None, post_credit=None, post_ahead=None, physical_device=None, post_prefetch=None,
                   post_groups=None):
    observed = None
    with log.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if not line.startswith("[KVAF_CCU] READY "):
                continue
            fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
            current = {}
            for name in READY_FIELDS:
                if name not in fields:
                    raise ValueError(f"{key}: READY.{name} is missing at {log}:{number}")
                value = fields[name]
                if name in READY_NUMBERS:
                    if not value.isdecimal():
                        raise ValueError(f"{key}: invalid READY.{name}={value!r} at {log}:{number}")
                    value = int(value)
                current[name] = value
                if observed is not None and value != observed[name]:
                    raise ValueError(f"{key}: READY.{name} changed from {observed[name]!r} to {value!r} at {log}:{number}")
            if physical_device is not None:
                if fields.get("device") != "0" or fields.get("physical") != str(physical_device):
                    raise ValueError(f"{key}: READY device does not match physical NPU {physical_device} at {log}:{number}")
                current.update(device=0, physical=physical_device)
            for name, expected in (("rolling_cke", rolling_cke), ("mix_gate", mix_gate), ("fused_tail", fused_tail),
                                   ("post_chain", post_chain), ("post_rotate", post_rotate),
                                   ("post_overlap", post_overlap), ("post_gsa8", post_gsa8), ("post_step", post_step),
                                   ("post_pivot", post_pivot), ("post_stream", post_stream),
                                   ("post_credit", post_credit), ("post_ahead", post_ahead),
                                   ("post_prefetch", post_prefetch), ("post_groups", post_groups)):
                if expected is None:
                    continue
                if fields.get(name) != str(int(expected)):
                    raise ValueError(f"{key}: READY.{name}={fields.get(name)!r}, expected {int(expected)} at {log}:{number}")
                current[name] = int(expected)
            if mix_gate:
                entries = mix_entries(fused_tail, rolling_cke, current["workers"], bool(post_chain),
                                      bool(post_rotate), bool(post_overlap), bool(post_gsa8), bool(post_pivot),
                                      bool(post_stream), 16 if post_credit is None else post_credit,
                                      0 if post_ahead is None else post_ahead, bool(post_prefetch))
                if post_groups is not None:
                    if not post_prefetch or post_groups not in (4, 6, 8):
                        raise ValueError(f"{key}: unexpected official group count")
                    entries["mix_count"] += 11  # Reconstruct contiguous descriptor bases for the wider chain.
                if post_prefetch is not None:
                    entries["static_instructions"] = entries["mix_start"] + current["workers"] * entries["mix_count"]
                for name, expected in entries.items():
                    if fields.get(name) != str(expected):
                        raise ValueError(f"{key}: READY.{name}={fields.get(name)!r}, expected {expected} at {log}:{number}")
                    current[name] = expected
            observed = current
    if uses_ccu and observed is None:
        raise ValueError(f"{key}: missing [KVAF_CCU] READY in {log}")
    if not uses_ccu and observed is not None:
        raise ValueError(f"{key}: AIV control unexpectedly initialized a CCU transport in {log}")
    return observed



def read_graph_order(log, key, probe):
    official = getattr(probe, "official", False)
    batch = probe.official_batch if official else 20
    observed = set()
    early_observed = False
    mix_leases = 0
    chains = []
    with log.open(errors="replace") as stream:
        for number, line in enumerate(stream, 1):
            if line.startswith("[KVAF_CCU] GRAPH_CHAIN "):
                fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
                if (not probe.post_chain or fields.get("leases") != str(batch // 4)
                        or fields.get("missions") != str(probe.ccu_workers)
                        or fields.get("joins") != "1"):
                    raise ValueError(f"{key}: invalid GRAPH_CHAIN at {log}:{number}")
                chains.append(fields.get("profile"))
            if line.startswith("[KVAF_CCU] GRAPH_MIX "):
                fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
                if (not probe.mix_ccu or fields.get("resolver_blocks") != str(0 if probe.post_ccu else probe.fetch_aiv_count)
                        or fields.get("workers") != str(probe.ccu_workers)
                        or fields.get("wave_reads") != str(probe.wave_reads)
                        or fields.get("stripe", "0") != str(int(probe.post_stripe))):
                    raise ValueError(f"{key}: invalid GRAPH_MIX at {log}:{number}")
                mix_leases += 1
            if line.startswith("[KVAF_CCU] GRAPH_READY_WAIT "):
                if "enabled=1" not in line.split():
                    raise ValueError(f"{key}: invalid GRAPH_READY_WAIT at {log}:{number}")
                early_observed = True
            if not line.startswith("[KVAF_CCU] GRAPH_ORDER "):
                continue
            fields = dict(token.split("=", 1) for token in line.split() if "=" in token)
            mode, workers = fields.get("disjoint_worker_lookahead"), fields.get("workers")
            if mode not in ("0", "1") or workers != str(probe.ccu_workers):
                raise ValueError(f"{key}: invalid GRAPH_ORDER at {log}:{number}")
            observed.add(int(mode))
    expected = {int(probe.worker_lookahead)} if probe.uses_ccu else set()
    if observed != expected:
        raise ValueError(f"{key}: expected GRAPH_ORDER {expected}, observed {observed} in {log}")
    if early_observed is not probe.early_resolver_wait:
        raise ValueError(f"{key}: actual GRAPH_READY_WAIT={early_observed}, expected {probe.early_resolver_wait}")
    if not observed:
        return None
    order = dict(disjoint_worker_lookahead=int(probe.worker_lookahead), ready_wait=early_observed,
                 workers=probe.ccu_workers)
    if probe.mix_ccu:
        captures = 2 + (1 if probe.flow_suite or probe.scale_suite else 2) * int(probe.prefilled)
        if official:
            captures = 1 + int(getattr(probe, "official_profile", False))
        if mix_leases != captures * len(probe.export_ranges(batch)) + int(probe.prefill_whole):
            raise ValueError(f"{key}: incomplete GRAPH_MIX lease evidence in {log}, observed {mix_leases}")
        order.update(mix_leases=mix_leases, resolver_blocks=0 if probe.post_ccu else probe.fetch_aiv_count)
        if probe.post_stripe:
            order["post_stripe"] = 1
        if probe.post_chain:
            if chains != (["0"] if official and captures == 1 else ["0"] * (captures - 1) + ["1"]):
                raise ValueError(f"{key}: missing or out-of-order GRAPH_CHAIN evidence")
            order.update(missions_per_graph=probe.ccu_workers, joins_per_graph=1, chain_captures=len(chains))
    return order


def validate_audit_ready(record, reference):
    key, actual = record["audit_key"], record.get("ccu_ready")
    if record["arm"] == "aiv":
        if actual is not None:
            raise ValueError(f"{key}: unexpected CCU READY for AIV control")
        return
    if not isinstance(actual, dict) or not isinstance(reference, dict):
        raise ValueError(f"{key}: missing actual CCU READY settings")
    required = dict(mode="loop", resolver="aiv", pipeline=1, aiv_cores=2, prime_waves=record["prime_waves"])
    if record["arm"] in ("ccu-persistent4-w6", *POST_CCU_SIX, *POST_OPTIMIZED_CHAINS):
        required["workers"] = Probe(record["arm"]).ccu_workers
    if record["arm"] == "ccu-early-worker4-wide":
        required.update(workers=3, wave_reads=128, sq_wqe_blocks=1024, sq_depth=256, cq_depth=512)
    if record["arm"] == "ccu-wave32":
        if reference.get("wave_reads") != 64:
            raise ValueError("Expected a 64-read reference wave")
        required["wave_reads"] = 32
    for name in READY_FIELDS:
        if name not in actual or name not in reference:
            raise ValueError(f"{key}: missing READY.{name} in arm or historical-ccu")
        value = actual[name]
        if name in READY_NUMBERS and (type(value) is not int or value < 1):
            raise ValueError(f"{key}: invalid READY.{name}={value!r}")
        expected = required.get(name, reference[name])
        if value != expected:
            source = "arm configuration" if name in required else "historical-ccu"
            raise ValueError(f"{key}: READY.{name}={value!r}, expected {expected!r} from {source}")


def run_case(args, *, official_worker=None):
    from b16_memory import mark
    post_suite = getattr(args, "post_ccu", False)
    if post_suite:
        mark("imports")
    import acl
    import kvaf
    import torch
    import torch_npu  # noqa: F401  Register torch.npu when backend autoloading is disabled.
    from b16_card_probe import check_active_card
    from kvip.runtime.build import build_libraries, kvaf_build_paths
    from kvip.runtime.device import query_device_resources
    from v2_bench import captured_residency, measure_v2_case

    sdk = args.kvaf_root.resolve()
    if not Path(kvaf.__file__).resolve().is_relative_to(sdk / "build-npu/python"):
        raise ValueError("Loaded KVAF module does not belong to the requested build")
    if args.cpu_pull_seed:
        if not os.environ.get("RAGGED_SEED_GUARD_FD"):
            raise ValueError("Use b16_ccu.sh with its supervised local DDR peer for CPU Pull seeding")
        if not hasattr(kvaf, "CpuPullHbmSource") or not all(hasattr(kvaf.NpuRuntime, method) for method in
                ("offload_region", "batch_cpu_pull", "resolve_cpu_pull", "cancel_cpu_pull", "pending_offload")):
            raise RuntimeError("The selected KVAF build is missing CPU Pull fixture support")
    if post_suite:
        mark("bind_device")
    torch.npu.set_device(args.device)
    if args.physical_device is not None:
        check_active_card(acl, args.device, args.physical_device)
    if post_suite:
        mark("device_resources")
    cann, headers = kvaf_build_paths(sdk / "build-npu")
    cores = query_device_resources(cann, args.device)["effective_aic"]
    if cores != 32:
        raise ValueError(f"Expected the 32-AIC B16 schedule; device reports {cores}")
    cache = ROOT / "build/lifetch"
    source_revision = None
    if args.audit_root:
        build_libraries, cache, source_revision, harness_revision = audit_builder(
            args.audit_root.resolve(), args.arm, args.historical)
    if post_suite:
        from b16_post_inputs import load_post_inputs
        mark("verify_prebuilt")
        library = post_library(cache, source_revision, cann, headers, acl.get_soc_name())
        if official_worker is not None:
            return official_worker(args, library, source_revision, harness_revision)
        mark("map_inputs")
        replay, donors, pages, input_hash = load_post_inputs(
            args.audit_root / "post-inputs", args.snapshot, args.group, args.donor_phase)
        mark("inputs_verified")
    else:
        (library,) = build_libraries(cache_dir=cache, cann=cann, headers=headers,
                                     soc=acl.get_soc_name(), operator="lifetchv2")
        source = read_input(args.snapshot, args.group)
        replay, donors = expand_bs20(source, args.donor_phase)
        del source
        pages = ReplayPagePlan((replay,))
        operands = [(f.name, getattr(replay, f.name)) for f in fields(replay)
                    if isinstance(getattr(replay, f.name), np.ndarray)]
        input_hash = digest_arrays([*operands, ("pages", pages.page_indices)])
    seeded = max(map(len, captured_residency(replay)))
    resident = (max(replay.geometry["output_stride"], seeded + QUERIES * TOPK) + BLOCK - 1) // BLOCK * BLOCK
    probe = Probe(args.arm)
    if getattr(args, "flow_ccu", False):
        probe.enable_flow_suite()
    if getattr(args, "scale_ccu", False):
        probe.enable_scale_suite()
    if getattr(args, "fast_ccu", False):
        probe.enable_fast_suite()
    elif getattr(args, "stream_ccu", False):
        probe.enable_stream_suite()
    if probe.fast_suite:
        os.environ["KVAF_CCU_POST_PREFETCH"] = str(int(probe.post_prefetch))
    os.environ["KVAF_CCU_POST_STREAM"] = str(int(probe.post_stream))
    os.environ["KVAF_CCU_POST_CREDIT"] = str(probe.post_credit)
    os.environ["KVAF_CCU_POST_AHEAD"] = str(probe.post_ahead)
    os.environ["KVAF_CCU_POST_OVERLAP"] = str(int(probe.post_overlap))
    os.environ["KVAF_CCU_POST_PIVOT"] = str(int(probe.post_pivot))
    os.environ["KVAF_CCU_POST_GSA8"] = str(int(probe.post_gsa8))
    probe.seed_cpu_pull = args.cpu_pull_seed
    probe.post_suite = args.post_ccu
    os.environ["KVAF_CCU_POST_STRIPE"] = str(int(probe.post_stripe))
    os.environ["KVAF_CCU_POST_CHAIN"] = str(int(probe.post_chain))
    os.environ["KVAF_CCU_POST_ROTATE"] = str(int(probe.post_rotate))
    if probe.prefilled or (args.post_ccu and args.arm == "aiv" and not probe.fast_suite):
        probe.post_ledger = args.out.parent / "post6-get.npz"
    if args.arm in (*POST_CCU_SIX, *POST_OPTIMIZED_CHAINS):
        # Compare the same token mode. The chained SQE has a single descriptor token.
        os.environ["KVAF_CCU_OUTPUT_TOKEN_MODE"] = "process"
    mix_suite = args.mix_ccu or args.post_ccu
    probe.targeted = args.targeted or args.split_first or mix_suite
    microcode = probe.microcode_flags(args.split_first, mix_suite)
    for name, enabled in microcode.items():
        if name == "post_step":  # Derived by the SDK and verified from READY.
            continue
        os.environ[f"KVAF_CCU_{name.upper()}"] = str(int(enabled))
    worker_setting = "KVAF_CCU_GRAPH_DISJOINT_WORKER_LOOKAHEAD"
    if probe.targeted:
        os.environ[worker_setting] = str(int(probe.worker_lookahead))
    else:
        os.environ.pop(worker_setting, None)
    probe.persistent_suite = args.persistent_suite
    probe.root_cause = args.root_cause or args.persistent_suite
    probe.collect_diagnostics = args.diagnostics or probe.root_cause
    probe.legacy_chunk_abi = (args.historical and args.arm == "ccu-overlap4") or args.arm in CAUSE_CHUNKS
    probe.rolling_control = args.split_first and args.arm in ("ccu-lookahead4", "ccu-rolling4")
    if probe.rolling_control or (args.root_cause and not args.historical and args.arm in ("ccu", "ccu-wave32")):
        probe.frozen_ledger = args.out.parent / "frozen-get.npz"
    config = SimpleNamespace(device=args.device, kvaf_root=sdk, kvaf_server=args.peer, library=library,
                             batch=args.batch, history=replay.geometry["history"], resident=resident,
                             batch_per_round=4, aic_count=probe.producer_aics, post_aiv_count=16,
                             fetch_aiv_count=probe.fetch_aiv_count, fetch_jettys_per_core=1,
                             fetch_pipeline_depth=4, fetch_submit_gap_ticks=0, fetch_inflight_total=1280,
                             iterations=CALLS, warmup=2, ccu_probe=probe)
    if probe.uses_ccu:
        expected = dict(KVAF_CCU_EXEC_MODE="loop", KVAF_CCU_RESOLVER="aiv", KVAF_CCU_AIV_CORES="2",
                        KVAF_CCU_PIPELINE="1", KVAF_CCU_WORKERS="0")
        if args.diagnostics or probe.chunk_rows or args.audit_root:
            os.environ["KVAF_CCU_PIPELINE_PRIME_WAVES"] = str(probe.prime_waves)
        if probe.root_cause:
            os.environ["KVAF_CCU_WAVE_READS"] = str(probe.wave_reads)
            os.environ["KVAF_CCU_SQ_WQE_BLOCKS"] = str(probe.sq_wqe_blocks)
        if args.persistent_suite:
            expected["KVAF_CCU_WORKERS"] = str(probe.ccu_workers)
            os.environ["KVAF_CCU_WORKERS"] = expected["KVAF_CCU_WORKERS"]
        for key, value in expected.items():
            if os.environ.setdefault(key, value) != value:
                raise ValueError(f"{key} must be {value} for this paired probe")
    timing = {}
    def publish(values, counts):
        if len(probe.checks) != CALLS or any(check["counts"] != counts for check in probe.checks):
            raise AssertionError("Incomplete replay set or nonrepeatable miss counts")
        timing.update(values)

    measure_v2_case(config, publish, replay=replay, replay_pages=pages, stateful=True)
    if not probe.retained or not timing:
        raise AssertionError("Missing retained replay or full graph timing")
    identity = dict(group=args.group, batch=args.batch, donors=donors, operands_sha256=input_hash,
                    requests=replay.identities, scheduler_round=replay.scheduler_round, peer=args.peer,
                    payload_source="deterministic 656-byte records using captured DDR page identities",
                    residency="captured hot and tail tokens compacted into seeded slots with spare capacity",
                    resident=resident, device=args.device, physical_npu=os.environ.get("ASCEND_RT_VISIBLE_DEVICES"),
                    host=os.uname().nodename, library_sha256=hashlib.sha256(library.read_bytes()).hexdigest(),
                    sdk_kernel_sha256=hashlib.sha256(
                        (sdk / "build-npu/bin/kvaf_execute_batch_get_kernels.o").read_bytes()).hexdigest())
    extra = {}
    if probe.root_cause:
        extra.update(diagnostic_samples=probe.diagnostic_samples, producer_only=probe.producer_only,
                     transport_probe=probe.transport_probe)
    if args.persistent_suite:
        extra["captured_launches"] = probe.captured_launches
        extra.update(resolver_lookahead=probe.resolver_lookahead, prepared_addresses=probe.prepared_addresses)
    if source_revision:
        from kvaf import _kvaf
        support = Path(__file__).parent
        harness = hashlib.sha256()
        harness_files = ("b16_ccu_probe.py", "b16_ccu_pipeline.py", "v2_bench.py", "workloads.py", "execution.py",
                         "performance.py")
        if probe.root_cause:
            harness_files += ("b16_stage_diagnostics.py", "b16_transport_probe.py", "b16_cause_report.py")
        if args.persistent_suite:
            harness_files += ("b16_persistent_report.py",)
        if probe.targeted:
            harness_files += ("b16_targeted_report.py",)
            ccu_patches = ["kvaf-ccu-ready-wait", "kvaf-ccu-worker-lookahead"]
            if args.split_first or mix_suite:
                ccu_patches.append("kvaf-ccu-rolling-cke")
            if mix_suite:
                ccu_patches.extend(MIX_CCU_PATCHES)
            if probe.flow_suite or probe.scale_suite:
                ccu_patches.append(FLOW_CCU_PATCH)
            if probe.scale_suite:
                ccu_patches.append(SCALE_CCU_PATCH)
            if probe.stream_suite:
                ccu_patches.extend((STREAM_CCU_PATCH, STREAM_CCU_TUNE_PATCH))
                harness_files += ("b16_ccu_tuning.py",)
            if probe.fast_suite:
                ccu_patches.append(FAST_CCU_PATCH)
            if args.post_ccu:
                harness_files += ("b16_post_inputs.py", "b16_memory.py")
            identity["targeted_sdk_patches_sha256"] = {
                name: hashlib.sha256((ROOT / "scripts/patches" / f"{name}.patch").read_bytes()).hexdigest()
                for name in ccu_patches}
        if probe.seed_cpu_pull:
            harness_files += ("ragged_seed.py",)
        identity["ddr_seed_backend"] = "cpu_pull" if probe.seed_cpu_pull else "aiv_put"
        for name in harness_files:
            harness.update(name.encode() + b"\0" + hashlib.sha256((support / name).read_bytes()).digest())
        identity.update(harness_revision=harness_revision, harness_sha256=harness.hexdigest(),
                        sdk_module_sha256=hashlib.sha256(
            Path(_kvaf.__file__).read_bytes()).hexdigest(), sdk_put_sha256=hashlib.sha256(
            (sdk / "build-npu/bin/kvaf_execute_batch_put_kernels.o").read_bytes()).hexdigest())
        key = ("historical-" if args.historical else "") + args.arm
        if args.split_first or mix_suite:
            extra.update(split_first=probe.split_first, rolling_cke=probe.rolling_cke)
        if mix_suite:
            extra.update(mix_ccu=probe.mix_ccu, fused_tail=probe.fused_tail,
                         fetch_aiv_count=config.fetch_aiv_count, post_aiv_count=config.post_aiv_count)
        if args.post_ccu:
            extra.update(post_ccu=probe.post_ccu, post_stripe=probe.post_stripe, fast_publish=probe.fast_publish,
                         post_aligned=probe.post_aligned,
                         post_chain=probe.post_chain, post_rotate=probe.post_rotate, combined_reset=probe.combined_reset)
            if probe.flow_suite or probe.scale_suite:
                extra.update(post_overlap=probe.post_overlap, post_gsa8=probe.post_gsa8)
            if probe.scale_suite:
                extra.update(post_pivot=probe.post_pivot)
            if probe.stream_suite and probe.post_chain:
                extra.update(post_stream=probe.post_stream, stripe_block=probe.stripe_block,
                             post_credit=probe.post_credit, post_ahead=probe.post_ahead)
                if args.stripe_ccu:
                    extra["direct_join"] = probe.captured_direct_join
            if probe.stream_suite and not probe.fast_suite and args.arm == "aiv":
                extra["aiv_budgets"] = probe.aiv_budgets
            if probe.post_chain and probe.fast_publish:
                extra["post_headers"] = probe.post_headers
        ready = read_ccu_ready(args.audit_log, key, uses_ccu=probe.uses_ccu,
                               physical_device=args.physical_device if args.post_ccu else None,
                               **microcode) if args.audit_log else None
        if probe.targeted:
            extra.update(early_resolver_wait=probe.early_resolver_wait, worker_lookahead=probe.worker_lookahead,
                         graph_order=read_graph_order(args.audit_log, key, probe))
        extra.update(operator_source=source_revision, operator_library_path=str(library.resolve()),
                     audit_key=key, ccu_ready=ready)
        print(f"OPERATOR arm={key} revision={source_revision['revision']} tree={source_revision['tree']} "
              f"library_sha256={identity['library_sha256']} library={library}", flush=True)
    reads = sum(probe.checks[0]["counts"])
    if args.persistent_suite and reads != 14499:
        raise ValueError(f"Expected the G7 BS20 baseline with 14499 GETs, observed {reads}")
    atomic_json(args.out, dict(**extra, arm=args.arm, identity=identity, correctness="PASS", timing=timing,
                               checked=probe.checks, query_evidence=probe.query_evidence, cache_evidence=probe.cache_evidence,
                               retained_gets=0, reads=reads, payload_bytes=reads * TOKEN_BYTES,
                               chunk_rows=probe.chunk_rows, producer_aics=probe.producer_aics, prime_waves=probe.prime_waves if probe.uses_ccu else None,
                               diagnostic=probe.diagnostic, execution="one complete graph per event pair"))
    print(f"RESULT arm={args.arm} reads={reads} checked={CALLS}/{CALLS} retained_reads=0 "
          f"graph_mean/P50_us={timing['mean_us']:.2f}/{timing['p50_us']:.2f} correctness=PASS", flush=True)


def is_digest(value):
    return isinstance(value, str) and len(value) == 64 and all(c in "0123456789abcdef" for c in value)


def validate_record(record, reference, *, different_operator=False):
    arm = record["arm"]
    identity = record["identity"]
    for key in sorted(identity.keys() | reference["identity"].keys()):
        if different_operator and key == "library_sha256":
            continue
        if key not in identity or key not in reference["identity"] or identity[key] != reference["identity"][key]:
            raise ValueError(f"{arm}: identity.{key} differs from aiv "
                             f"(aiv={repr(reference['identity'].get(key))[:160]}, "
                             f"{arm}={repr(identity.get(key))[:160]})")
    if record["correctness"] != "PASS" or record["retained_gets"] != 0:
        raise ValueError(f"{arm}: per-arm correctness or zero-GET retained replay failed")
    if len(record["checked"]) != CALLS:
        raise ValueError(f"{arm}: expected {CALLS} checked replays, got {len(record['checked'])}")
    reads = record["reads"]
    if type(reads) is not int or reads <= 0 or record["payload_bytes"] != reads * TOKEN_BYTES:
        raise ValueError(f"{arm}: invalid reads or payload_bytes")
    batch = identity["batch"]
    for step, check in enumerate(record["checked"]):
        counts = check["counts"]
        if (len(counts) != batch or any(type(n) is not int or n < 0 for n in counts)
                or sum(counts) != reads):
            raise ValueError(f"{arm}: inconsistent per-row GET counts at replay {step + 1}")
        for row, (actual, expected) in enumerate(zip(counts, reference["checked"][0]["counts"])):
            if actual != expected:
                raise ValueError(f"{arm}: GET count differs at replay {step + 1}, row {row + 1}: "
                                 f"aiv={expected}, {arm}={actual}")
        if not is_digest(check["result_sha256"]):
            raise ValueError(f"{arm}: invalid result_sha256 at replay {step + 1}")
    # The first B16 runs saved only result_sha256 for each replay.
    if "query_evidence" in record or "cache_evidence" in record:
        queries, cache = record.get("query_evidence"), record.get("cache_evidence")
        if not isinstance(queries, list) or not isinstance(cache, list) or len(queries) != CALLS or len(cache) != CALLS:
            raise ValueError(f"{arm}: incomplete logical evidence for {CALLS} replays")
        for step, (query_rows, cache_rows) in enumerate(zip(queries, cache), 1):
            if len(query_rows) != batch or len(cache_rows) != batch:
                raise ValueError(f"{arm}: incomplete logical evidence at replay {step}")
            for row, (items, live) in enumerate(zip(query_rows, cache_rows), 1):
                if (len(items) != QUERIES or not is_digest(live)
                        or any(not isinstance(item, dict) or not all(is_digest(item.get(k)) for k in QUERY_DIGEST_FIELDS)
                               for item in items)):
                    raise ValueError(f"{arm}: invalid logical evidence at replay {step}, row {row}")
    samples = record["timing"]["samples_us"]
    if len(samples) != CALLS:
        raise ValueError(f"{arm}: expected {CALLS} graph times")
    return timing_summary(samples)


def compare_outputs(reference, record):
    arm = record["arm"]
    raw_diffs, unverified = [], []
    reordered = moved = 0
    for step, (a, other) in enumerate(zip(reference["checked"], record["checked"])):
        same_bytes = a["result_sha256"] == other["result_sha256"]
        if not same_bytes:
            raw_diffs.append(step + 1)
        if "query_evidence" not in reference or "query_evidence" not in record:
            if not same_bytes:
                unverified.append(step + 1)
            continue
        for row, (expected_queries, actual_queries) in enumerate(
                zip(reference["query_evidence"][step], record["query_evidence"][step])):
            for q, (expected, actual) in enumerate(zip(expected_queries, actual_queries), 1):
                for field in ("selected_sha256", "logical_kv_sha256"):
                    if expected[field] != actual[field]:
                        raise ValueError(f"{arm}: {field} differs from aiv at replay {step + 1}, row {row + 1}, Q{q}")
                reordered += expected["topk_order_sha256"] != actual["topk_order_sha256"]
                moved += expected["physical_slots_sha256"] != actual["physical_slots_sha256"]
            if reference["cache_evidence"][step][row] != record["cache_evidence"][step][row]:
                raise ValueError(f"{arm}: live cache token/KV digest differs from aiv at replay {step + 1}, row {row + 1}")
    has_details = "query_evidence" in reference and "query_evidence" in record
    return dict(raw_digest_diff_replays=raw_diffs, unverified_legacy_replays=unverified,
                reordered_queries=reordered if has_details else None,
                remapped_queries=moved if has_details else None)


def compare(records):
    if tuple(r["arm"] for r in records) != ARMS:
        raise ValueError(f"Expected ordered arms {ARMS}")
    first = records[0]
    timings = {r["arm"]: validate_record(r, first) for r in records}
    output_checks = {r["arm"]: compare_outputs(first, r) for r in records[1:]}
    verified = all(not evidence["unverified_legacy_replays"] for evidence in output_checks.values())
    return dict(identity=first["identity"], reads=first["reads"], checked_per_arm=CALLS, timing=timings,
                saved_mean_us={arm: timings["aiv"]["mean_us"] - timings[arm]["mean_us"] for arm in ARMS[1:]},
                ccu_fixed_minus_ccu_us=timings["ccu-fixed"]["mean_us"] - timings["ccu"]["mean_us"],
                output_checks=output_checks, per_arm_correctness="PASS",
                logical_output_match="MATCH" if verified else "UNVERIFIED_LEGACY",
                correctness="PASS" if verified else "INCONCLUSIVE")


def validate_schedule(record):
    settings = Probe(record["arm"])
    expected = {"chunk_rows": settings.chunk_rows, "producer_aics": settings.producer_aics,
                "prime_waves": settings.prime_waves if settings.uses_ccu else None}
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{settings.arm}: expected {key}={value}")
    for name in ("resolver_lookahead", "prepared_addresses", "early_resolver_wait", "worker_lookahead",
                 "split_first", "rolling_cke", "mix_ccu", "fused_tail", "post_ccu", "post_stripe",
                 "post_chain", "post_rotate", "combined_reset", "fast_publish", "post_aligned",
                 "post_overlap", "post_gsa8", "post_pivot", "post_stream", "direct_join"):
        if record.get(name, False) is not getattr(settings, name):
            raise ValueError(f"{settings.arm}: unexpected {name} mode")
    for name, default in (("stripe_block", 0), ("post_credit", 16), ("post_ahead", 0)):
        if type(record.get(name, default)) is not int or record.get(name, default) != getattr(settings, name):
            raise ValueError(f"{settings.arm}: unexpected {name}")
    if "query_evidence" not in record or "cache_evidence" not in record:
        raise ValueError(f"{settings.arm}: optimization requires per-query and live cache evidence")


def compare_optimization(records):
    if tuple(record["arm"] for record in records) != OPTIMIZE_ARMS:
        raise ValueError(f"Expected ordered optimization arms {OPTIMIZE_ARMS}")
    reference = records[0]
    timings = {r["arm"]: validate_record(r, reference) for r in records}
    for record in records:
        validate_schedule(record)
    evidence = {r["arm"]: compare_outputs(reference, r) for r in records[1:]}
    comparisons = {}
    for arm in CHUNK_ROWS:
        item = timings[arm]
        comparisons[arm] = dict(
            versus_aiv_mean_saved_us=timings["aiv"]["mean_us"] - item["mean_us"],
            versus_aiv_p50_saved_us=timings["aiv"]["p50_us"] - item["p50_us"],
            versus_ccu_mean_saved_us=timings["ccu"]["mean_us"] - item["mean_us"],
            versus_ccu_p50_saved_us=timings["ccu"]["p50_us"] - item["p50_us"])
    return dict(identity=reference["identity"], timing=timings, reads=reference["reads"],
                output_checks=evidence, comparison=comparisons, correctness="PASS",
                # Ordered decisions for diagnosing the net cost of splitting, overlap and priming.
                split_cost_mean_us=timings["ccu-serial4"]["mean_us"] - timings["ccu"]["mean_us"],
                overlap_saved_mean_us=timings["ccu-serial4"]["mean_us"] - timings["ccu-overlap4"]["mean_us"],
                prime_saved_mean_us=timings["ccu-overlap4"]["mean_us"] - timings["ccu-overlap4-prime2"]["mean_us"],
                resolver_room_saved_mean_us=(timings["ccu-overlap4"]["mean_us"]
                                             - timings["ccu-overlap4-resolver2"]["mean_us"]),
                beat_aiv=[arm for arm, d in comparisons.items()
                          if d["versus_aiv_mean_saved_us"] > 0 and d["versus_aiv_p50_saved_us"] > 0],
                beat_original_ccu=[arm for arm, d in comparisons.items()
                                   if d["versus_ccu_mean_saved_us"] > 0 and d["versus_ccu_p50_saved_us"] > 0])


def compare_audit(records, expected_arms=AUDIT_ARMS):
    by_key = {r["audit_key"]: r for r in records}
    if len(records) != len(expected_arms) or set(by_key) != set(expected_arms):
        raise ValueError(f"Expected audit arms {list(expected_arms)}, got {list(by_key)}")
    old_aiv = by_key["historical-aiv"]
    fast = expected_arms == FAST_CCU_ARMS
    if fast and tuple(by_key) != FAST_CCU_ARMS:
        raise ValueError("Expected ordered fast CCU audit arms")
    current = next(by_key[key] for key in expected_arms if not key.startswith("historical-"))
    reference_source = current["operator_source"]
    if reference_source["revision"] != current["identity"]["harness_revision"]:
        raise ValueError("Current operator was not built from the audit harness revision")
    # Fast comparisons pin the W64 and queue geometry directly, without
    # building or executing the old CCU operator.
    reference_ready = (dict(wave_reads=64, sq_wqe_blocks=512, sq_depth=128, cq_depth=256,
                            workers=7, aiv_cores=2, mode="loop", resolver="aiv", pipeline=1, prime_waves=8)
                       if fast else by_key["historical-ccu"].get("ccu_ready"))
    timings, outputs, binaries = {}, {}, {}
    for key in expected_arms:
        record = by_key[key]
        historical = key.startswith("historical-")
        arm = key.removeprefix("historical-")
        source = record["operator_source"]
        binary = record["identity"]["library_sha256"]
        expected_source = HISTORICAL[arm] if historical else (reference_source["revision"], reference_source["tree"])
        if (record["arm"] != arm or (source["revision"], source["tree"]) != expected_source
                or not is_digest(source["source_sha256"]) or not is_digest(source["builder_sha256"])
                or source["builder_sha256"] != reference_source["builder_sha256"]
                or (not historical and source != reference_source)
                or not is_digest(binary) or (not historical and binary != current["identity"]["library_sha256"])):
            raise ValueError(f"{key}: incorrect operator source, build helper or library digest")
        for name in ("sdk_kernel_sha256", "sdk_module_sha256", "sdk_put_sha256", "operands_sha256", "harness_sha256"):
            if not is_digest(record["identity"][name]):
                raise ValueError(f"{key}: invalid identity.{name}")
        validate_schedule(record)
        validate_audit_ready(record, reference_ready)
        timings[key] = validate_record(record, old_aiv, different_operator=True)
        outputs[key] = compare_outputs(old_aiv, record)
        binaries[key] = dict(**source, library_sha256=binary, library_path=record.get("operator_library_path"))
    before_after = {}
    for arm in HISTORICAL:
        if arm not in timings or "historical-" + arm not in timings:
            continue
        before, after = timings["historical-" + arm], timings[arm]
        before_after[arm] = {metric: dict(before=before[metric], after=after[metric],
                                          saved=before[metric] - after[metric]) for metric in ("mean_us", "p50_us")}
    target = {}
    baselines = ("aiv",) if fast else ("aiv", "ccu")
    for arm in (key for key in expected_arms if not key.startswith("historical-")):
        deltas = {baseline: {metric: timings["historical-" + baseline][metric] - timings[arm][metric]
                             for metric in ("mean_us", "p50_us")} for baseline in baselines}
        target[arm] = deltas
    wins = {baseline: [arm for arm, vs in target.items() if arm != "aiv"
                       and all(delta > 0 for delta in vs[baseline].values())] for baseline in baselines}
    ccu_wins = {} if fast else dict(beat_historical_ccu=wins["ccu"],
                                    beat_both_historical_baselines=[arm for arm in wins["aiv"] if arm in wins["ccu"]])
    identity = {k: v for k, v in old_aiv["identity"].items() if k != "library_sha256"}
    return dict(correctness="PASS", logical_output_match="MATCH", timing=timings, identity=identity,
                reads=old_aiv["reads"], operators=binaries, output_checks=outputs, before_after=before_after,
                ccu_ready={key: by_key[key]["ccu_ready"] for key in expected_arms if by_key[key]["arm"] != "aiv"},
                target_deltas=target, beat_historical_aiv=wins["aiv"], **ccu_wins)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run")
    run.add_argument("--arm", choices=(*ARMS, *CHUNK_ROWS, *CAUSE_CHUNKS, "ccu-wave32",
                                      *PERSISTENT_CANDIDATES, *OPTIMIZED_GROUPS, *TARGETED_CANDIDATES,
                                      *SPLIT_FIRST_CANDIDATES, *MIX_CCU_CANDIDATES, *POST_CCU_PAIRS, *POST_CCU_STRIPED,
                                      *POST_OPTIMIZED_CHAINS), required=True)
    run.add_argument("--snapshot", type=Path, required=True)
    run.add_argument("--group", choices=(4, 7), type=int, required=True)
    run.add_argument("--batch", choices=(20,), type=int, required=True)
    run.add_argument("--kvaf-root", type=Path, required=True)
    run.add_argument("--peer", required=True)
    run.add_argument("--device", type=int, default=0)
    run.add_argument("--physical-device", type=int, help="Expected physical NPU behind --device")
    run.add_argument("--donor-phase", choices=range(4), type=int, default=2)
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--diagnostics", action="store_true")
    run.add_argument("--root-cause", action="store_true")
    run.add_argument("--persistent-suite", action="store_true")
    suite = run.add_mutually_exclusive_group()
    for name in FOCUSED_SUITES:
        suite.add_argument(f"--{name}", action="store_true")
    run.add_argument("--cpu-pull-seed", action="store_true", help="Stage DDR through the supervised local CPU peer before opening GET queues")
    run.add_argument("--audit-root", type=Path)
    run.add_argument("--audit-log", type=Path, help="existing log containing this worker's KVAF READY line")
    run.add_argument("--historical", action="store_true")
    prepare = sub.add_parser("prepare-audit")
    prepare.add_argument("directory", type=Path)
    prepare.add_argument("--targeted", action="store_true")
    prepare.add_argument("--fast-ccu", action="store_true")
    prebuild = sub.add_parser("prebuild-post")
    prebuild.add_argument("directory", type=Path)
    prebuild.add_argument("build_dir", type=Path)
    prebuild.add_argument("soc")
    prebuild.add_argument("--fast-ccu", action="store_true")
    audit = sub.add_parser("compare-audit")
    audit.add_argument("records", type=Path, nargs=len(AUDIT_ARMS))
    audit.add_argument("--out", type=Path, required=True)
    report = sub.add_parser("compare")
    report.add_argument("records", type=Path, nargs=3)
    report.add_argument("--out", type=Path)
    report.add_argument("--require-logical-match", action="store_true")
    optimize = sub.add_parser("compare-optimization")
    optimize.add_argument("records", type=Path, nargs=len(OPTIMIZE_ARMS))
    optimize.add_argument("--out", type=Path, required=True)
    cause = sub.add_parser("compare-root-cause")
    cause.add_argument("records", type=Path, nargs=len(CAUSE_ARMS))
    cause.add_argument("--out", type=Path, required=True)
    persist = sub.add_parser("compare-persistent")
    persist.add_argument("records", type=Path, nargs=len(PERSISTENT_ARMS))
    persist.add_argument("--out", type=Path, required=True)
    optimized = sub.add_parser("compare-optimized")
    optimized.add_argument("records", type=Path, nargs=len(OPTIMIZED_ARMS))
    optimized.add_argument("--out", type=Path, required=True)
    for name, arms in FOCUSED_SUITES.items():
        focused = sub.add_parser(f"compare-{name}")
        focused.add_argument("records", type=Path, nargs="+" if name == "post-ccu" else len(arms))
        focused.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prebuild-post":
        prebuild_post(args.directory, args.build_dir, args.soc, fast_ccu=args.fast_ccu)
        return
    if args.command == "prepare-audit":
        print(f"AUDIT_SOURCE current={prepare_audit(args.directory, targeted=args.targeted, fast_ccu=args.fast_ccu)} directory={args.directory}")
        return
    if args.command == "run":
        key = ("historical-" if args.historical else "") + args.arm
        for name, arms in FOCUSED_SUITES.items():
            if getattr(args, name.replace("-", "_")) and (key not in arms or not args.persistent_suite
                                                         or not args.audit_root or not args.audit_log):
                parser.error(f"--{name} requires a matching arm, --persistent-suite, --audit-root and --audit-log")
        if args.arm in BANK_ORDERS and not (args.bank_ccu or args.fast_ccu):
            parser.error("Bank candidates require --bank-ccu")
        if args.arm in FAST_ORDERS and not args.fast_ccu:
            parser.error("Fast candidates require --fast-ccu")
        if args.bank_ccu or args.fast_ccu:
            args.stripe_ccu = True
        if args.arm in STRIPE_CCU_ORDERS and not args.stripe_ccu:
            parser.error("Stripe candidates require --stripe-ccu")
        if args.stripe_ccu:
            args.stream_ccu = True  # Same SDK and validation controls after checking suite membership.
        if args.arm in STREAM_CCU_CANDIDATES and not args.stream_ccu:
            parser.error("Stream candidates require --stream-ccu")
        if args.arm in SCALE_CCU_CANDIDATES and not (args.scale_ccu or args.stream_ccu):
            parser.error("Scale candidates require --scale-ccu or --stream-ccu")
        if args.arm in FLOW_CCU_CANDIDATES and not (args.flow_ccu or args.scale_ccu):
            parser.error("Flow candidates require --flow-ccu or --scale-ccu")
        if args.flow_ccu or args.scale_ccu or args.stream_ccu:
            args.post_ccu = True
        if args.mix_ccu or args.post_ccu:
            if (args.physical_device not in range(8) or args.device != 0
                    or str(args.physical_device) != os.getenv("ASCEND_RT_VISIBLE_DEVICES")):
                parser.error("MIX and Post CCU require a single visible --physical-device at logical device 0")
        if args.arm in TARGETED_CANDIDATES and not args.targeted:
            parser.error("Targeted CCU candidates require --targeted")
        if args.arm in SPLIT_FIRST_CANDIDATES and not (args.split_first or args.mix_ccu):
            parser.error("Split-first candidates require --split-first or --mix-ccu")
        if args.arm in MIX_CCU_CANDIDATES and not (args.mix_ccu or args.post_ccu):
            parser.error("MIX CCU candidates require --mix-ccu or --post-ccu")
        if args.arm in (*POST_CCU_PAIRS, *POST_CCU_STRIPED) and not args.post_ccu:
            parser.error("Post CCU candidates require --post-ccu")
        if args.arm in OPTIMIZED_GROUPS and not args.persistent_suite:
            parser.error("Optimized CCU arms require --persistent-suite")
        if args.audit_root is not None and args.arm != "aiv" and args.audit_log is None:
            parser.error("A CCU audit run requires --audit-log to record its actual transport settings")
        if args.historical and (args.audit_root is None or args.arm not in HISTORICAL):
            parser.error("--historical requires --audit-root and a pinned AIV, CCU or overlap4 control")
        run_case(args)
        return
    try:
        records = [json.loads(path.read_text()) for path in args.records]
        suite_name = args.command.removeprefix("compare-")
        if suite_name in FOCUSED_SUITES:
            from b16_targeted_report import targeted_report, print_targeted_report
            arms = FOCUSED_SUITES[suite_name]
            if (suite_name == "post-ccu" and len(records) == len(POST_CCU_LEGACY_ARMS)
                    and all("post_aligned" not in r for r in records)):
                arms = POST_CCU_LEGACY_ARMS
            result = compare_audit(records, arms)
            report = targeted_report(result, {r["audit_key"]: r for r in records},
                                     split_first=suite_name == "split-first", mix_ccu=suite_name == "mix-ccu",
                                     post_ccu=suite_name == "post-ccu", flow_ccu=suite_name == "flow-ccu",
                                     scale_ccu=suite_name == "scale-ccu", stream_ccu=suite_name == "stream-ccu",
                                     stripe_ccu=suite_name == "stripe-ccu", bank_ccu=suite_name == "bank-ccu",
                                     fast_ccu=suite_name == "fast-ccu")
            if suite_name in ("stream-ccu", "stripe-ccu", "bank-ccu", "fast-ccu"):
                from b16_ccu_tuning import print_tuning, tune
                report["tuning"] = tune(report, {r["audit_key"]: r for r in records}, args.out.parent / "confirm")
            atomic_json(args.out, {"audit": result, suite_name.replace("-", "_"): report})
            print_targeted_report(report)
            if suite_name in ("stream-ccu", "stripe-ccu", "bank-ccu", "fast-ccu"):
                print_tuning(report["tuning"])
            return
        if args.command in ("compare-persistent", "compare-optimized"):
            from b16_persistent_report import persistent_report, print_persistent_report
            result = compare_audit(records, OPTIMIZED_ARMS if args.command == "compare-optimized" else PERSISTENT_ARMS)
            report = persistent_report(result, {r["audit_key"]: r for r in records})
            atomic_json(args.out, dict(audit=result, persistent=report))
            print_persistent_report(report)
        elif args.command == "compare-root-cause":
            from b16_cause_report import root_cause_report, print_root_cause
            result = compare_audit(records, CAUSE_ARMS)
            report = root_cause_report(result, {r["audit_key"]: r for r in records})
            atomic_json(args.out, dict(audit=result, root_cause=report))
            print_root_cause(report)
        elif args.command == "compare-audit":
            result = compare_audit(records)
            atomic_json(args.out, result)
            for arm, data in result["before_after"].items():
                print(f"BEFORE_AFTER arm={arm} " + " ".join(
                    f"{label}_{metric}={value:.2f}" for metric, values in data.items() for label, value in values.items()))
            for arm, data in result["target_deltas"].items():
                print(f"AUDIT_TARGET arm={arm} " + " ".join(
                    f"historical_{baseline}_minus_current_{metric}={value:.2f}"
                    for baseline, values in data.items() for metric, value in values.items()))
        if args.command in ("compare-audit", "compare-root-cause", "compare-persistent", "compare-optimized"):
            print("TARGET metric=mean_and_p50 references=1ad360fc_aiv,3fbf689b_ccu beat_both="
                  + (",".join(result["beat_both_historical_baselines"]) or "NONE")
                  + " beat_historical_aiv=" + (",".join(result["beat_historical_aiv"]) or "NONE")
                  + " beat_historical_ccu=" + (",".join(result["beat_historical_ccu"]) or "NONE")
                  + " logical_output_match=MATCH correctness=PASS")
            return
        if args.command == "compare-optimization":
            result = compare_optimization(records)
            atomic_json(args.out, result)
            for arm, values in result["comparison"].items():
                print(f"OPTIMIZATION arm={arm} " + " ".join(f"{k}={v:.2f}" for k, v in values.items()))
            print(f"ABLATION split_cost_mean_us={result['split_cost_mean_us']:.2f} "
                  f"overlap_saved_mean_us={result['overlap_saved_mean_us']:.2f} "
                  f"prime_saved_mean_us={result['prime_saved_mean_us']:.2f} "
                  f"resolver_room_saved_mean_us={result['resolver_room_saved_mean_us']:.2f}")
            print("TARGET metric=mean_and_p50 beat_aiv=" + (",".join(result["beat_aiv"]) or "NONE")
                  + " beat_original_ccu=" + (",".join(result["beat_original_ccu"]) or "NONE")
                  + " logical_output_match=MATCH correctness=PASS")
            return
        result = compare(records)
    except (KeyError, TypeError, ValueError, OSError) as exc:
        raise SystemExit(f"COMPARE FAILED: {exc}") from exc
    if args.out:
        atomic_json(args.out, result)
    for arm, checks in result["output_checks"].items():
        if checks["raw_digest_diff_replays"]:
            print(f"OUTPUT_CHECK arm={arm} raw_digest_diff_replays={checks['raw_digest_diff_replays']} "
                  f"unverified_legacy_replays={checks['unverified_legacy_replays']} "
                  f"reordered_queries={checks['reordered_queries']} remapped_queries={checks['remapped_queries']}")
    print(f"COMPARE reads={result['reads']} checked_per_arm={CALLS} "
          f"aiv_minus_ccu_fixed_us={result['saved_mean_us']['ccu-fixed']:.2f} "
          f"aiv_minus_ccu_us={result['saved_mean_us']['ccu']:.2f} "
          f"ccu_fixed_minus_ccu_us={result['ccu_fixed_minus_ccu_us']:.2f} "
          f"per_arm_correctness=PASS logical_output_match={result['logical_output_match']} "
          f"correctness={result['correctness']}", flush=True)
    if args.require_logical_match and result["logical_output_match"] != "MATCH":
        raise SystemExit(3)


if __name__ == "__main__":
    main()
