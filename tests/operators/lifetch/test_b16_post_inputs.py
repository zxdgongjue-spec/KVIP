# SPDX-License-Identifier: Apache-2.0
from dataclasses import fields
import hashlib
import json

import numpy as np
import pytest

import b16_post_inputs as inputs
from b16_ccu_probe import digest_arrays, expand_bs20
from workloads import (BASE_ARRAYS, REAL_ARRAYS, SCORE_ARRAYS, ReplayPagePlan, assemble_round,
                       select_series)


def make_series(root, geometry, *, aliases=True):
    """Eight real-format DP archives with distinct keys, shuffled layouts and valid cutoff ties."""
    h, r = geometry["history"], geometry["resident"]
    for dp in range(8):
        folder = root / f"dp{dp}"
        folder.mkdir(parents=True)
        requests = [dict(request_id=f"req-{dp}-{i}", owner=i, query_begin=i*4, query_stop=i*4+4)
                    for i in range(2)]
        rows = np.arange(dp*2, dp*2+2, dtype=np.int32)
        ids = (np.arange(h, dtype=np.int32) + rows[:, None] * 13) % h
        metadata = np.zeros((5, 8), dtype=np.int64)
        metadata[2] = np.arange(8)
        metadata[4].view(np.int32)[:2] = [0, 1]
        slots = np.arange(2 * (h // 128), dtype=np.int32).reshape(2, -1)
        if aliases:
            slots[1, 0] = slots[0, 0]
            slots[0, -1] = -1
        arrays = {name: np.zeros(1, np.uint8) for name in BASE_ARRAYS | REAL_ARRAYS | SCORE_ARRAYS}
        arrays.update({
            "pre.row_owners": np.arange(2, dtype=np.int32),
            "pre.metadata": metadata,
            "pre.logical_ids": ids,
            "pre.hot_valid": np.ones((2, r), np.uint8),
            "pre.address_valid": (slots[np.arange(2)[:, None], ids // 128] >= 0).astype(np.uint8),
            "pre.tail_bounds": np.tile(np.array([h-16, h], np.int32), (2, 1)),
            "pre.query_ends": np.tile(np.arange(h-3, h+1, dtype=np.int32), (2, 1)),
            "pre.lru_slots": np.tile(np.arange(2048, dtype=np.int32), (2, 1)),
            "pre.ddr_page_slots": slots,
            "real.keys": np.broadcast_to(ids[..., None].astype(np.uint8), (2, h, 128)),
            "real.key_scales": ids.astype(np.float32),
            "real.query": np.full((2, 4, 32, 128), dp, np.uint8),
            "real.weights": np.full((2, 4, 32), dp, np.uint16),
            "real.query_scale": np.full((2, 4, 32), dp, np.float32),
            "post.score_keys": np.full((2, 4, h), 0x8000 + dp, np.uint16),
            "post.topk": np.tile(np.arange(2048, dtype=np.int32), (2, 4, 1)),
        })
        archive = folder / "scores.npz"
        np.savez_compressed(archive, **arrays)
        manifest = dict(schema_version=4, kind="kvaf_decode_score_trace", status="complete", content="scores",
                        real_inputs_saved=True, geometry=dict(geometry, batch=2),
                        metadata=dict(capture_real_inputs=True, requests=requests, dp_rank=dp, group=7,
                                      context=dict(round=31, global_decode_confirmed=True)),
                        validation=dict(kind="score_trace_integrity", passed=True),
                        arrays={k: dict(dtype=v.dtype.name, shape=v.shape) for k, v in arrays.items()},
                        archive=dict(file=archive.name, bytes=archive.stat().st_size,
                                     sha256=hashlib.sha256(archive.read_bytes()).hexdigest()))
        (folder / "manifest.json").write_text(json.dumps(manifest))
        series = dict(schema_version=1, kind="kvaf_decode_snapshot_series", status="complete", content="scores",
                      dp_rank=dp, dp_ranks=list(range(8)), batch=2, queries=4, request_owner_signature=requests,
                      completed_rounds=1, expected_rounds=1,
                      rounds=[dict(round_index=1, scheduler_round=31, groups=[dict(group=7, manifest="manifest.json")])])
        (folder / "series.json").write_text(json.dumps(series))


@pytest.fixture
def series(tmp_path, monkeypatch):
    # Keep the full batch and Q4/TopK checks, shrinking just the history and resident capacity.
    geometry = dict(inputs._GEOMETRY, history=2176, resident=2048, output_stride=2176)
    monkeypatch.setattr(inputs, "_GEOMETRY", geometry)
    if not hasattr(hashlib, "file_digest"):  # Older local test interpreters only.
        monkeypatch.setattr(hashlib, "file_digest", lambda f, name: hashlib.new(name, f.read()), raising=False)
    root = tmp_path / "trace"
    make_series(root, geometry)
    return root, tmp_path / "prepared"


def check_original(snapshot, directory):
    source = assemble_round(select_series(snapshot, 7, (1, 1)), 16)
    expected, donors = expand_bs20(source, 2)
    del source
    expected_pages = ReplayPagePlan((expected,))
    replay, actual_donors, pages, digest = inputs.load_post_inputs(directory, snapshot, 7, 2)
    assert donors == actual_donors == [*range(16), 2, 6, 10, 14]
    operands = []
    for field in fields(expected):
        before, after = getattr(expected, field.name), getattr(replay, field.name)
        if isinstance(before, np.ndarray):
            assert isinstance(after, np.memmap) and after.mode == "c"
            assert before.dtype == after.dtype and np.array_equal(before, after), field.name
            operands.append((field.name, before))
        else:
            assert before == after, field.name
    assert np.array_equal(pages.page_indices, expected_pages.page_indices)
    assert pages.page_count == expected_pages.page_count
    assert digest == digest_arrays([*operands, ("pages", expected_pages.page_indices)])
    return replay, pages, digest


def test_streaming_matches_all_sixteen_original_rows_and_four_donors(series, monkeypatch):
    root, directory = series
    ranks = []

    def single_rank(refs, limit):
        assert len(refs) == 1
        ranks.append(refs[0].dp_rank)
        return assemble_round(refs, limit)

    monkeypatch.setattr(inputs, "assemble_round", single_rank)
    inputs.prepare_post_inputs(root, directory)
    assert ranks == list(range(8))
    replay, pages, digest = check_original(root, directory)
    assert pages.page_indices[0, 0] == pages.page_indices[1, 0]
    assert pages.page_indices[2, 0] != pages.page_indices[16, 0]
    assert replay.page_keys[0][-1] is None
    replay.logical_keys[0, 0, 0] ^= 1
    assert inputs.load_post_inputs(directory, root, 7, 2)[3] == digest
    with pytest.raises(FileExistsError):
        inputs.prepare_post_inputs(root, directory)


def test_prepared_inputs_refuse_corruption_and_wrong_context(series):
    root, directory = series
    inputs.prepare_post_inputs(root, directory)
    for args in ((root.parent, 7, 2), (root, 4, 2), (root, 7, 1)):
        with pytest.raises(ValueError, match="snapshot"):
            inputs.load_post_inputs(directory, *args)
    for name, expected in (("logical_score_keys", "operands"), ("pages", "page ordering")):
        view = np.load(directory / f"{name}.npy", mmap_mode="r+")
        view.flat[0] ^= 1
        with pytest.raises(ValueError, match=expected):
            inputs.load_post_inputs(directory, root, 7, 2)
        view.flat[0] ^= 1
    index = directory / "inputs.json"
    record = json.loads(index.read_text())
    record["metadata"]["attributes"]["scheduler_round"] += 1
    index.write_text(json.dumps(record))
    with pytest.raises(ValueError, match="metadata"):
        inputs.load_post_inputs(directory, root, 7, 2)


def test_preparation_still_validates_source_archives(series):
    root, directory = series
    with (root / "dp3/scores.npz").open("ab") as stream:
        stream.write(b"bad")
    with pytest.raises(ValueError, match="archive size/checksum"):
        inputs.prepare_post_inputs(root, directory)
    assert not (directory / "inputs.json").exists()


@pytest.mark.parametrize("filename", ["source.json", "manifest.json"])
def test_preparation_accepts_original_donor_formats(series, filename, monkeypatch):
    root, directory = series
    source = assemble_round(select_series(root, 7, (1, 1)), 16)
    (root / filename).touch()

    def read(path, group):
        assert path == root / filename and group == 7
        return source

    monkeypatch.setattr(inputs, "read_input", read)
    inputs.prepare_post_inputs(root / filename, directory)
    replay, donors, pages, digest = inputs.load_post_inputs(directory, root / filename, 7, 2)
    expected, _ = expand_bs20(source, 2)
    assert replay.page_keys == expected.page_keys and replay.identities == expected.identities
    assert np.array_equal(replay.logical_keys, expected.logical_keys)
