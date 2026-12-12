# SPDX-License-Identifier: Apache-2.0
"""Prepare one file-backed G7 BS20 replay for all Post CCU workers on this run."""

import argparse
from dataclasses import fields
import hashlib
import json
import mmap
from pathlib import Path

import numpy as np

from b16_ccu_probe import digest_arrays, read_input
from reporting import atomic_json
from workloads import BLOCK, ReplayPagePlan, ReplayRound, assemble_round, select_series


_GEOMETRY = dict(heads=32, history=131328, resident=16384, token_bytes=656, output_stride=16896)
_DONORS = [*range(16), 2, 6, 10, 14]
_ATTRIBUTES = {"source_round", "scheduler_round", "geometry", "identities", "page_keys", "source_paths"}
_ARRAYS = tuple(f.name for f in fields(ReplayRound) if f.name not in _ATTRIBUTES)


def _parts(snapshot):
    base = snapshot.parent if snapshot.is_file() else snapshot
    if (base / "source.json").exists() or (base / "manifest.json").exists():
        yield read_input(snapshot, 7)
        return
    refs = select_series(base, 7, (1, 1))
    if [r.dp_rank for r in refs] != list(range(8)):
        raise ValueError("Expected eight captured DP ranks")
    for ref in refs:
        # Includes archive checksum, executable input checks and TopK validation.
        yield assemble_round((ref,), 16)


def _write_rows(directory, name, array, first, size):
    path = directory / (name + ".npy")
    shape = (len(_DONORS), *array.shape[1:])
    target = np.lib.format.open_memmap(path, mode="r+" if first else "w+", dtype=array.dtype, shape=shape)
    if len(array) != size or target.shape != shape or target.dtype != array.dtype:
        raise ValueError(f"Inconsistent donor shape or dtype for {name}")
    for dest, row in enumerate(_DONORS):
        if first <= row < first + size:
            target[dest] = array[row - first]
    target.flush()


def _metadata_digest(metadata):
    return hashlib.sha256(json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _mapped_replay(directory, attributes):
    values = dict(attributes)
    values["identities"] = tuple(map(tuple, values["identities"]))
    values["source_paths"] = tuple(values["source_paths"])
    values["page_keys"] = tuple(tuple(None if k is None else tuple(k) for k in row)
                                for row in values["page_keys"])
    # Private mappings let torch.from_numpy use these arrays without allowing
    # an individual worker to mutate a subsequent arm's inputs.
    for name in _ARRAYS:
        values[name] = np.load(directory / (name + ".npy"), mmap_mode="c", allow_pickle=False)
    replay = ReplayRound(**values)
    pages = ReplayPagePlan((replay,))
    def operands():
        for name in _ARRAYS:
            value = values[name]
            yield name, value
            # At this point digest_arrays has consumed this fresh, unmodified
            # mapping. Drop its clean pages before the peer allocates DDR.
            mapping = getattr(value, "_mmap", None)
            if hasattr(mapping, "madvise") and hasattr(mmap, "MADV_DONTNEED"):
                try:
                    mapping.madvise(mmap.MADV_DONTNEED)
                except (OSError, ValueError):
                    pass  # Optional hint. Integrity checks are identical without it.
        yield "pages", pages.page_indices

    return replay, pages, digest_arrays(operands())


def prepare_post_inputs(snapshot, directory):
    snapshot, directory = Path(snapshot).resolve(), Path(directory)
    directory.mkdir(parents=True, exist_ok=False)
    identities, page_keys, paths = [], [], []
    geometry = scheduler_round = None
    for part in _parts(snapshot):
        first, size = len(identities), part.geometry["batch"]
        if not first:
            scheduler_round = part.scheduler_round
            geometry = dict(part.geometry, batch=20)
        if (part.source_round != 1 or part.scheduler_round != scheduler_round
                or dict(part.geometry, batch=20) != geometry
                or any(part.geometry.get(k) != v for k, v in _GEOMETRY.items())
                or not 0 < size <= 16 - first or len(part.identities) != size or len(part.page_keys) != size
                or any(len(row) != _GEOMETRY["history"] // BLOCK for row in part.page_keys)
                or part.query_ends.shape != (size, 4) or not np.all(np.diff(part.query_ends, axis=1) == 1)):
            raise ValueError("Expected aligned G7 Q4 donor geometry and scheduler round")
        for name in _ARRAYS:
            _write_rows(directory, name, getattr(part, name), first, size)
        identities.extend(part.identities)
        page_keys.extend(part.page_keys)
        paths.extend(part.source_paths)
        del part
    if len(identities) != 16 or len(set(identities)) != 16:
        raise ValueError("Expected 16 distinct G7 donor requests")

    # As in expand_bs20, retain aliases within a bank, never across banks.
    attributes = dict(source_round=1, scheduler_round=scheduler_round,
                      geometry=geometry, source_paths=paths,
                      identities=[(i // 16, *identities[row]) for i, row in enumerate(_DONORS)],
                      page_keys=[[None if key is None else (i // 16, *key) for key in page_keys[row]]
                                 for i, row in enumerate(_DONORS)])
    replay, pages, digest = _mapped_replay(directory, attributes)
    np.save(directory / "pages.npy", pages.page_indices, allow_pickle=False)
    metadata = dict(snapshot=str(snapshot), group=7, phase=2, donors=_DONORS, attributes=attributes,
                    operands_sha256=digest, page_count=pages.page_count)
    atomic_json(directory / "inputs.json", dict(metadata=metadata, metadata_sha256=_metadata_digest(metadata)))
    size = sum(getattr(replay, name).nbytes for name in _ARRAYS)
    print(f"POST_INPUTS_READY group=7 phase=2 batch=20 pages={pages.page_count} bytes={size} "
          f"operands_sha256={digest} directory={directory}", flush=True)


def load_post_inputs(directory, snapshot, group, phase):
    directory = Path(directory)
    index = json.loads((directory / "inputs.json").read_text())
    metadata = index["metadata"]
    if _metadata_digest(metadata) != index["metadata_sha256"]:
        raise ValueError("Post input metadata checksum differs")
    if (metadata["snapshot"] != str(Path(snapshot).resolve()) or metadata["group"] != group or group != 7
            or metadata["phase"] != phase or phase != 2 or metadata["donors"] != _DONORS):
        raise ValueError("Post input snapshot, group or donor phase differs")
    replay, pages, digest = _mapped_replay(directory, metadata["attributes"])
    indices = np.load(directory / "pages.npy", mmap_mode="c", allow_pickle=False)
    if (pages.page_count != metadata["page_count"] or indices.dtype != pages.page_indices.dtype
            or not np.array_equal(indices, pages.page_indices)):
        raise ValueError("Post input page ordering differs")
    if digest != metadata["operands_sha256"]:
        raise ValueError("Post input operands checksum differs")
    return replay, metadata["donors"], pages, digest


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("snapshot", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    prepare_post_inputs(args.snapshot, args.directory)
