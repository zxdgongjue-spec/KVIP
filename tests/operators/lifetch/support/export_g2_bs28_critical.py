# SPDX-License-Identifier: Apache-2.0
"""Keep full operands for the two observed slow G2 BS28 donors in one bounded NPZ."""
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from export_four_rank_critical_rows import read_row
from export_g2_bs28_li import DEFAULT_ARCHIVE, FIELDS, NAME, ORIGIN, SEQUENCE, digest, find_bank, physical_arrays

DONORS = [5, 8]
LIMIT = 30_000_000
TARGET = "B24-NPU4-G2-BS28-critical-5-8.npz"


def from_cache(path, ident):
    with np.load(path, allow_pickle=False) as data:
        meta = json.loads(str(data["manifest"]))
        rows = data["rows"].tolist()
        if (meta.get("group") != 2 or meta.get("history") != ident["physical_history"]
                or meta.get("native") != ORIGIN or meta.get("sequence_sha256", {}).get("28") != SEQUENCE
                or meta.get("donor_rows", {}).get("28") != ident["donor_rows"]
                or meta.get("rows") != rows or len(set(rows)) != len(rows)
                or not set(DONORS).issubset(rows)):
            return None
    tables = {"rows": np.asarray(DONORS, dtype="<i4")}
    with zipfile.ZipFile(path) as archive:
        for name in FIELDS:
            slices = []
            for donor in DONORS:
                with archive.open(name + ".npy") as stream:
                    slices.append(read_row(stream, rows.index(donor), len(rows)))
            tables[name] = np.concatenate(slices)
    return tables


def get_inputs(root, ident):
    work = root.parents[1]
    for path in (work / NAME, *sorted(work.glob("four-rank-full-li.*/g2-full-li.npz"))):
        if path.is_file():
            tables = from_cache(path, ident)
            if tables is not None:
                return tables
    bank, _ = find_bank(root, 2, {28: ident})
    return dict(physical_arrays(bank, DONORS))


def publish(tables, ident, destination, donors=DONORS, limit=LIMIT):
    if tables["rows"].tolist() != donors or tables["keys"].shape != (len(donors), 131328, 128):
        raise ValueError("Selected donor IDs or full K dimensions differ from the G2 capture")
    destination = Path(destination)
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        pending = Path(temp) / destination.name
        for codec in (zipfile.ZIP_DEFLATED, zipfile.ZIP_LZMA):
            meta = dict(format=1, group=2, history=131328, native=ORIGIN, rows=donors,
                        sequence_sha256={"28": SEQUENCE}, donor_rows={"28": ident["donor_rows"]},
                        slots={str(d): [i for i, x in enumerate(ident["donor_rows"]) if x == d] for d in donors})
            with zipfile.ZipFile(pending, "w", codec, compresslevel=6) as arc:
                for key, arr in {**tables, "manifest": np.array(json.dumps(meta))}.items():
                    with arc.open(key+".npy", "w") as f:
                        np.lib.format.write_array(f, np.ascontiguousarray(arr) if arr.ndim else arr, allow_pickle=False)
            if pending.stat().st_size <= limit:
                break
        else:
            raise ValueError(f"Both lossless encodings exceed {limit} bytes. No file published.")
        with np.load(pending, allow_pickle=False) as checked:
            if set(checked.files) != {"rows", *FIELDS, "manifest"} or json.loads(str(checked["manifest"])) != meta:
                raise ValueError("Invalid archive fields or manifest")
            for k, original in tables.items():
                actual = checked[k]
                if actual.dtype != original.dtype or actual.shape != original.shape or actual.tobytes() != original.tobytes():
                    raise ValueError(f"Round-trip verification failed for {k}")
        pending.chmod(0o644)
        checksum = digest(pending)
        os.replace(pending, destination)
    if destination.stat().st_size > limit or digest(destination) != checksum:
        raise OSError("Published file does not match the verified package")
    return destination.stat().st_size, checksum


def main():
    root = DEFAULT_ARCHIVE.resolve(strict=True)
    packed = json.loads((root/"g2/bs28/block1/fused/packed_result.json").read_bytes())
    ident = packed["identity"]
    slots = [[i for i, x in enumerate(ident["donor_rows"]) if x == d] for d in DONORS]
    if (packed["correctness"] != "PASS" or ident["sequence_sha256"] != SEQUENCE
            or (root/"host.txt").read_text().strip() != os.uname().nodename
            or (root/"physical_npu.txt").read_text().strip() != "4"
            or (ident["native"], ident["group"], ident["batch"], ident["physical_npu"], ident["physical_history"])
            != (ORIGIN, 2, 28, 4, 131328) or slots != [[5,20], [8,22]]):
        raise ValueError("G2 BS28 B24 NPU4 capture or row mapping differs")
    path = root.parents[1] / TARGET
    size, sha = publish(get_inputs(root, ident), ident, path)
    print(f"EXPORT_VERIFIED donors=5,8 batch_rows=5,20/8,22 bytes={size} limit={LIMIT} sha256={sha}")
    print(f"RETURN_FILE={path}")


if __name__ == "__main__":
    main()
