# SPDX-License-Identifier: Apache-2.0
"""Return only the missing full G2 donors for the accepted B24 BS28 four-window graph."""
import hashlib
import json
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

from export_four_rank_inputs import DEFAULT_ARCHIVE, ORIGIN, array_digest, find_bank, physical_arrays

SEQUENCE = "930430dca20835ed40ded920c0f9a7bc20a44bd8345acf1a4c832f23bad74827"
KNOWN = (0, 10, 14)
KNOWN_SHA = "d0b3adec96f40904e9d73cd154165073b295e3056838354babd00d3695534f30"
MISSING = [i for i in range(16) if i not in KNOWN]
FIELDS = ("keys", "layout", "key_scale", "address_valid", "score_keys", "score_valid", "query", "weights",
          "query_scale", "query_ends", "tail_bounds", "hot_valid", "lru")
NAME = "B24-NPU4-G2-BS28-LI-930430dc.npz"


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def cached(work, ident):
    for path in sorted(work.glob("four-rank-full-li.*/g2-full-li.npz")):
        sums = path.with_name("SHA256SUMS")
        if not sums.is_file() or f"{digest(path)}  {path.name}" not in sums.read_text().splitlines():
            continue
        with np.load(path, allow_pickle=False) as pack:
            meta = json.loads(str(pack["manifest"]))
            rows = pack["rows"].tolist()
            if (meta["native"] == ORIGIN and meta["group"] == 2 and meta["history"] == 131328
                    and meta["sequence_sha256"].get("28") == SEQUENCE and meta["donor_rows"]["28"] == ident["donor_rows"]
                    and meta["rows"] == rows and len(rows) == len(set(rows)) and set(MISSING).issubset(rows)
                    and set(pack.files) == {"rows", "manifest", *FIELDS}):
                yield pack, [rows.index(d) for d in MISSING]
                return


def select(pack, indices):
    yield "rows", np.array(MISSING, dtype="<i4")
    for name in FIELDS:
        yield name, pack[name][indices]


def write(path, inputs, manifest):
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED, compresslevel=1, allowZip64=True) as archive:
        for name, arr in inputs:
            with archive.open(name + ".npy", "w", force_zip64=True) as f:
                np.lib.format.write_array(f, arr, allow_pickle=False)
        with archive.open("manifest.npy", "w") as f:
            np.lib.format.write_array(f, np.array(json.dumps(manifest)), allow_pickle=False)
    with zipfile.ZipFile(path) as archive:
        if archive.testzip() is not None:
            raise ValueError("Invalid compressed operand data")


def main():
    root = DEFAULT_ARCHIVE.resolve(strict=True)
    work = root.parents[1]
    record = json.loads((root/"g2/bs28/block1/fused/packed_result.json").read_bytes())
    ident = record["identity"]
    if ((root/"host.txt").read_text().strip() != os.uname().nodename or
            (ident["sequence_sha256"], ident["native"], ident["physical_npu"], ident["group"], ident["batch"],
             ident["physical_history"], record["correctness"]) != (SEQUENCE, ORIGIN, 4, 2, 28, 131328, "PASS")):
        raise ValueError("G2 BS28 archive or host differs from the reference")
    meta = dict(format=1, group=2, native=ORIGIN, history=131328, rows=MISSING, already_on_A=list(KNOWN),
                donor_rows={"28":ident["donor_rows"]}, sequence_sha256={"28":SEQUENCE})
    target = work / NAME
    with tempfile.TemporaryDirectory(dir=work, prefix=".g2-export-") as temp:
        pending = Path(temp) / NAME
        for pack, indices in cached(work, ident):
            write(pending, select(pack, indices), meta)
            break
        else:
            bank, _ = find_bank(root, 2, {28:ident})
            if array_digest(physical_arrays(bank, KNOWN)) != KNOWN_SHA:
                raise ValueError("Three existing donor rows differ from A")
            write(pending, physical_arrays(bank, MISSING), meta)
        sha = digest(pending)
        pending.chmod(0o644)
        os.replace(pending, target)
    if digest(target) != sha:
        raise OSError(f"Published file checksum changed {target}")
    print(f"EXPORT_VERIFIED G2 BS28 missing_donors=13 bytes={target.stat().st_size} sha256={sha}")
    print(f"RETURN_FILE={target}")


if __name__ == "__main__":
    main()
