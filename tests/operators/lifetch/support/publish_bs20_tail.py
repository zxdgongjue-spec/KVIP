# SPDX-License-Identifier: Apache-2.0
"""Publish a verified BS20 return file at the shared work root, including past completed runs."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile

GROUPS = (4, 7)
ARMS = ("fixed", "rolling")
DETAILS = ("tail-diagnostic.json", "hbm.txt", "thp.json")
CARDS = {"B20": 7, "B24": 0}
REPORTS = {"summary": "bs20_tail_graph_report.py", "pure-get": "bs20_pure_get_report.py"}


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read_receipt(log):
    lines = log.read_text().splitlines()
    result = [line.removeprefix("RESULT_ROOT=") for line in lines if line.startswith("RESULT_ROOT=")]
    files = [line.removeprefix("RETURN_FILE=") for line in lines if line.startswith("RETURN_FILE=")]
    if len(set(result)) != 1 or len(files) != 1 or not any(
        line.startswith("DIAGNOSTICS_COMPLETE ") and line.endswith(" RESULT_ROOT=" + result[0]) for line in lines
    ):
        raise ValueError(f"Expected one completed diagnostic export in {log}")
    old = re.fullmatch(r"(.+) bytes=(\d+) sha256=([0-9a-f]{64})", files[0])
    if old:
        return Path(result[0]), Path(old[1]), int(old[2]), old[3]
    verified = [m for line in lines if (m := re.fullmatch(
        r"EXPORT_VERIFIED site=B(?:20|24) bytes=(\d+) sha256=([0-9a-f]{64})", line))]
    if len(verified) != 1:
        raise ValueError(f"Missing or ambiguous checksum in {log}")
    return Path(result[0]), Path(files[0]), int(verified[0][1]), verified[0][2]


def members():
    for group in GROUPS:
        for arm in ARMS:
            for name in DETAILS:
                yield f"g{group}/{arm}/{name}"
        for report in REPORTS:
            yield f"g{group}-{report}.json"


def verify_bundle(path, card):
    with tarfile.open(path, "r:gz") as archive:
        entries = archive.getmembers()
        if sorted(m.name for m in entries) != sorted(members()) or not all(m.isfile() and m.size for m in entries):
            raise ValueError(f"Incomplete BS20 bundle in {path}")
        for group in GROUPS:
            for arm in ARMS:
                with archive.extractfile(f"g{group}/{arm}/tail-diagnostic.json") as file:
                    probe = json.load(file)
                ident = probe["identity"]
                if (ident["group"], ident["batch"], ident["physical_npu"], probe["bs20_arm"],
                    probe["correctness"], probe["diagnostic_calls"]) != (group, 20, card, arm, "PASS", 10):
                    raise ValueError(f"Incorrect diagnostic in {path} for G{group}/{arm}")


def assemble(source, scratch, support, archive, quiet):
    with tarfile.open(archive, "w:gz") as out:
        for group in GROUPS:
            cells = [source / f"g{group}" / arm for arm in ARMS]
            for cell in cells:
                for name in DETAILS:
                    out.add(cell / name, arcname=(cell / name).relative_to(source), recursive=False)
            for report, script in REPORTS.items():
                name = f"g{group}-{report}.json"
                output = scratch / name
                subprocess.run([sys.executable, "-B", str(support / script),
                                *(str(cell / "tail-diagnostic.json") for cell in cells),
                                "--output", str(output)], check=True, stdout=subprocess.DEVNULL if quiet else None)
                out.add(output, arcname=name, recursive=False)


def publish(source, work, support, receipt=None):
    work = work.resolve(strict=True)
    match = re.fullmatch(r"bs20-tail-packed-(B20|B24)-([0-9a-f]{40})", source.name)
    if not match or source.parent.resolve() != work / "peer-baseline":
        raise ValueError(f"Unexpected diagnostic result root {source}")
    site, rev = match.groups()
    card = CARDS[site]
    dest = work / f"{site}-NPU{card}-BS20-tail-clock-pure-get-{rev[:8]}.tar.gz"
    with tempfile.TemporaryDirectory(dir=work, prefix=".bs20-export-") as tmp:
        scratch = Path(tmp)
        pending = scratch / "bundle.tar.gz"
        original = None
        if receipt:
            old, size, expected = receipt
            for file in (dest, old):
                if file.is_file() and file.stat().st_size == size and digest(file) == expected:
                    original = file
                    break
        if original is None:
            assemble(source, scratch, support, pending, quiet=receipt is not None)
        else:
            shutil.copyfile(original, pending)
        verify_bundle(pending, card)
        actual = digest(pending)
        if original is not None and actual != expected:
            raise ValueError("Copied bundle differs from the completed run's receipt")
        pending.chmod(0o644)
        os.replace(pending, dest)
        if digest(dest) != actual:
            raise OSError(f"Published file failed checksum verification: {dest}")
    print(f"EXPORT_VERIFIED site={site} bytes={dest.stat().st_size} sha256={actual}")
    print(f"RETURN_FILE={dest}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--recover", type=Path, metavar="RUN_LOG")
    mode.add_argument("--source", type=Path, metavar="RESULT_ROOT")
    args = parser.parse_args()
    if args.recover:
        log = args.recover.resolve(strict=True)
        source, old, size, sha = read_receipt(log)
        support = log.parent / "src/tests/operators/lifetch/support"
        publish(source, log.parent.parent, support, (old, size, sha))
    else:
        source = args.source.resolve(strict=True)
        publish(source, source.parent.parent, Path(__file__).resolve().parent)


if __name__ == "__main__":
    main()
