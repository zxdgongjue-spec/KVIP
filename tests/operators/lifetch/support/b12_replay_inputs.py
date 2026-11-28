# SPDX-License-Identifier: Apache-2.0
"""Transfer only the five captured replay inputs between validation hosts."""

import argparse
import hashlib
import io
import json
from os.path import normpath
from pathlib import Path, PurePosixPath
import shutil
import tarfile
import tempfile

from large_batch_input import FrozenRound, GROUPS, input_digest, read_source
from workloads import ReplayPagePlan, checked_path


INDEX = "bundle.json"
DESTINATION = "b12-replay-inputs"
TENSORS = (
    "pre.metadata", "pre.logical_ids", "pre.hot_valid", "pre.addresses", "pre.lru_slots",
    "pre.query_ends", "pre.tail_bounds", "pre.keys", "pre.key_scales", "pre.query",
    "pre.query_scale", "pre.weights", "post.score_keys", "post.logical_output",
)
PREPARED_HASH = {
    10: "503ec4a68022e61f29e0fe69ae8ebb48f647dee24ac04b142f947684973c1e4f",
    4: "5ec2a3afec547b312a092928682fa15553f293c153ed3da8d88e84c9d11ff4a3",
    17: "c5d461f834ad97bb28b828b3468a7322056e841c64dd91f11e5cc3fc526da274",
    7: "e444e32559b4b59e98d41ea2e2ff31965441706c9d9f75ab8e1fab9b357f0989",
    2: "86b35676301c9497a36f99710d0f8779d1bf532830995597d1aee65f2def2c78",
}


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def source_files(root, group):
    root = root.resolve()
    inputs, refs = read_source(root, group, 1)
    digest = input_digest(inputs, ReplayPagePlan(FrozenRound(inputs, refs)), list(range(16)))
    manifest = root / "manifest.json"
    header = json.loads(manifest.read_bytes()) if manifest.is_file() else {}
    if header.get("metadata", {}).get("merged_from"):
        payloads = header["tensors"]
        files = {"manifest.json": checked_path(root, "manifest.json")}
        for key in TENSORS:
            name = payloads[key]["file"]
            if Path(name).is_absolute():
                raise ValueError(f"Nonportable G{group} tensor path: {name}")
            files[normpath(name)] = checked_path(root, name)
        return "merged", digest, files
    files = {}
    for ref in refs:
        manifest = ref.manifest_path
        dp = f"dp{ref.dp_rank}"
        series = checked_path(root, f"{dp}/series.json")
        entries = json.loads(series.read_bytes())["rounds"][0]["groups"]
        row, = (entry for entry in entries if entry["group"] == group)
        payload = json.loads(manifest.read_bytes())["archive"]["file"]
        if Path(row["manifest"]).is_absolute() or Path(payload).is_absolute():
            raise ValueError(f"Nonportable G{group} DP{ref.dp_rank} capture path")
        logical_manifest = Path(dp) / row["manifest"]
        files[f"{dp}/series.json"] = series
        files[normpath(logical_manifest)] = checked_path(root, logical_manifest)
        files[normpath(logical_manifest.parent / payload)] = checked_path(manifest.parent, payload)
    return "prepared", digest, files


def export(work, sources, hashes):
    index = dict(version=1, groups={}, files={})
    payloads = {}
    for group, source in zip(GROUPS, sources, strict=True):
        root = source.resolve()
        kind, digest, files = source_files(root, group)
        if kind == "prepared":
            supplied = (hashes / f"g{group}").read_text().strip()
            if supplied != PREPARED_HASH[group]:
                raise ValueError(f"G{group} prepared capture differs from the B24 reference: {supplied}")
        index["groups"][str(group)] = dict(kind=kind, replay_input_sha256=digest)
        print(f"INPUT_VERIFIED G{group} format={kind} replay_input_sha256={digest}", flush=True)
        for relative, path in files.items():
            name = f"g{group}/{relative}"
            payloads[name] = path
            index["files"][name] = dict(bytes=path.stat().st_size, sha256=sha(path))
    out = Path(tempfile.mkdtemp(prefix="b12-input-export.", dir=work)) / "b12-five-replay-inputs.tar"
    with tarfile.open(out, "w") as archive:
        receipt = json.dumps(index, sort_keys=True).encode()
        meta = tarfile.TarInfo(INDEX)
        meta.size = len(receipt)
        archive.addfile(meta, io.BytesIO(receipt))
        for name, path in sorted(payloads.items()):
            meta = tarfile.TarInfo(name)
            meta.size = index["files"][name]["bytes"]
            with path.open("rb") as stream:
                archive.addfile(meta, stream)
    print(f"TRANSFER_FILE={out} bytes={out.stat().st_size} sha256={sha(out)}", flush=True)


def parse_index(raw):
    index = json.loads(raw)
    if index["version"] != 1 or set(index["groups"]) != {str(g) for g in GROUPS}:
        raise ValueError("Expected exactly G10, G4, G17, G7 and G2")
    if any(entry["kind"] not in ("prepared", "merged") for entry in index["groups"].values()):
        raise ValueError("Unexpected replay input format")
    for name in index["files"]:
        path = PurePosixPath(name)
        if path.as_posix() != name or len(path.parts) < 2 or ".." in path.parts \
                or path.parts[0] not in {f"g{g}" for g in GROUPS}:
            raise ValueError(f"Unexpected archive path: {name}")
    return index


def import_bundle(work, package):
    work = work.resolve()
    target = work / DESTINATION
    with tarfile.open(package, "r:*") as archive:
        members = archive.getmembers()
        if any(not m.isfile() for m in members) or len({m.name for m in members}) != len(members):
            raise ValueError("The archive contains duplicate or non-file members")
        raw = archive.extractfile(INDEX).read()
        index = parse_index(raw)
        if {m.name for m in members} != {INDEX, *index["files"]}:
            raise ValueError("The archive members differ from the index")
        if target.is_dir() and not target.is_symlink() and (target / INDEX).is_file() and (target / INDEX).read_bytes() == raw:
            if all((target / name).is_file() and sha(target / name) == spec["sha256"]
                   for name, spec in index["files"].items()):
                print(f"INPUTS_READY={target} reused=1", flush=True)
                return
        if target.exists() or target.is_symlink():
            raise ValueError(f"Existing input directory differs: {target}")
        with tempfile.TemporaryDirectory(prefix=".b12-replay-inputs.", dir=work) as staging:
            stage = Path(staging) / "ready"
            stage.mkdir()
            for name, spec in index["files"].items():
                member = archive.getmember(name)
                dest = stage / name
                if member.size != spec["bytes"]:
                    raise ValueError(f"Size mismatch: {name}")
                dest.parent.mkdir(parents=True, exist_ok=True)
                with archive.extractfile(member) as source, dest.open("xb") as output:
                    shutil.copyfileobj(source, output)
                if sha(dest) != spec["sha256"]:
                    raise ValueError(f"Checksum mismatch: {name}")
            for group in GROUPS:
                kind, digest, files = source_files(stage / f"g{group}", group)
                expected = index["groups"][str(group)]
                actual_files = {f"g{group}/{p}" for p in files}
                if kind != expected["kind"] or digest != expected["replay_input_sha256"] or actual_files != {
                    p for p in index["files"] if p.startswith(f"g{group}/")
                }:
                    raise ValueError(f"G{group} does not reproduce the exported input")
                print(f"INPUT_VERIFIED G{group} format={kind} replay_input_sha256={digest}", flush=True)
            (stage / INDEX).write_bytes(raw)
            stage.rename(target)
    print(f"INPUTS_READY={target} reused=0", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    collect = actions.add_parser("export")
    collect.add_argument("work", type=Path)
    collect.add_argument("hashes", type=Path)
    collect.add_argument("sources", type=Path, nargs=len(GROUPS))
    receive = actions.add_parser("import")
    receive.add_argument("work", type=Path)
    receive.add_argument("package", type=Path)
    args = parser.parse_args()
    if args.action == "export":
        export(args.work, args.sources, args.hashes)
    else:
        import_bundle(args.work, args.package)


if __name__ == "__main__":
    main()
