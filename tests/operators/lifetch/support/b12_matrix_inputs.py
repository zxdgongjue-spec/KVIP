# SPDX-License-Identifier: Apache-2.0
"""Resolve five local B12 inputs before opening any device or building the SDK."""
import fcntl
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

from large_batch_input import GROUPS, FrozenRound, expand, input_digest, mapped_source, read_source, save_source
from workloads import ReplayPagePlan


PREPARER = "45a5521b722788907ef1856e454cd593898bb33c"
IMPORTER = "79620587f470790330515f598dcfd9123a5bf565"
ENTRY = "tests/operators/lifetch"
REFERENCE = Path(__file__).with_name("b24_npu3_ten_call_reference.json")
INPUT_ERROR = (OSError, ValueError, KeyError, TypeError, IndexError, EOFError, zipfile.BadZipFile)


def materialize(repo, rev, paths, dest):
    if subprocess.run(["git", "-C", repo, "cat-file", "-e", rev+"^{commit}"],
                      stderr=subprocess.DEVNULL).returncode:
        subprocess.run(["git", "-C", repo, "-c", "http.version=HTTP/1.1", "fetch", "-q", "--no-tags",
                        "--depth=1", "https://gitcode.com/CacheOS/KVIP.git", rev], check=True)
    for name in paths:
        target = dest/name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(subprocess.check_output(["git", "-C", repo, "show", f"{rev}:{ENTRY}/{name}"]))


def bank_info(bank):
    index = bank / "source.json"
    meta = json.loads(index.read_bytes())
    paths = [index, *(bank/(name+".npy") for name in meta["arrays"])]
    stamps = []
    for path in paths:
        s = path.stat()
        stamps.append([path.name, s.st_dev, s.st_ino, s.st_size, s.st_mtime_ns, s.st_ctime_ns])
    return Path(meta["trace"]), stamps


def verify(source, refs, expected):
    # BS20 includes all sixteen originals. Every timed BS checks its own digest again.
    expanded, donors = expand(source, 20)
    digest = input_digest(expanded, ReplayPagePlan(FrozenRound(expanded, refs)), donors)
    if digest != expected:
        raise ValueError(f"BS20 input digest {digest}, expected {expected}")


def local_sources(work, g):
    suites = [work/"b12-replay-inputs", work/"peer-inputs", work/"lifetch-real-suite",
              work.parent/"lifetch-real-suite", Path("/home/x00965276/KVIP/lifetch-real-suite")]
    if os.environ.get("PEER_SUITE_ROOT"):
        suites.insert(0, Path(os.environ["PEER_SUITE_ROOT"]))
    for suite in suites:
        candidates = [suite/f"g{g}", suite/f"g{g}-input", *sorted(suite.glob(f"case*-r{51 if g==10 else 2}-g{g}"))]
        for p in candidates:
            if (p/"manifest.json").is_file() or (p/"dp0/series.json").is_file():
                yield p.resolve()


def discover(work):
    """Index mounted raw and prepared DP capture roots and merged snapshots in one tree walk."""
    found = {g: [] for g in GROUPS}
    ignored = {"ddr", "tensors", "objects", "fused-scan-sources", "adaptive-sources", "results", "KVAF",
               "donors", "site-packages", "b12-matrix-inputs"}
    for directory, dirs, files in os.walk(work.parent):
        root = Path(directory)
        dirs[:] = sorted(d for d in dirs if d not in ignored and not d.startswith((".", "build", "cpu-"))
                         and not (d.startswith("dp") and d[2:].isdigit() and d != "dp0"))
        if root.name == "dp0" and "series.json" in files:
            dirs.clear()
            for g in GROUPS:
                for n, kind in ((1, "prepared"), (51 if g == 10 else 2, "raw")):
                    rel = f"round{n:04d}/group{g:03d}"
                    if (root/rel/"scores.npz").is_file() and all(
                        (root.parent/f"dp{d}/series.json").is_file()
                        and (root.parent/f"dp{d}"/rel/"manifest.json").is_file()
                        and (root.parent/f"dp{d}"/rel/"scores.npz").is_file() for d in range(8)
                    ):
                        found[g].append((kind, root.parent))
        elif "manifest.json" in files and root.name.startswith("g") and (
                root.name.endswith("-input") or root.name[1:].isdigit()):
            try:
                header = json.loads((root/"manifest.json").read_bytes())
                g = header.get("metadata", {}).get("group")
                if g in found and header.get("metadata", {}).get("merged_from"):
                    found[g].append(("prepared", root))
            except INPUT_ERROR:
                continue
    return found


def local_packages(work):
    if value := os.environ.get("PEER_B12_INPUT_PACKAGE"):
        return [Path(value).resolve()]
    return [p for p in [work/"b12-five-replay-inputs.tar", *sorted(work.glob("b12-input-export.*/b12-five-replay-inputs.tar"))]
            if p.is_file()]


def prepare_group(work, cache, g, expected, legacy):
    receipt = cache/f"g{g}.json"
    tried = []
    banks = []
    if receipt.is_file():
        try:
            ref = json.loads(receipt.read_bytes())
            bank = Path(ref["bank"])
            trace, stamps = bank_info(bank)
            if ref["digest"] == expected and ref["stamps"] == stamps and ref["trace"] == str(trace):
                return trace, bank, True
            banks.insert(0, bank/"source.json")
        except INPUT_ERROR:
            pass

    def remember(trace, bank):
        name, stamps = bank_info(bank)
        if name != trace:
            raise ValueError("Source changed while preparing B12 donors")
        temp = receipt.with_suffix(".tmp")
        temp.write_text(json.dumps(dict(trace=str(trace), bank=str(bank), digest=expected, stamps=stamps)))
        temp.replace(receipt)
        return trace, bank, False

    banks.extend(sorted((work/"peer-baseline").glob(f"*/g{g}/donors/source.json")))
    for index in dict.fromkeys(banks):
        bank = index.parent
        try:
            trace, _ = bank_info(bank)
            verify(*mapped_source(bank, trace, g, 1), expected)
            return remember(trace, bank)
        except INPUT_ERROR as exc:
            tried.append(f"{bank}: {exc}")

    def from_trace(trace):
        source, refs = read_source(trace, g, 1)
        verify(source, refs, expected)
        # Only publish the receipt after the complete bank is written.
        dest = Path(tempfile.mkdtemp(prefix=f"g{g}-", dir=cache))/"donors"
        save_source(dest, trace, g, 1, source, refs)
        return remember(trace, dest)

    for trace in dict.fromkeys(local_sources(work, g)):
        try:
            return from_trace(trace)
        except INPUT_ERROR as exc:
            tried.append(f"{trace}: {exc}")
    for trace in legacy(g):
        try:
            return from_trace(trace)
        except INPUT_ERROR as exc:
            tried.append(f"{trace}: {exc}")
    raise ValueError(" | ".join(tried[-3:]) or "No matching local 8-DP capture, merged snapshot or donor bank")


def prepare(repo, work, cache):
    cache.mkdir(parents=True, exist_ok=True)
    expected = {r["group"]:r["sequence_sha256"] for r in json.loads(REFERENCE.read_bytes())["cells"] if r["batch"]==20}
    with (cache/"inputs.lock").open("a") as lock, tempfile.TemporaryDirectory(dir=cache) as temp:
        fcntl.flock(lock, fcntl.LOCK_EX)
        tmp = Path(temp)
        env = dict(os.environ, PYTHON=sys.executable, PEER_LOCAL_ONLY="1", PYTHONDONTWRITEBYTECODE="1")
        for var in ("PEER_RANKED_INPUT", "PEER_RANKED_HASH_FILE"):
            env.pop(var, None)

        discovered = None
        def fallback(g):
            nonlocal discovered
            if discovered is None:
                discovered = discover(work)
            for kind, trace in discovered[g]:
                if kind == "prepared":
                    yield trace
                    continue
                # Pin the old raw-round unpacker to the locally discovered capture. Its
                # locator reads this package's pinned layout under work.parent, before walking.
                helper = tmp/"peer_g2_input.sh"
                if not helper.exists():
                    materialize(repo, PREPARER, ["peer_g2_input.sh", "support/query_owner_input.py", "support/workloads.py"], tmp)
                name = {2:"real-input-r51-g2g7.dKZUcF", 7:"real-input-r51-g2g7.dKZUcF",
                        4:"real-input-r51-miss5-miss10.hj_6zeym", 17:"real-input-r51-miss5-miss10.hj_6zeym",
                        10:"score-trace-141.62.38.24-7lg40xtj"}[g]
                base = tmp/f"g{g}"
                anchor = base/name/"trace"
                anchor.parent.mkdir(parents=True, exist_ok=True)
                anchor.unlink(missing_ok=True)
                anchor.symlink_to(trace, target_is_directory=True)
                result = subprocess.run(["bash", helper, base/"work", str(g)], text=True, capture_output=True, env=env)
                if result.returncode:
                    print(f"B12_RAW_REJECTED G{g} {trace}: {result.stderr.strip()[-260:]}", file=sys.stderr)
                else:
                    result_path = Path(result.stdout.strip()).resolve()
                    if result_path.is_relative_to(tmp):
                        # The runner records the original trace alongside the mmap donor bank.
                        durable = Path(tempfile.mkdtemp(prefix=f"g{g}-raw-", dir=cache))/"trace"
                        result_path.rename(durable)
                        result_path = durable
                    yield result_path

        def check(groups):
            missing = []
            for group in groups:
                try:
                    trace, bank, reused = prepare_group(work, cache, group, expected[group], fallback)
                    entry = cache/f"g{group}.paths"
                    tmp_entry = entry.with_suffix(".tmp")
                    tmp_entry.write_text(f"{trace}\n{bank}\n")
                    tmp_entry.replace(entry)
                    print(f"B12_INPUT_READY G{group} verified_BS20_sha256={expected[group]} reused={int(reused)}", flush=True)
                except INPUT_ERROR as exc:
                    print(f"B12_INPUT_UNAVAILABLE G{group}: {exc}", file=sys.stderr, flush=True)
                    missing.append(group)
            return missing

        missing = check(GROUPS)
        if missing:
            for pkg in local_packages(work):
                tool = tmp/"importer/support/b12_replay_inputs.py"
                materialize(repo, IMPORTER, ["support/b12_replay_inputs.py"], tmp/"importer")
                imported = subprocess.run([sys.executable, "-B", tool, "import", work, pkg],
                                          env=dict(env, PYTHONPATH=str(Path(__file__).resolve().parent)))
                if imported.returncode == 0:
                    missing = check(missing)
                    if not missing:
                        break
        if missing:
            raise SystemExit("B12_INPUTS_MISSING=" + ",".join(f"G{g}" for g in missing)
                             + "\nSet PEER_SUITE_ROOT to a LOCAL captured five-group suite or PEER_B12_INPUT_PACKAGE "
                               "to a LOCAL b12-five-replay-inputs.tar, then rerun. If absent, use a host holding the five captures.")


if __name__ == "__main__":
    prepare(*(Path(x).resolve() for x in sys.argv[1:]))
