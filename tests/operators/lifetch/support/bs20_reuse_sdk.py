# SPDX-License-Identifier: Apache-2.0
"""Expose verified existing KVAF binaries with a private LI/terminal build cache."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile


def digest(path):
    with path.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def runtime_view(sdk, output, reference):
    build = sdk / "build-npu"
    if not (os.access(sdk / "build-cpu/runtime/kvaf_cpu_service", os.X_OK)
            and (build / "CMakeCache.txt").is_file() and (build / "python/kvaf/__init__.py").is_file()
            and (build / "bin/kvaf_execute_batch_put_kernels.o").stat().st_size
            and (build / "bin/kvaf_execute_batch_get_kernels.o").stat().st_size):
        raise ValueError("Incomplete KVAF build")
    get_hash = digest(build / "bin/kvaf_execute_batch_get_kernels.o")
    if reference:
        for group in (4, 7, 10, 17, 2):
            record = reference / f"g{group}/bs20/block1/fused/packed_result.json"
            if record.is_file():
                expected = json.loads(record.read_bytes())["identity"]["kvaf_get_kernel_sha256"]
                if expected != get_hash:
                    raise ValueError(f"GET kernel differs from {record}")
                break
    # The pinned execution code builds new LI and tail libraries under
    # build-npu/lifetch. Give this card an ordinary directory for those writes.
    # The Python package loads its native extension through this view; its RPATH
    # still resolves the original pinned KVAF DSOs.
    view = Path(tempfile.mkdtemp(prefix="kvaf-runtime-", dir=output)).resolve()
    try:
        (view / "build-npu").mkdir()
        shutil.copytree(build / "python", view / "build-npu/python")
        for relative in ("build-cpu", "access_operator", "build-npu/bin", "build-npu/CMakeCache.txt"):
            (view / relative).symlink_to(sdk / relative)
        env = dict(os.environ, PYTHONPATH=str(view / "build-npu/python"), PYTHONDONTWRITEBYTECODE="1")
        other = os.environ.get("PYTHONPATH")
        if other:
            env["PYTHONPATH"] += os.pathsep + other
        subprocess.run([sys.executable, "-B", "-c",
                        "import kvaf,sys; from pathlib import Path; "
                        "assert Path(kvaf.__file__).resolve().is_relative_to(Path(sys.argv[1])) "
                        "and hasattr(kvaf,'NpuRuntime')", str(view)], env=env, cwd=view,
                       stdout=sys.stderr, check=True)
    except BaseException:
        shutil.rmtree(view)
        raise
    return view


if __name__ == "__main__":
    directory, run_root, archive = sys.argv[1:]
    try:
        print(runtime_view(Path(directory), Path(run_root), Path(archive) if archive else None))
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        sys.exit(f"Existing KVAF runtime unavailable: {exc}")
