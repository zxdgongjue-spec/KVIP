# SPDX-License-Identifier: Apache-2.0
"""Build the pinned fusion and counter kernels plus a separate Fetch diagnostic."""
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

from kvip.runtime import build


def _diagnostic_library(root, native, cann, headers, soc, jobs):
    patch = Path(__file__).with_name("ragged_fetch_markers.patch").read_bytes()
    # The native cache key already covers all operator sources, headers, SoC and CANN.
    key = native.parent.name + "-" + hashlib.sha256(patch).hexdigest()[:16]
    entry = root / "build/ragged-fetch-markers" / key
    entry.mkdir(parents=True, exist_ok=True)
    source_tree = entry / "source"
    binary_tree = entry / "cmake"
    library = binary_tree / native.name
    complete = entry / "complete"
    with (entry / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if complete.is_file() and library.is_file():
            return library
        if not source_tree.exists():
            relative = Path("csrc/operators/lifetchv2")
            with tempfile.TemporaryDirectory(dir=entry) as stage:
                staged_tree = Path(stage) / "source"
                shutil.copytree(root / relative, staged_tree / relative)
                # The temporary tree is nested in the main checkout's build cache.
                subprocess.run(["git", "init", "-q"], cwd=staged_tree, check=True)
                for args in (["--check"], []):
                    subprocess.run(["git", "apply", *args, "-"], cwd=staged_tree, input=patch, check=True)
                staged_tree.rename(source_tree)
        source = source_tree / "csrc/operators/lifetchv2"
        configure = ["cmake", "-S", str(source), "-B", str(binary_tree), "-DRUN_MODE=npu",
                     f"-DSOC_VERSION={soc}", f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}"]
        compile_target = ["cmake", "--build", str(binary_tree), "--target", "lifetchv2_bridge",
                          "--parallel", str(jobs)]
        log = entry / "build.log"
        with log.open("w") as output:
            for step, command in (("configure", configure), ("compile/link", compile_target)):
                print(command, file=output, flush=True)
                result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT)
                if result.returncode:
                    output.flush()
                    raise build.build_failure(log, "diagnostic " + step, result.returncode)
        if not library.is_file():
            raise FileNotFoundError(f"diagnostic build did not produce {library}, see {log}")
        complete.touch()
    return library


def build_products(kvaf_root):
    """Return absolute library paths for separate timing and diagnostic workers."""
    root = Path(__file__).resolve().parents[4]
    if Path(build.__file__).resolve().parents[3] != root:
        raise RuntimeError(f"loaded a foreign KVIP build helper: {build.__file__}")
    cann, headers = build.kvaf_build_paths(Path(kvaf_root).resolve() / "build-npu")
    soc = os.environ.get("SOC_VERSION")
    if not soc:
        import acl
        soc = acl.get_soc_name()
    jobs = int(os.environ.get("KVAF_BUILD_JOBS", "4"))
    options = dict(cache_dir=root / "build/lifetch", cann=cann, headers=headers, soc=soc, jobs=jobs)
    native, = build.build_libraries(operator="lifetchv2", **options)
    counter, = build.build_libraries(operator="lifetch", **options)
    diagnostic = _diagnostic_library(root, native, cann, headers, soc, jobs)
    return dict(fused_library=str(native.resolve(strict=True)),
                diagnostic_library=str(diagnostic.resolve(strict=True)),
                calibration_library=str(counter.resolve(strict=True)))
