# SPDX-License-Identifier: Apache-2.0
"""Startup-only build of the unified LIFetch target."""

import fcntl
import hashlib
import json
import logging
import subprocess
from pathlib import Path


def kvaf_build_paths(build_dir):
    """Use the installed Runtime's actual CANN and source, not guessed paths."""
    values = {}
    for line in (Path(build_dir) / "CMakeCache.txt").read_text().splitlines():
        if line.startswith(("#", "//")) or "=" not in line:
            continue
        name, value = line.split("=", 1)
        values[name.split(":", 1)[0]] = value
    cann = Path(values["ASCEND_CANN_PACKAGE_PATH"])
    source = Path(values["CMAKE_HOME_DIRECTORY"])
    headers = source / "access_operator/algorithms/get/direct/urma_aiv/include"
    if not headers.is_dir():
        headers = source / "access_operator/demo/aiv_batch_get/include"
    for path in (cann / "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake", headers / "kvaf_batch_get_device.h"):
        if not path.is_file():
            raise FileNotFoundError(f"LIFetch build dependency unavailable: {path}")
    return cann, headers


def build_failure(log, stage, returncode):
    """Expose the first diagnostic, not just recursive make's final exit."""
    lines = log.read_text(errors="replace").splitlines()
    markers = ("error:", "fatal error:", "cmake error", "error generated", "errors generated")
    first = next((i for i, line in enumerate(lines) if any(m in line.lower() for m in markers)), None)
    start = max(0, first - 5) if first is not None else max(0, len(lines) - 35)
    excerpt = "\n".join(lines[start : start + 35])
    return RuntimeError(
        f"LIFetch {stage} failed (exit={returncode}); full log: {log}\n--- build diagnostic ---\n{excerpt}"
    )


def build_libraries(*, cache_dir, cann, soc, headers=None, operator="lifetch", jobs=2, fused_sfa_backend="native"):
    """Build one shape-independent binary per source/toolchain/SoC."""
    root = Path(__file__).resolve().parents[3] / "csrc/operators"
    if headers is None and operator != "glm53_serial_sfa":
        raise ValueError("LIFetch requires KVAF device headers")
    if operator == "lifetch":
        source = root / "lightning_indexer_with_fetch"
        target = "v9_bridge"
        inputs = (source, root / "common", Path(headers))
    elif operator in ("lifetchv2", "li_fetchv2_sfa"):
        source = root / "lifetchv2"
        target = "lifetchv2_bridge"
        inputs = (source, Path(headers))
    elif operator == "glm53_serial_sfa":
        source = root / "li_fetchv2_sfa" / "glm53"
        target = "glm53_serial_sfa_bridge"
        inputs = (source,)
    else:
        raise ValueError(f"Unknown LIFetch operator: {operator}")
    options = dict(
        RUN_MODE="npu",
        ASCEND_CANN_PACKAGE_PATH=str(cann),
        SOC_VERSION=soc,
    )
    if headers is not None:
        options["KVAF_INCLUDE"] = str(headers)
    if operator == "li_fetchv2_sfa":
        options["KVIP_ENABLE_SFA_PIPELINE"] = "ON"
        inputs += (root / "li_fetchv2_sfa" / "upstream",)
        if fused_sfa_backend == "glm53":
            options["KVIP_GLM53_FUSED"] = "ON"
            inputs += (root / "li_fetchv2_sfa" / "glm53",)
    digest = hashlib.sha256(json.dumps(options, sort_keys=True).encode())
    for relative in (
        "version.info",
        "compiler/ccec_compiler/bin/bisheng",
        "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake",
    ):
        tool = Path(cann) / relative
        if tool.is_file():
            stat = tool.stat()
            digest.update(f"{tool.resolve()}:{stat.st_size}:{stat.st_mtime_ns}".encode())
    for directory in inputs:
        for path in sorted(directory.rglob("*")):
            if path.is_file() and (path.suffix in (".h", ".cpp", ".py") or path.name == "CMakeLists.txt"):
                digest.update(str(path.relative_to(directory)).encode())
                digest.update(path.read_bytes())
    if operator == "lifetch":
        shared_selector = root / "lidu/op_kernel/hot_slot_selection.h"
        digest.update(str(shared_selector.relative_to(root)).encode())
        digest.update(shared_selector.read_bytes())
    else:
        digest.update(operator.encode())
    directory = Path(cache_dir) / digest.hexdigest()[:20]
    directory.mkdir(parents=True, exist_ok=True)
    libraries = directory / f"lib{target}.so",
    log = directory / "build.log"
    logging.getLogger("kvip").info("Universal LIFetch build: soc=%s log=%s", soc, log)
    with (directory / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (directory / "complete.json").is_file() or not all(p.is_file() for p in libraries):
            with log.open("w") as output:
                for command in (
                    ["cmake", "-S", str(source), "-B", str(directory), *[f"-D{k}={v}" for k, v in options.items()]],
                    ["cmake", "--build", str(directory), "--target", target, "--parallel", str(jobs)],
                ):
                    output.write(json.dumps(command) + "\n")
                    output.flush()
                    result = subprocess.run(command, stdout=output, stderr=subprocess.STDOUT, check=False)
                    if result.returncode:
                        output.flush()
                        stage = "compile/link" if command[1] == "--build" else "configure"
                        raise build_failure(log, stage, result.returncode)
            if not all(p.is_file() for p in libraries):
                raise RuntimeError(f"LIFetch build did not produce the required libraries; see {log}")
            (directory / "complete.json").write_text(json.dumps(options, indent=2) + "\n")
    return libraries
