# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
import subprocess

import ragged_build


def test_build_products_keeps_main_pristine_in_a_nested_git_cache(tmp_path, monkeypatch):
    source_repo = Path(ragged_build.__file__).resolve().parents[4]
    root = tmp_path / "checkout"
    root.mkdir()
    subprocess.run(["git", "init", "-q"], cwd=root, check=True)
    header = Path("csrc/operators/lifetchv2/op_kernel/fetch_group.h")
    patch = Path("tests/operators/lifetch/support/ragged_fetch_markers.patch")
    for member in (header, patch):
        destination = root / member
        destination.parent.mkdir(parents=True)
        shutil.copyfile(source_repo / member, destination)
    original = (root / header).read_bytes()
    monkeypatch.setattr(ragged_build, "__file__", str((root / patch).with_name("ragged_build.py")))
    monkeypatch.setattr(ragged_build.build, "__file__", str(root / "python/kvip/runtime/build.py"))
    monkeypatch.setattr(ragged_build.build, "kvaf_build_paths", lambda _: (tmp_path / "cann", tmp_path / "headers"))
    monkeypatch.setenv("SOC_VERSION", "Ascend950DT_9582")

    def native_library(operator, cache_dir, **options):
        name = "lifetchv2_bridge" if operator == "lifetchv2" else "v9_bridge"
        library = cache_dir / operator / f"lib{name}.so"
        library.parent.mkdir(parents=True, exist_ok=True)
        if not library.exists():
            library.write_text("production")
        return library,

    monkeypatch.setattr(ragged_build.build, "build_libraries", native_library)
    run = subprocess.run
    builds = []

    def run_test_tool(command, **kwargs):
        if command[0] != "cmake":
            return run(command, **kwargs)
        builds.append(command)
        if command[1] == "-S":
            patched = Path(command[2]) / "op_kernel/fetch_group.h"
            assert b"lastSuccessCq" in patched.read_bytes()
            assert (root / header).read_bytes() == original
        else:
            directory = Path(command[2])
            directory.mkdir()
            (directory / "liblifetchv2_bridge.so").write_text("diagnostic")
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", run_test_tool)
    products = ragged_build.build_products(tmp_path / "sdk")
    assert set(products) == {"fused_library", "diagnostic_library", "calibration_library"}
    assert all(Path(path).is_absolute() for path in products.values())
    assert [Path(products[key]).read_text() for key in ("fused_library", "diagnostic_library")] == [
        "production", "diagnostic"]
    assert (root / header).read_bytes() == original
    assert ragged_build.build_products(tmp_path / "sdk") == products
    assert len(builds) == 2
