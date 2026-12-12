# SPDX-License-Identifier: Apache-2.0
"""Exercise the real audit builder and post worker without CANN or an NPU."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

import b16_ccu_probe as probe
from kvip.runtime import build


SOC = "Ascend950DT"
REVISIONS = [probe.HISTORICAL[key][0] for key in ("aiv", "ccu")] + ["a" * 40]


@pytest.fixture
def setup(tmp_path, monkeypatch):
    root = tmp_path / "operators"
    sources = {}
    for rev in REVISIONS:
        checkout = root / rev
        builder = checkout / "python/kvip/runtime/build.py"
        builder.parent.mkdir(parents=True)
        shutil.copy(build.__file__, builder)
        source = checkout / "csrc/operators/lifetchv2"
        source.mkdir(parents=True)
        (source / "kernel.cpp").write_text(rev)
        sources[rev] = dict(revision=rev, tree=rev, source_sha256=probe.operator_files_digest(checkout),
                            builder_sha256=hashlib.sha256(builder.read_bytes()).hexdigest())
    (root / "sources.json").write_text(json.dumps(dict(current=REVISIONS[-1], sources=sources)))
    sdk = tmp_path / "sdk"
    cann = tmp_path / "cann"
    headers = sdk / "access_operator/algorithms/get/direct/urma_aiv/include"
    for path in (cann / "compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake", headers / "kvaf_batch_get_device.h"):
        path.parent.mkdir(parents=True)
        path.touch()
    folder = sdk / "build-npu"
    folder.mkdir()
    (folder / "CMakeCache.txt").write_text(f"ASCEND_CANN_PACKAGE_PATH={cann}\nCMAKE_HOME_DIRECTORY={sdk}\n")
    fixture = SimpleNamespace(root=root, folder=folder, cann=cann, headers=headers, builds=[], fail=None)

    def cmake(command, **kwargs):
        assert command[0] == "cmake"
        if command[1] == "--build":
            assert command[3:] == ["--target", "lifetchv2_bridge", "--parallel", "1"]
            directory = Path(command[2])
            rev = directory.parent.name
            fixture.builds.append(rev)
            if rev == fixture.fail:
                return subprocess.CompletedProcess(command, 137)
            (directory / "liblifetchv2_bridge.so").write_bytes(rev.encode())
        return subprocess.CompletedProcess(command, 0)

    monkeypatch.setattr(subprocess, "run", cmake)
    return fixture


def test_post_cli_builds_three_sources_serially_and_reuses_them(setup, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", "prebuild-post", str(setup.root), str(setup.folder), SOC])
    probe.main()
    assert setup.builds == REVISIONS
    records = json.loads((setup.root / "prebuilt.json").read_text())
    assert set(records) == set(REVISIONS)
    for key in probe.POST_CCU_ARMS:
        historical = key.startswith("historical-")
        arm = key.removeprefix("historical-")
        _, cache, source, _ = probe.audit_builder(setup.root, arm, historical)
        rev = probe.HISTORICAL[arm][0] if historical else REVISIONS[-1]
        library = probe.post_library(cache, source, setup.cann, setup.headers, SOC)
        assert library.read_bytes() == rev.encode()
        assert records[rev]["sha256"] == hashlib.sha256(rev.encode()).hexdigest()
    assert setup.builds == REVISIONS


def test_failed_prebuild_never_publishes_partial_set(setup):
    setup.fail = REVISIONS[1]
    with pytest.raises(RuntimeError, match="exit=137"):
        probe.prebuild_post(setup.root, setup.folder, SOC)
    assert setup.builds == REVISIONS[:2]
    assert not (setup.root / "prebuilt.json").exists()


@pytest.mark.parametrize("fault", ["source", "directory", "digest", "soc", "cann", "headers",
                                   "library", "symlink", "incomplete"])
def test_worker_rejects_unverified_binary(setup, fault):
    probe.prebuild_post(setup.root, setup.folder, SOC)
    _, cache, source, _ = probe.audit_builder(setup.root, "aiv", True)
    library = probe.post_library(cache, source, setup.cann, setup.headers, SOC)
    manifest = setup.root / "prebuilt.json"
    records = json.loads(manifest.read_text())
    record = records[source["revision"]]
    if fault == "source":
        record["source"]["tree"] = "b" * 40
    elif fault == "directory":
        record["directory"] = ".."
    elif fault == "digest":
        record["sha256"] = "0" * 64
    elif fault == "cann":
        setup.cann /= "other"
    elif fault == "headers":
        setup.headers /= "other"
    elif fault == "library":
        library.write_bytes(b"replacement")
    elif fault == "symlink":
        other = library.rename(library.with_suffix(".copy"))
        library.symlink_to(other)
    elif fault == "incomplete":
        (library.parent / "complete.json").unlink()
    manifest.write_text(json.dumps(records))
    with pytest.raises(FileNotFoundError if fault == "incomplete" else ValueError):
        probe.post_library(cache, source, setup.cann, setup.headers, "AscendOther" if fault == "soc" else SOC)


@pytest.mark.parametrize("prepared", [True, False])
def test_post_worker_never_builds_even_on_cache_miss(setup, monkeypatch, capsys, prepared):
    if prepared:
        probe.prebuild_post(setup.root, setup.folder, SOC)
    args = SimpleNamespace(post_ccu=True, kvaf_root=setup.folder.parent, cpu_pull_seed=False, device=0,
                           physical_device=None, audit_root=setup.root, arm="ccu-post4-tail", historical=False,
                           snapshot=setup.root, group=7, donor_phase=2)

    def unexpected(*args, **kwargs):
        pytest.fail("worker attempted an operator build")

    def stop(*args):
        raise RuntimeError("reached input mapping")

    modules = {
        "acl": SimpleNamespace(get_soc_name=lambda: SOC),
        "kvaf": SimpleNamespace(__file__=str(setup.folder / "python/kvaf/__init__.py")),
        "torch": SimpleNamespace(npu=SimpleNamespace(set_device=lambda device: None)), "torch_npu": SimpleNamespace(),
        "kvip.runtime.device": SimpleNamespace(query_device_resources=lambda *args: {"effective_aic": 32}),
        "b16_post_inputs": SimpleNamespace(load_post_inputs=stop),
        "v2_bench": SimpleNamespace(captured_residency=unexpected, measure_v2_case=unexpected),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(build, "build_libraries", unexpected)
    _, *metadata = probe.audit_builder(args.audit_root, args.arm, args.historical)
    monkeypatch.setattr(probe, "audit_builder", lambda *args: (unexpected, *metadata))
    with pytest.raises(RuntimeError if prepared else FileNotFoundError,
                       match="reached input mapping" if prepared else "prebuilt.json"):
        probe.run_case(args)
    output = capsys.readouterr().out
    assert "SETUP_STAGE step=verify_prebuilt" in output
    assert ("SETUP_STAGE step=map_inputs" in output) == prepared
