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


def test_fast_prebuild_skips_historical_ccu(setup, monkeypatch):
    monkeypatch.setattr(sys, "argv", ["probe", "prebuild-post", str(setup.root), str(setup.folder), SOC, "--fast-ccu"])
    setup.fail = REVISIONS[1]
    probe.main()
    assert setup.builds == [REVISIONS[0], REVISIONS[2]]
    assert set(json.loads((setup.root / "prebuilt.json").read_text())) == set(setup.builds)


def test_hybrid_prebuild_rejects_stale_historical_header_and_separates_cache(setup):
    historical, current = REVISIONS[0], REVISIONS[-1]
    checkout = setup.root / historical
    header = checkout / "csrc/operators/lifetchv2/include/round_schedule.h"
    header.parent.mkdir()
    manifest = setup.root / "sources.json"
    index = json.loads(manifest.read_text())

    def snapshot():
        index["sources"][historical]["source_sha256"] = probe.operator_files_digest(checkout)
        manifest.write_text(json.dumps(index))

    header.write_text("#define FIRST_POST 44\n")
    snapshot()
    probe.prebuild_post(setup.root, setup.folder, SOC, fast_ccu=True)
    _, cache, source, _ = probe.audit_builder(setup.root, "aiv", True)
    old = probe.post_library(cache, source, setup.cann, setup.headers, SOC)
    header.write_text("#define FIRST_POST 48\n")
    with pytest.raises(ValueError, match="source changed"):
        probe.audit_builder(setup.root, "aiv", True)

    # Simulate a fresh source manifest but the same local build directory.
    # Even a same-length change must invalidate just this revision's binary.
    snapshot()
    _, cache, source, _ = probe.audit_builder(setup.root, "aiv", True)
    with pytest.raises(ValueError, match="revision or directory"):
        probe.post_library(cache, source, setup.cann, setup.headers, SOC)
    probe.prebuild_post(setup.root, setup.folder, SOC, fast_ccu=True)
    assert probe.post_library(cache, source, setup.cann, setup.headers, SOC) != old
    assert setup.builds == [historical, current, historical]


def test_fast_workers_write_comparable_records_without_historical_ccu(setup, monkeypatch):
    """Drive both CLI paths, replacing device execution with known-good traces."""
    from test_b16_targeted import targeted_records

    samples = targeted_records(monkeypatch, probe.FAST_CCU_ARMS)
    manifest = setup.root / "sources.json"
    sources = json.loads(manifest.read_text())
    del sources["sources"][REVISIONS[1]]
    sources["sources"][REVISIONS[0]]["tree"] = probe.HISTORICAL["aiv"][1]
    manifest.write_text(json.dumps(sources))
    probe.prebuild_post(setup.root, setup.folder, SOC, fast_ccu=True)
    (setup.folder / "bin").mkdir()
    for op in ("get", "put"):
        (setup.folder / f"bin/kvaf_execute_batch_{op}_kernels.o").touch()
    replay = SimpleNamespace(geometry={"history": 131328, "output_stride": 16896}, identities=[], scheduler_round=1)
    runtime = SimpleNamespace(offload_region=True, batch_cpu_pull=True, resolve_cpu_pull=True,
                              cancel_cpu_pull=True, pending_offload=True)
    rt = SimpleNamespace(get_phy_dev_id_by_user_dev_id=lambda _: (0, 0),
                         get_mem_info=lambda _: (90 << 30, 91 << 30, 0))
    monkeypatch.setattr(probe.os, "environ", dict(ASCEND_RT_VISIBLE_DEVICES="0", RAGGED_SEED_GUARD_FD="4",
                                                  KVAF_CCU_POST_PREFETCH="1"))

    def measure(config, publish, **kwargs):
        p = config.ccu_probe
        assert config.warmup == 2 and config.iterations == 10 and kwargs["stateful"]
        assert p.fast_suite and p.stream_suite and p.scale_suite and p.seed_cpu_pull
        assert p.persistent_suite and p.root_cause and p.collect_diagnostics
        assert not (p.prefilled or getattr(p, "post_ledger", None) or p.frozen_ledger)
        assert probe.os.environ["KVAF_CCU_POST_PREFETCH"] == str(int(key in probe.FAST_CCU_ARMS[-2:]))
        p.checks, p.retained = sample["checked"], True
        for name in ("query_evidence", "cache_evidence", "captured_launches", "diagnostic_samples"):
            setattr(p, name, sample[name])
        if p.uses_ccu:
            assert p.post_stream and p.rolling_cke and (p.post_credit, p.post_ahead) == (16, 15)
            assert probe.os.environ["KVAF_CCU_POST_AHEAD"] == "15"
            p.post_headers, p.captured_direct_join = sample["post_headers"], True
            ready = "[KVAF_CCU] READY " + " ".join(f"{k}={v}" for k, v in sample["ccu_ready"].items()) + "\n"
            lease = ("[KVAF_CCU] GRAPH_ORDER disjoint_worker_lookahead=1 workers=7\n"
                     "[KVAF_CCU] GRAPH_MIX resolver_blocks=0 workers=7 wave_reads=64 stripe=1\n")
            log.write_text(ready + "".join(lease * 5 + f"[KVAF_CCU] GRAPH_CHAIN leases=5 missions=7 joins=1 profile={j}\n"
                                           for j in (0, 1)))
        publish(sample["timing"], p.checks[0]["counts"])

    modules = {
        "acl": SimpleNamespace(get_soc_name=lambda: SOC, rt=rt),
        "kvaf": SimpleNamespace(__file__=str(setup.folder / "python/kvaf/__init__.py"), NpuRuntime=runtime,
                                CpuPullHbmSource=True, _kvaf=SimpleNamespace(__file__=__file__)),
        "torch": SimpleNamespace(npu=SimpleNamespace(set_device=lambda _: None)), "torch_npu": SimpleNamespace(),
        "kvip.runtime.device": SimpleNamespace(query_device_resources=lambda *args: {"effective_aic": 32}),
        "b16_post_inputs": SimpleNamespace(load_post_inputs=lambda *args: (replay, list(range(16)) + [2, 6, 10, 14], None, "f" * 64)),
        "v2_bench": SimpleNamespace(captured_residency=lambda _: [[]], measure_v2_case=measure),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    paths = []
    for key, sample in samples.items():
        log = setup.root / f"{key}.log"
        log.touch()
        paths.append(str(setup.root / f"{key}.json"))
        args = ["probe", "run", "--arm", key.removeprefix("historical-"), "--fast-ccu", "--persistent-suite",
                "--audit-root", str(setup.root), "--audit-log", str(log), "--physical-device", "0", "--group", "7",
                "--batch", "20", "--snapshot", str(setup.root), "--kvaf-root", str(setup.folder.parent),
                "--peer", "127.0.0.1:12345", "--out", paths[-1], "--cpu-pull-seed"]
        if key == "historical-aiv":
            args.append("--historical")
        monkeypatch.setattr(sys, "argv", args)
        probe.main()
        record = json.loads(Path(paths[-1]).read_text())
        assert probe.FAST_CCU_PATCH in record["identity"]["targeted_sdk_patches_sha256"]
        assert "aiv_budgets" not in record
    comparison = setup.root / "compare.json"
    monkeypatch.setattr(sys, "argv", ["probe", "compare-fast-ccu", *paths, "--out", str(comparison)])
    probe.main()
    assert json.loads(comparison.read_text())["fast_ccu"]["tuning"]["selected"] == probe.FAST_CCU_ARMS[-1]
    assert setup.builds == [REVISIONS[0], REVISIONS[2]]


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
