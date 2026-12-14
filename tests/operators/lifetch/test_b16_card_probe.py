# SPDX-License-Identifier: Apache-2.0
import os
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest


LIFETCH = Path(__file__).resolve().parent


def test_stream_build_in_minimal_serving_image(tmp_path):
    # The original command substitution printed FAILED with rc=127 but
    # the outer echo still succeeded. Exercise the line with no external tools.
    source = (LIFETCH / "b16_ccu.sh").read_text()
    line, = (line for line in source.splitlines() if 'echo "STREAM_BUILD ' in line)
    (tmp_path / "soc").write_text("Ascend950DT_9582\n")
    result = subprocess.run(["bash", "-c", 'set -eu; PATH=; run=$1; root=$1; actual=abc; HOSTNAME=node16; ' + line,
                             "preflight", str(tmp_path)], capture_output=True, text=True, check=True)
    assert result.stderr == ""
    assert result.stdout.strip() == f"STREAM_BUILD host=node16 soc=Ascend950DT_9582 cann={tmp_path.resolve()} kvaf=abc"


@pytest.fixture(scope="module")
def runner(tmp_path_factory):
    # The real targeted CLI requires a clean Git checkout. Stop at the next
    # stage so this fixture never downloads historical operators or builds them.
    root = tmp_path_factory.mktemp("b16-card-runner")
    repo = root / "repo"
    lifetch = repo / "tests/operators/lifetch"
    support = lifetch / "support"
    support.mkdir(parents=True)
    shutil.copy(LIFETCH / "b16_ccu.sh", lifetch)
    for name in ("b16_seed_guard.sh", "b16_card_probe.py"):
        shutil.copy(LIFETCH / "support" / name, support)
    (support / "b16_ccu_probe.py").write_text(
        "import sys\nassert sys.argv[1] == 'prepare-audit'\nprint('REACHED_OPERATOR_SOURCES')\nsys.exit(78)\n")
    (support / "b16_official.py").write_text(
        "import sys\nassert sys.argv[1] == 'prepare'\nprint('REACHED_OPERATOR_SOURCES')\nsys.exit(78)\n")
    subprocess.run(["git", "init", "-q", str(repo)], check=True)
    subprocess.run(["git", "-C", str(repo), "add", "--all"], check=True)
    subprocess.run(["git", "-C", str(repo), "-c", "user.name=Test", "-c", "user.email=test@localhost",
                    "-c", "commit.gpgSign=false", "commit", "-qm", "card preflight fixture"], check=True)
    headers = root / "cann/include/acl"
    headers.mkdir(parents=True)
    (headers / "acl.h").touch()
    (root / "snapshot").mkdir()
    # Only the serving-environment dependency check is stubbed. The actual card
    # helper, including signal delivery, runs in a real Python interpreter.
    python = root / "serving-python"
    python.write_text('#!/bin/sh\nif [ "$1" = "-c" ]; then exit 0; fi\nexec "$TEST_PYTHON" "$@"\n')
    python.chmod(0o755)
    (root / "acl.py").write_text("""
import os, signal

def call(name):
    assert os.environ['ASCEND_RT_VISIBLE_DEVICES'] == '4'
    with open(os.environ['ACL_TRACE'], 'a') as out:
        out.write(name+'\\n')
    if os.environ['ACL_FAULT'] == 'kill_' + name:
        os.kill(os.getpid(), signal.SIGKILL)
    return 317 if name in os.environ['ACL_FAULT'].split(',') else 0

def init(): return call('init')
def finalize(): return call('finalize')
def get_soc_name():
    call('soc')
    return '  ' if os.environ['ACL_FAULT'] == 'empty_soc' else ' Ascend950DT '

class Runtime:
    def get_phy_dev_id_by_logic_dev_id(self, device):
        assert device == 0
        rc = call('map')
        return (6 if os.environ['ACL_FAULT'] == 'wrong_card' else 4), rc
    if os.environ['ACL_FAULT'] != 'legacy_mapping':
        get_phy_dev_id_by_user_dev_id = get_phy_dev_id_by_logic_dev_id
rt = Runtime()
""")
    return lifetch / "b16_ccu.sh", dict(
        os.environ, TEST_PYTHON=sys.executable, PEER_REPLAY_PYTHON=str(python), PYTHONPATH=str(root),
        CCU_LIFETCH_INPUT=str(root / "snapshot"), ASCEND_HOME_PATH=str(root / "cann"))


@pytest.mark.parametrize(("fault", "calls", "expected_rc"), [
    ("", ["init", "map", "finalize"], 78),
    ("legacy_mapping", ["init", "map", "finalize"], 78),
    ("init", ["init"], 1),
    ("map", ["init", "map", "finalize"], 1),
    ("wrong_card", ["init", "map", "finalize"], 1),
    ("finalize", ["init", "map", "finalize"], 1),
    ("map,finalize", ["init", "map", "finalize"], 1),
    ("kill_map", ["init", "map"], 137),
    ("kill_finalize", ["init", "map", "finalize"], 137),
])
def test_targeted_cli_preflight_lifecycle_and_signals(runner, tmp_path, fault, calls, expected_rc):
    shell, base = runner
    trace = tmp_path / "acl_calls"
    run = subprocess.run(["bash", str(shell), "--targeted", "4"], capture_output=True, text=True, timeout=8,
                         env=dict(base, PEER_G2_WORK=str(tmp_path), ACL_FAULT=fault, ACL_TRACE=str(trace)))
    output = run.stdout + run.stderr
    assert run.returncode == expected_rc, output
    assert trace.read_text().splitlines() == calls
    if expected_rc == 78:
        assert "PHYSICAL_NPU=4 logical_device=0" in output
        assert "REACHED_OPERATOR_SOURCES" in output
        assert not list(tmp_path.glob("*/soc"))
    else:
        assert f"FAILED stage=card rc={expected_rc}" in output
        assert "PHYSICAL_NPU=" not in output and "REACHED_OPERATOR_SOURCES" not in output
    if fault.startswith("kill_"):
        assert f"CARD_PROBE step={fault[5:]}" in output
    elif fault == "map,finalize":
        assert "device lookup failed" in output and "acl.finalize failed" in output
    elif fault in ("init", "map", "finalize"):
        assert "317" in output


@pytest.mark.parametrize(("mode", "fault", "steps", "rc"), [
    ("--mix-ccu", "", ["init", "map", "finalize"], 78),
    ("--stream-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--stripe-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--fast-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--official-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--hybrid-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--bank-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--scale-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--flow-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--post-ccu", "", ["init", "map", "soc", "finalize"], 78),
    ("--post-ccu", "wrong_card", ["init", "map", "finalize"], 1),
    ("--post-ccu", "empty_soc", ["init", "map", "soc", "finalize"], 1),
    ("--post-ccu", "kill_soc", ["init", "map", "soc"], 137),
])
def test_only_post_preflight_saves_soc_after_mapping(runner, tmp_path, mode, fault, steps, rc):
    shell, base = runner
    if mode in ("--official-ccu", "--hybrid-ccu"):
        base = dict(base, CCU_LIFETCH_INPUT="/nonexistent/g7", KVAF_CPU_SERVICE_ADDR="")
    trace = tmp_path / "acl_calls"
    run = subprocess.run(["bash", str(shell), mode, "4"], capture_output=True, text=True, timeout=8,
                         env=dict(base, PEER_G2_WORK=str(tmp_path), ACL_FAULT=fault, ACL_TRACE=str(trace)))
    output = run.stdout + run.stderr
    assert run.returncode == rc, output
    assert trace.read_text().splitlines() == steps
    assert ("CARD_PROBE step=soc" in output) == ("soc" in steps)
    assert ("REACHED_OPERATOR_SOURCES" in output) == (rc == 78)
    if rc != 78:
        assert f"FAILED stage=card rc={rc}" in output
    assert [path.read_text() for path in tmp_path.glob("*/soc")] == (
        ["Ascend950DT"] if "soc" in steps and not fault else [])


@pytest.mark.parametrize("fault", ["", "map", "wrong_card", "memory"])
def test_active_worker_card_probe_uses_existing_context(fault, capsys):
    from b16_card_probe import check_active_card
    calls = []
    def mapper(device):
        calls.append(("map", device))
        return (5 if fault == "wrong_card" else 4), (281 if fault == "map" else 0)
    def memory(kind):
        calls.append(("memory", kind))
        return 9 << 30, 32 << 30, (291 if fault == "memory" else 0)
    # No init/set/reset/finalize methods are provided on an active worker.
    acl = SimpleNamespace(rt=SimpleNamespace(get_phy_dev_id_by_user_dev_id=mapper, get_mem_info=memory))
    if fault:
        with pytest.raises(RuntimeError) as error:
            check_active_card(acl, 0, 4)
        if fault != "wrong_card":
            assert str(281 if fault == "map" else 291) in str(error.value)
        assert "ACTIVE_NPU=" not in capsys.readouterr().out
    else:
        check_active_card(acl, 0, 4)
        assert "ACTIVE_NPU=4 logical_device=0 free_GiB=9.00" in capsys.readouterr().out
    assert calls == ([("map", 0)] if fault in ("map", "wrong_card") else [("map", 0), ("memory", 1)])


def test_run_case_checks_bound_torch_device_before_preparing_the_operator(monkeypatch, tmp_path):
    from b16_ccu_probe import run_case
    calls = []
    def set_device(index):
        calls.append(("torch.set_device", index))
    def mapper(index):
        calls.append(("acl.map", index))
        return 4, 0
    def memory(kind):
        calls.append(("acl.memory", kind))
        return 0, 0, 674
    def unexpected(*args, **kwargs):
        pytest.fail("Operator setup ran after the active card's memory query failed")
    modules = {
        "torch": SimpleNamespace(npu=SimpleNamespace(set_device=set_device)), "torch_npu": SimpleNamespace(),
        "acl": SimpleNamespace(rt=SimpleNamespace(get_phy_dev_id_by_user_dev_id=mapper, get_mem_info=memory)),
        "kvaf": SimpleNamespace(__file__=str(tmp_path / "build-npu/python/kvaf/__init__.py")),
        "kvip.runtime.build": SimpleNamespace(build_libraries=unexpected, kvaf_build_paths=unexpected),
        "kvip.runtime.device": SimpleNamespace(query_device_resources=unexpected),
        "v2_bench": SimpleNamespace(captured_residency=unexpected, measure_v2_case=unexpected),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    args = SimpleNamespace(kvaf_root=tmp_path, device=0, physical_device=4, cpu_pull_seed=False)
    with pytest.raises(RuntimeError, match="674"):
        run_case(args)
    assert calls == [("torch.set_device", 0), ("acl.map", 0), ("acl.memory", 1)]
