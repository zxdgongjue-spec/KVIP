# SPDX-License-Identifier: Apache-2.0
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from support import packed_hbm as hbm


SMI = """| NPU ID | Name | Health | Power(W) Temp(C) Hugepages-Usage(page) |
| | | Bus-Id | NPU Util(%) Memory-Usage(MB) HBM-Usage(MB) |
| 0 | Ascend950DT | OK | 392.3 35 0 / 0 |
| | | NA | 0 0 / 0 5094 / 98304 |
+=================+
| 7 | Ascend950DT | OK | 388.8 33 0 / 0 |
| | | NA | 0 0 / 0 8452 / 98304 |
"""


def acl(*measurements):
    return SimpleNamespace(get_phy_dev_id_by_user_dev_id=Mock(return_value=(0, 0)),
                           set_device=Mock(return_value=0), get_mem_info=Mock(side_effect=measurements))


def test_low_hbm_brackets_same_acl_context(monkeypatch, capsys):
    total = 92*hbm.GIB
    low = (4*hbm.GIB, total, 0)
    recovered = (90*hbm.GIB, total, 0)
    run = Mock(return_value=SimpleNamespace(returncode=0,stdout=SMI))
    monkeypatch.setattr(hbm.subprocess, "run", run)
    for after in (low, recovered):
        rt = acl(low, after)
        assert hbm.snapshot(rt, "0", 32) == after[:2]
        assert rt.get_mem_info.call_count == 2
        rt.set_device.assert_called_once_with(0)
        assert "smi_used_MB=5094 smi_total_MB=98304" in capsys.readouterr().out
    assert run.call_args.kwargs["timeout"] == 5
    assert "smi_used_MB=8452" in hbm.smi_card_usage(SMI, "7")
    assert "smi=card_row_unavailable" == hbm.smi_card_usage(SMI, "3")
    assert "smi=unrecognized_table" == hbm.smi_card_usage("bad", "0")


@pytest.mark.parametrize("batch,free", [(None, 4), (32, 90)])
def test_default_and_sufficient_memory_skip_management_tool(monkeypatch,batch,free):
    run = Mock()
    monkeypatch.setattr(hbm.subprocess, "run", run)
    sample = (free*hbm.GIB, 92*hbm.GIB, 0)
    rt = acl(sample)
    assert hbm.snapshot(rt, "0", batch) == sample[:2]
    rt.get_mem_info.assert_called_once_with(1)
    run.assert_not_called()


def test_timed_out_smi_and_bad_acl_do_not_admit(monkeypatch,capsys):
    monkeypatch.setattr(hbm.subprocess, "run", Mock(side_effect=hbm.subprocess.TimeoutExpired("npu-smi",5)))
    low = (4*hbm.GIB, 92*hbm.GIB, 0)
    with pytest.raises(RuntimeError, match="get_mem_info"):
        hbm.snapshot(acl(low,(91*hbm.GIB,92*hbm.GIB,7)), "0",32)
    assert "smi=TimeoutExpired" in capsys.readouterr().out


def test_child_receipt_is_forwarded_without_overriding_acl(monkeypatch,capsys):
    evidence = "HBM_COMPARE physical_NPU=0 smi_used_MB=5094"
    monkeypatch.setattr(hbm.subprocess,"run",Mock(return_value=SimpleNamespace(
        returncode=0,stdout=f"{evidence}\nHBM_BYTES 4096 8192\n")))
    assert hbm.probe("0",compare_batch=32) == (4096,8192)
    assert capsys.readouterr().out.strip() == evidence
