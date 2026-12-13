# SPDX-License-Identifier: Apache-2.0
import json
from copy import deepcopy

import pytest

from b16_ccu_probe import STREAM_CCU_ARMS, STREAM_CCU_PREFILLED, compare_audit
from b16_ccu_tuning import AIV, print_tuning, rank, tune
from b16_targeted_report import targeted_report
from reporting import timing_summary
from test_b16_targeted import targeted_records


def test_rank_requires_both_metrics_and_excludes_other_references():
    times = {k: timing_summary([105] * 10) for k in STREAM_CCU_ARMS}
    times[AIV] = timing_summary([100] * 10)
    times["historical-ccu"] = timing_summary([50] * 10)
    times["ccu-post7-stream1"] = timing_summary([10] + [101] * 9)
    times["ccu-post7-c32-a15"] = timing_summary([99] * 10)
    rows = rank(times)
    assert len(rows) == len(STREAM_CCU_PREFILLED) == 17
    assert rows[0]["arm"] == "ccu-post7-c32-a15" and rows[0]["beat_aiv"]
    assert rows[1]["arm"] == "ccu-post7-stream1" and not rows[1]["beat_aiv"]
    assert rows[0]["credit"] == 32 and rows[0]["ahead"] == 15


def test_holdout_preserves_selection_and_rejects_wrong_program(monkeypatch, tmp_path, capsys):
    records = targeted_records(monkeypatch, STREAM_CCU_ARMS)
    key = "ccu-post7-c8-a4"
    records[key]["timing"] = timing_summary([10] * 10)
    audit = compare_audit(list(records.values()), STREAM_CCU_ARMS)
    report = targeted_report(audit, records, stream_ccu=True)
    folder = tmp_path / "confirm"
    first = tune(report, records, folder)
    assert first["selected"] == key and first["confirmation"] is None
    folder.mkdir()
    (folder / "selected").write_text(key + "\n")
    fresh = deepcopy(records[key])
    fresh["timing"] = timing_summary([500] * 10)
    (folder / f"{key}.json").write_text(json.dumps(fresh))
    (folder / f"{AIV}.json").write_text(json.dumps(records[AIV]))
    result = tune(report, records, folder)
    assert not result["confirmation"]["beat_aiv_both_rounds"]
    assert result["ranking"] == first["ranking"]
    print_tuning(result)
    assert "beat_aiv_both_rounds=NO" in capsys.readouterr().out
    fresh["timing"] = timing_summary([12] * 10)
    (folder / f"{key}.json").write_text(json.dumps(fresh))
    assert tune(report, records, folder)["confirmation"]["beat_aiv_both_rounds"]
    fresh["ccu_ready"]["post_credit"] = 16
    (folder / f"{key}.json").write_text(json.dumps(fresh))
    with pytest.raises(ValueError, match="changed operator"):
        tune(report, records, folder)
    (folder / "selected").write_text("ccu-post7-c8-a8")
    with pytest.raises(ValueError, match="screened selection"):
        tune(report, records, folder)
