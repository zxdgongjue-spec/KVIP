# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess

import pytest

import section53_resume as resume


LOW = ('RuntimeError: bs12-seed47-shuffled fused: HBM outside measurement guard '
       'before/after=(97657040896, 98515812352)/(22451134464, 98515812352); replay this arm on an idle card')


def test_only_retry_matching_post_measurement_hbm_drop():
    log = Path('/archive/run.log')
    failed = f'FAILED rc=1 LOG={log}'
    assert resume.rejected_hbm([LOW, failed], 1, log)
    for lines, code in [([LOW, failed], 2), ([LOW, failed], 130), ([LOW], 1),
                        ([LOW, 'FAILED rc=1 LOG=other'], 1), ([LOW, 'device error', failed], 1),
                        ([LOW.replace('22451134464, 98515812352', '22451134464, 98515812000'), failed], 1),
                        ([LOW.replace('22451134464', '97657040896'), failed], 1),
                        (['RuntimeError: HBM unavailable before worker start', failed], 1),
                        (['AssertionError: TopK mismatch', failed], 1)]:
        assert not resume.rejected_hbm(lines, code, log)


def test_restart_exact_pinned_entry_and_retain_validated_measurements(tmp_path, monkeypatch):
    repo = tmp_path/'repo'
    repo.mkdir()
    launcher = repo/resume.LAUNCHER
    launcher.parent.mkdir(parents=True)
    launcher.write_text('''set -eu
test "$PWD" != ""
test "$2" = "$EXPECTED_REV" && test "$3" = 4 && test "$4" = s53-full
test "$RAGGED_MIN_FREE_GIB" = 85
if ! test -d "$CASE_ROOT"; then
    mkdir -p "$CASE_ROOT"
    echo REPLAY_COMPLETE
    exit 0
fi
test -s "$CASE_ROOT/verified.json"
if ! test -e "$CASE_ROOT/rejected"; then
    touch "$CASE_ROOT/rejected"
    echo "$INJECTED_ERROR"
    echo "FAILED rc=1 LOG=$CASE_ROOT/run.log"
    exit 1
fi
echo REPLAY_COMPLETE
''')
    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()
    git('init', '-q')
    git('add', resume.LAUNCHER)
    git('-c', 'user.email=test@example.org', '-c', 'user.name=Test', 'commit', '-qm', 'pinned entry')
    revision = git('rev-parse', 'HEAD')
    monkeypatch.setattr(resume, 'MEASUREMENT', revision)
    monkeypatch.setenv('EXPECTED_REV', revision)
    root = tmp_path/'archive'/'peer-baseline'/'original'
    root.mkdir(parents=True)
    monkeypatch.setenv('CASE_ROOT', str(root))
    monkeypatch.setenv('INJECTED_ERROR', LOW)
    monkeypatch.setenv('RAGGED_MIN_FREE_GIB', '10')
    (root/'section53_session.json').write_text(json.dumps(dict(boot_id='boot', physical_npu=4,
                                                              test_sha=revision, hbm_min_free_gib=85)))
    (root/'verified.json').write_text('previously passed')
    with pytest.raises(ValueError):
        resume.run(repo, root, 0, 'boot')
    assert not (root/'rejected').exists()
    assert resume.run(repo, root, 4, 'boot') == 0
    assert (root/'verified.json').read_text() == 'previously passed'
    (root/'rejected').unlink()
    monkeypatch.setenv('INJECTED_ERROR', 'AssertionError: TopK mismatch')
    assert resume.run(repo, root, 4, 'boot') == 1

    fresh = root.with_name('fresh')
    monkeypatch.setenv('CASE_ROOT', str(fresh))
    with pytest.raises(SystemExit, match='No prior'):
        resume.run(repo, fresh, 4, 'boot')
    assert not fresh.exists()
    assert resume.run(repo, fresh, 4, 'boot', start_or_resume=True) == 0
    assert fresh.is_dir()
    with pytest.raises(ValueError, match='does not match'):
        resume.run(repo, root, 4, 'other-boot', start_or_resume=True)
