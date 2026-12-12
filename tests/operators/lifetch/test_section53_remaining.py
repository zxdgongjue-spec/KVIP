# SPDX-License-Identifier: Apache-2.0
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import section53_clocks
import section53_matrix as study
import section53_report
import section53_resume as resume


@pytest.mark.parametrize(('first', 'fast'), [(43, False), (46, False), (46, True)])
def test_suffix_keeps_global_rotation_all_policies_and_same_card(tmp_path, monkeypatch, first, fast):
    planned = list(study.inputs.fixtures('s53-full'))
    assert len(planned) == 99
    assert planned[41:43] == [(12, 47, 'long_high'), (12, 47, 'shuffled')]
    assert planned[44:46] == [(16, 11, 'short_high'), (16, 11, 'long_high')]
    full_report = tmp_path / 's53-full_results.json'
    full_report.write_text('existing full matrix checkpoint')
    original_prepare = study.prepare
    expected, measured, expected_labels = [], [], []
    expected_suffix = '-fast' if fast else ''
    publish_status = []

    def prepare(key):
        specs = original_prepare(key)
        policies = study.inputs.POLICIES
        active = policies
        if fast and key[1:] != (11, 'shuffled'):
            active = ('arrival', 'native', 'short', 'miss', 'joint', 'ratio')
        for block, position, arm, policy, aliases in study.matrix.schedule(specs, planned.index(key), policies):
            labels = [name for name in (policy, *aliases) if name in active]
            if labels:
                expected.append((key, block, position, arm, policy))
                expected_labels.extend((key, block, arm, name) for name in labels)
        return specs

    def measure(root, sdk, prefix, base, products, spec, block, position, arm, policy):
        assert root == tmp_path and base['physical_npu'] == 4 and base['test_sha'] == resume.MEASUREMENT
        key = (spec['bs'], spec['seed'], spec['mix'])
        measured.append((key, block, position, arm, policy))
        return dict(key=key, block=block, arm=arm, policy=policy)

    def publish(out, records, mode, status, jobs, **kwargs):
        assert kwargs == (dict(fast=True) if fast else {})
        assert mode == 's53-full' and out == tmp_path / f'fixtures-{first}-99{expected_suffix}' and out.is_dir()
        assert jobs == planned[first - 1:]
        if status == 'complete':
            assert [(r['key'], r['block'], r['arm'], r['policy']) for r in records] == expected_labels
            assert len(records) == (796 if fast else len(jobs) * 2 * len(section53_report.ARMS))
        publish_status.append(status)
        return out / 's53-full_results.json', out / 's53-full_summary.md'

    monkeypatch.setenv('RAGGED_TEST_SHA', resume.MEASUREMENT)
    monkeypatch.setenv('RAGGED_MAIN_SHA', 'main')
    monkeypatch.setenv('RAGGED_DEVICE', '0')
    monkeypatch.setenv('RAGGED_MIN_FREE_GIB', '85')
    monkeypatch.delenv('RAGGED_S53_SERIAL_ORIGIN', raising=False)
    read_text = Path.read_text
    monkeypatch.setattr(Path, 'read_text', lambda p, *a, **kw:
                        'boot12' if str(p) == '/proc/sys/kernel/random/boot_id' else read_text(p, *a, **kw))
    monkeypatch.setattr(study.matrix.replay, 'cpu_prefix', lambda: [])
    monkeypatch.setattr(study.matrix, 'load_products', lambda *_:
                        ({'fused_library': 'fused'}, {'li_v2_provider': 'LIv2', 'product_hashes': {}}))
    monkeypatch.setattr(study, 'prepare', prepare)
    monkeypatch.setattr(study.matrix, 'measure', measure)
    monkeypatch.setattr(study, 'attach_stage_times', lambda *_: None)
    monkeypatch.setattr(section53_clocks, 'collect', lambda *_: None)
    monkeypatch.setattr(section53_report, 'publish', publish)
    study.execute(SimpleNamespace(mode='s53-full', root=tmp_path, kvaf_root=tmp_path, card=4,
                                  first_fixture=first, fast=fast))
    assert measured == expected
    if first == 46:
        assert len(measured) == (664 if fast else 1056)
    assert publish_status == ['in_progress'] * (100 - first) + ['complete']
    assert full_report.read_text() == 'existing full matrix checkpoint'


@pytest.mark.parametrize(('option', 'mode', 'log_name'), [
    ('after_b16_42', 's53-remaining', 's53-43-99-run.log'),
    ('after_b20_45', 's53-after-45', 's53-46-99-run.log'),
    ('after_b20_45', 's53-after-45-fast', 's53-46-99-fast-run.log'),
])
def test_controller_recovery_uses_subset_log_and_original_measurement_identity(tmp_path, monkeypatch, option,
                                                                            mode, log_name):
    repo = tmp_path / 'repo'
    launcher = repo / resume.LAUNCHER
    launcher.parent.mkdir(parents=True)

    def git(*args):
        return subprocess.check_output(['git', '-C', str(repo), *args], text=True).strip()

    git('init', '-q')
    launcher.write_text('exit 99\n')
    git('add', resume.LAUNCHER)
    git('-c', 'user.email=test@example.org', '-c', 'user.name=Test', 'commit', '-qm', 'measurement')
    measurement = git('rev-parse', 'HEAD')
    monkeypatch.setattr(resume, 'MEASUREMENT', measurement)
    launcher.write_text('''set -eu
[[ "$2" == "$EXPECTED_CONTROLLER" && "$3" == 4 && "$4" == "$EXPECTED_MODE" ]]
[[ -s "$CASE_ROOT/section53_session.json" && "$RAGGED_MIN_FREE_GIB" == 85 ]]
if [[ ! -e "$CASE_ROOT/attempted" ]]; then
    touch "$CASE_ROOT/attempted"
    echo "RuntimeError: bs12-seed47-shuffled fused: HBM outside measurement guard before/after=(97657040896, 98515812352)/(22451134464, 98515812352); replay this arm on an idle card"
    echo "FAILED rc=1 LOG=$CASE_ROOT/$EXPECTED_LOG"
    exit 1
fi
''')
    git('add', resume.LAUNCHER)
    git('-c', 'user.email=test@example.org', '-c', 'user.name=Test', 'commit', '-qm', 'controller')
    controller = git('rev-parse', 'HEAD')
    monkeypatch.setenv('EXPECTED_CONTROLLER', controller)
    monkeypatch.setenv('EXPECTED_MODE', mode)
    monkeypatch.setenv('EXPECTED_LOG', log_name)
    root = tmp_path / 'peer-baseline' / 'measurement'
    root.mkdir(parents=True)
    monkeypatch.setenv('CASE_ROOT', str(root))
    (root / 'section53_session.json').write_text(json.dumps(dict(boot_id='b12', physical_npu=4,
                                                                  test_sha=measurement, hbm_min_free_gib=85)))
    assert resume.run(repo, root, 4, 'b12', start_or_resume=True, fast=mode.endswith('-fast'),
                      **{option: controller}) == 0
    assert (root / 'attempted').exists()
    with pytest.raises(ValueError, match='physical NPU4'):
        resume.run(repo, root, 0, 'b12', **{option: controller})
    with pytest.raises(ValueError, match='controller commit SHA'):
        resume.run(repo, root, 4, 'b12', **{option: 'branch'})


def test_fast_requires_the_b24_range(tmp_path):
    with pytest.raises(ValueError, match='--after-b20-45'):
        resume.run(tmp_path, tmp_path, 4, 'boot', after_b16_42='a' * 40, fast=True)
    with pytest.raises(ValueError, match='--first-fixture 46'):
        study.execute(SimpleNamespace(first_fixture=43, fast=True))
