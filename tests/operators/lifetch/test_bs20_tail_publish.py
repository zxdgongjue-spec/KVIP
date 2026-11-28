# SPDX-License-Identifier: Apache-2.0
import contextlib
import hashlib
import io
import json
from pathlib import Path
import sys
import tarfile
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().with_name("support")))
from publish_bs20_tail import CARDS, REPORTS, members, publish, read_receipt, verify_bundle


def put_files(root, card):
    for name in members():
        path = root / name
        path.parent.mkdir(exist_ok=True, parents=True)
        data = {}
        if path.name == "tail-diagnostic.json":
            group, arm, _ = name.split("/")
            data = dict(identity=dict(group=int(group[1:]), batch=20, physical_npu=card),
                        bs20_arm=arm, correctness="PASS", diagnostic_calls=10)
        path.write_text(json.dumps(data))


class ReturnFileTest(unittest.TestCase):
    def test_receipt_copy_recovery_and_offline_rebuild(self):
        for site, card in CARDS.items():
            with self.subTest(site=site), tempfile.TemporaryDirectory() as temp:
                work = Path(temp).resolve()
                source = work / "peer-baseline" / ("bs20-tail-packed-" + site + "-" + "a"*40)
                put_files(source, card)
                old = work / "random-private-dir" / "result.tar.gz"
                old.parent.mkdir(mode=0o700)
                with tarfile.open(old, "w:gz") as tar:
                    for name in members():
                        tar.add(source/name, arcname=name)
                sha = hashlib.sha256(old.read_bytes()).hexdigest()
                run = work / "job"
                run.mkdir()
                support = run / "src/tests/operators/lifetch/support"
                log = run / "run.log"
                completed = f"DIAGNOSTICS_COMPLETE new_cells=4 reused_cells=0 RESULT_ROOT={source}\n"
                header = f"RESULT_ROOT={source}\n"
                log.write_text(header + f"RETURN_FILE={old} bytes={old.stat().st_size} sha256={sha}\n" + completed)
                origin, *receipt = read_receipt(log)
                with contextlib.redirect_stdout(io.StringIO()) as first:
                    publish(origin, work, support, receipt)
                dest = work / f"{site}-NPU{card}-BS20-tail-clock-pure-get-aaaaaaaa.tar.gz"
                self.assertEqual(dest.stat().st_mode & 0o777, 0o644)
                self.assertEqual(old.read_bytes(), dest.read_bytes())
                self.assertEqual(first.getvalue().splitlines()[-1], f"RETURN_FILE={dest}")
                log.write_text(header + first.getvalue() + completed)
                self.assertEqual(read_receipt(log), (source, dest, dest.stat().st_size, sha))
                with self.assertRaisesRegex(ValueError, "Incorrect diagnostic"):
                    verify_bundle(dest, 7 - card)
                old.unlink()
                dest.unlink()
                support.mkdir(parents=True)
                for name in REPORTS.values():
                    (support/name).write_text("import pathlib, sys\npathlib.Path(sys.argv[-1]).write_text('{}')\n")
                with contextlib.redirect_stdout(io.StringIO()):
                    publish(origin, work, support, receipt)
                verify_bundle(dest, card)
                with tarfile.open(dest) as archive:
                    self.assertEqual(len(archive.getmembers()), 16)
                published = dest.read_bytes()
                (source/"g4/fixed/hbm.txt").unlink()
                with self.assertRaises(FileNotFoundError):
                    publish(origin, work, support, receipt)
                self.assertEqual(dest.read_bytes(), published)
