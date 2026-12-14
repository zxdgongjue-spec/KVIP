# SPDX-License-Identifier: Apache-2.0
from pathlib import Path
import shutil
import subprocess

import pytest


def test_fifo_post_install_slices_and_fallback(tmp_path):
    cc = shutil.which("c++")
    if not cc:
        pytest.skip("C++ compiler required")
    folder = Path(__file__).resolve().parent
    operator = folder.parents[2] / "csrc/operators/lifetchv2"
    binary = tmp_path / "post_fifo_test"
    subprocess.run([cc, "-std=c++17", "-I", str(operator / "include"), "-I", str(operator / "op_kernel"),
                    str(folder / "support/v2_post_fifo_test.cpp"), "-o", str(binary)], check=True)
    subprocess.run([str(binary)], check=True)
