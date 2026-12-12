"""Exercise the host launch ABI and device descriptor semantics without transport hardware."""
import shutil
import subprocess
from pathlib import Path

import pytest


OPERATOR = Path(__file__).resolve().parents[3] / "csrc/operators/lifetchv2"


def test_launch_and_descriptor_publication(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required")
    acl = tmp_path / "acl"
    acl.mkdir()
    (acl / "acl.h").write_text("#define ACL_SUCCESS 0\n#define ACL_ERROR_INVALID_PARAM 7\n")
    binary = tmp_path / "export_test"
    subprocess.run([
        compiler, "-std=c++17", "-pthread", "-I", str(tmp_path), "-I", str(OPERATOR / "include"),
        "-I", str(OPERATOR / "op_host"), "-I", str(OPERATOR / "op_kernel"),
        str(Path(__file__).with_name("support") / "v2_export_abi_test.cpp"),
        "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)


def test_post_stripe_layout(tmp_path):
    compiler = shutil.which("c++")
    if not compiler:
        pytest.skip("C++ compiler required")
    binary = tmp_path / "stripe_test"
    subprocess.run([
        compiler, "-std=c++17", "-O2", "-I", str(OPERATOR / "include"),
        str(Path(__file__).with_name("support") / "v2_post_stripe_test.cpp"), "-o", str(binary),
    ], check=True)
    subprocess.run([str(binary)], check=True)
