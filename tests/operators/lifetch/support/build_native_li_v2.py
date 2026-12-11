# SPDX-License-Identifier: Apache-2.0
"""Build the SDK-only ACLNN bridge for native LI v2, with no PyTorch C++ dependency."""

import argparse
import json
import os
import platform
import subprocess
import tempfile
from pathlib import Path


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cann", type=Path, required=True)
    ap.add_argument("--output", type=Path, required=True)
    args = ap.parse_args()
    sdk = args.cann.resolve(strict=True)
    source = Path(__file__).resolve().with_name("native_li_v2.cpp")
    candidates = [sdk / (platform.machine() + "-linux"), sdk]
    tree = next(
        (
            p
            for p in candidates
            if (p / "include/aclnn/acl_meta.h").is_file() and (p / "lib64/libnnopbase.so").is_file()
        ),
        None,
    )
    if tree is None:
        raise SystemExit("CACHEOS_BLOCKED=LI_v2_CANN_build_headers_or_libraries_missing")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as td:
        product = Path(td) / "li_v2.so"
        subprocess.run(
            [
                os.environ.get("CXX", "g++"),
                "-std=c++17",
                "-O2",
                "-fPIC",
                "-shared",
                "-Wl,-z,defs",
                "-I" + str(tree / "include"),
                str(source),
                "-L" + str(tree / "lib64"),
                "-Wl,-rpath," + str(tree / "lib64"),
                "-lnnopbase",
                "-lascendcl",
                "-ldl",
                "-o",
                str(product),
            ],
            check=True,
            timeout=180,
        )
        product.replace(args.output)
    print("CACHEOS_LI_V2_BRIDGE=" + json.dumps({"library": str(args.output.resolve()), "cann": str(sdk)}))


if __name__ == "__main__":
    main()
