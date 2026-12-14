# SPDX-License-Identifier: Apache-2.0
"""CPU-only graph ordering test. KVAF_FANIN_SDK optionally checks the full post-official tree."""
import os
import subprocess
from pathlib import Path


LIFETCH = Path(__file__).resolve().parent
PATCH = LIFETCH.parents[2] / "scripts/patches/kvaf-ccu-worker-fanin.patch"
HEADER = Path("access_operator/algorithms/get/direct/urma_ccu/include/ccu_graph_worker_schedule.h")


def test_worker_fanin(tmp_path):
    # Full context lets us apply the actual header hunk offline. Pin its input
    # independently so this fixture cannot drift away from the tested SDK.
    text = PATCH.read_text()
    hunk = text.split("diff --git")[1].splitlines()[5:]
    header = tmp_path / HEADER
    header.parent.mkdir(parents=True)
    header.write_text("".join(line[1:] + "\n" for line in hunk if line.startswith((" ", "-"))))
    digest = subprocess.check_output(["git", "hash-object", str(header)], text=True).strip()
    assert digest == "e416c84e227f09df1f8663240d5b3bda62c3784b"
    subprocess.run(["git", "apply", f"--include={HEADER}", str(PATCH)], cwd=tmp_path, check=True)
    assert 'std::getenv("KVAF_CCU_POST_FANIN")' in text
    assert "chain && disjoint && worker_count == 7U && fan_in_env" in text
    assert 'std::strcmp(fan_in_env, "1") == 0' in text
    assert text.count("[KVAF_CCU] GRAPH_FANIN workers=7 root_waits=1") == 1

    (tmp_path / "acl").mkdir()
    (tmp_path / "acl/acl.h").write_text("""#pragma once
using aclError = int;
using aclrtEvent = void*;
using aclrtStream = void*;
constexpr int ACL_SUCCESS = 0;
extern "C" aclError aclrtRecordEvent(aclrtEvent, aclrtStream);
extern "C" aclError aclrtStreamWaitEvent(aclrtStream, aclrtEvent);
""")
    sources = [LIFETCH / "support/worker_fanin_model.cpp"]
    includes = [f"-I{tmp_path}", f"-I{header.parent}"]
    if sdk_dir := os.getenv("KVAF_FANIN_SDK"):
        sdk = Path(sdk_dir).resolve()
        subprocess.run(["git", "apply", "--check", str(PATCH)], cwd=sdk, check=True)
        includes.append(f"-I{sdk / 'common/include'}")
        sources.append(sdk / "tests/ccu_graph_worker_schedule_test.cc")
    else:
        (tmp_path / "status.h").write_text("""#pragma once
#include <string>
namespace kvaf {
struct Status {
  bool good;
  bool ok() const { return good; }
  static Status OK() { return {true}; }
  static Status InvalidState(std::string) { return {false}; }
  static Status DeviceError(std::string) { return {false}; }
};
}
""")
    for source in sources:
        binary = tmp_path / source.stem
        subprocess.run([os.getenv("CXX", "c++"), "-std=c++17", "-Wall", "-Wextra", "-Werror",
                        *includes, str(source), "-o", str(binary)], check=True)
        subprocess.run([str(binary)], check=True)
