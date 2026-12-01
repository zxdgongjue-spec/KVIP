# NextGen V4 C2.4 / C2.5-A Host Memory and Planner Profiling

## 1. Scope

This branch is based on the exact C2.3 Host Planner Workspace implementation
(f3cf1cc14d718ce64a6ab1daa14f99ed3ec5e6d5).

It contains:

- C2.4 compact Planner storage changes.
- C2.4 compile-time layout and workspace budget assertions.
- Updated C2.3 differential-test workspace budget.
- C2.5-A test-only profiling shim, Python test, and reproducible runner.

No production Forward, DevicePlan, H2D, Prefetch, GM Bypass, or UB scheduling
behavior is changed by this branch.

## 2. C2.4 compact Planner storage

The C2.3 implementation reduced the largest Host stack frame from 109,472 B
to 4,864 B by moving candidate and temporary Plan storage into a per-thread
PlannerWorkspace.

C2.3 measured:

- Workspace: 120,304 B per thread.
- Exact output equivalence: 7 cases, 14 serial calls.
- Thread-local isolation: 56 parallel calls across 8 workers.
- All semantic output fields exact.

C2.4 reduces the persistent workspace footprint without changing candidate
generation, plan ranking, admission, or output packing:

| Field | C2.3 | C2.4 |
|---|---:|---:|
| Task | 16 B | 8 B |
| Plan::next[MAX] | int32_t | int16_t |
| Plan::head[C] / tail[C] | int32_t | int16_t |
| Plan | larger | 3,228 B |
| PlannerWorkspace | 120,304 B | compile-time cap 70 KiB |

load, trunks, and nt remain 32-bit integers. shards and planner
statistics retain their existing widths.

The compact fields are bounded by the frozen B16/Q4 geometry:

- b is in [0, 15].
- g is in [0, 1].
- S2 tile coordinates are at most 524288 / 128 = 4096.
- Task indices are in [0, 255].

The source includes static assertions for the Task layout, Plan layout,
coordinate/index bounds, and the 70 KiB PlannerWorkspace ceiling.

The first local C2.4 attempt failed compilation because it retained the old
sizeof(Task)==16 assertion after changing Task to 8 bytes. This branch
replaces that stale assertion; it does not retain both assertions.

Acceptance still requires a fresh build and exact C2.3 differential run.
The earlier C2.3 PASS does not automatically certify C2.4.

## 3. C2.5-A measurement boundaries

The C2.5-A profile shim includes the exact mtp_planner.cpp translation unit
and adds a test-only entry point that times these stages:

1. Thread-local PlannerWorkspace first-use initialization.
2. geometry().
3. select_plan() — candidate generation, scoring, and selection.
4. pack_mtp() — construction of the MtpPacked result.
5. Total internal call time.

It also calls the ordinary mtp_plan() entry point and compares the complete
MtpPacked result byte-for-byte against the instrumented entry point.

The profile shim is compiled only by the experiment runner. It is not added
to a production CMake target and does not change the production ABI.

This is Host-only profiling. It does not measure:

- DevicePlan Pack.
- H2D enqueue or completion.
- ACL/CANN runtime overhead.
- NPU Kernel execution.
- Prefetch/compute overlap.
- Score GM Bypass or UB resource contention.

Those require separate measurements and must not be inferred from this report.

## 4. Workload and sampling

The Python test uses the same seven named planner workload families:

- smoke
- smoke_q2
- v05
- v07
- v08
- v09
- v10

Both Planner modes are measured. Default settings:

- 300 paired warm samples per case/mode.
- 30 warm-up iterations per case/mode.
- 8 concurrent worker threads.
- 100 warm calls per concurrent worker, after its first TLS call.

The output includes P50/P95/P99/mean for normal and instrumented wall time,
per-stage timing, first-call TLS cost, instrumentation overhead, and
concurrent throughput.

Normal/profile output equivalence is checked before any case is marked PASS.

## 5. Reproducible command

Run from the committed C2.5 worktree on the A5 host:

    set -Eeuo pipefail

    WT=/path/to/KVIP-c25
    BASE_WT=/path/to/KVIP-c222-async
    OUT=/tmp/nextgen-c25-host-profile-YYYYMMDD
    PYTHON=/usr/local/python3.12.13/bin/python3

    test ! -e "$OUT"

    PYTHON="$PYTHON" CXX=g++ \
    bash "$WT/tests/operators/lifetch/experiments/run_nextgen_v4_c25_host_profile.sh" \
      "$WT" "$BASE_WT" "$OUT" \
      2>&1 | tee "$OUT.runner.log"

    grep -Fxq C25_HOST_PROFILE_PASS "$OUT.runner.log"
    echo C25_HOST_PROFILE_ACCEPTED

The runner first verifies the C2.2 baseline worktree is clean and pinned to
b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7. It then executes the C2.3
differential/stack runner against the C2.4 candidate and requires exact output
equivalence plus the stack-frame budget before starting C2.5 profiling.

It uses set -Eeuo pipefail, validates the candidate worktree and committed
test-file hashes, checks source layout assertions, compiles the profiling
library with -Wall -Wextra -Werror -fstack-usage, checks exported symbols,
validates Python/Shell syntax, runs the test, and verifies SHA256 evidence.
Any failed stage terminates the runner without emitting the final PASS marker.

## 6. Expected artifacts

The output directory contains:

- source-commit.txt
- compiler.txt, python.txt
- c24-differential/ (baseline/candidate libraries, planner-diff.json, stack reports)
- c24-differential.log
- libc25_host_profile.so, profile.o, profile.su
- profile.log, profile.json
- input-sha256.txt, evidence-sha256.txt

Keep the complete output directory with the branch/commit identifier when
recording results.

## 7. Acceptance gates

C2.4:

- Compile succeeds with -Wall -Wextra -Werror.
- sizeof(Task) == 8.
- sizeof(Plan) == 3228.
- sizeof(PlannerWorkspace) <= 70 KiB.
- Exact differential output matches C2.3 baseline across all seven cases
  and both modes.
- Thread-local isolation remains exact under parallel calls.

C2.5-A:

- Profile library exports mtp_plan_profile and mtp_workspace_bytes.
- Workspace size is in [60 KiB, 70 KiB].
- Normal and instrumented MtpPacked outputs are byte-identical.
- All 14 case/mode combinations complete.
- Eight-worker concurrent test completes.
- Input and evidence SHA256 checks pass.

A PASS on C2.5-A certifies only Host Planner profiling correctness and
measurement integrity. It is not a production Forward acceptance gate.
