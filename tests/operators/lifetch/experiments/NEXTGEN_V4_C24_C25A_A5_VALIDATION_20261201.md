# NextGen V4 C2.4 / C2.5-A A5 Host Validation Report

- Date: 2026-12-01
- Candidate commit tested: \`f40bcbb7ad0e88437125538ba70e77d34292500f\`
- Candidate branch: \`experiment/nextgen-v4-c25-host-profile\`
- Baseline commit: \`b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7\`
- Host shown in terminal: \`a5-20\`
- Python: \`/usr/local/python3.12.13/bin/python3\`
- Compiler command: \`g++\` (exact version is retained in the run artifact \`compiler.txt\`)
- Output directory: \`/tmp/nextgen-c25-host-profile-20261201-repo1\`

## 1. Acceptance summary

The supplied A5 terminal log contains all required success markers:

- \`C25_SOURCE_VALIDATION_PASS\`
- \`C23_PLANNER_EXACT_EQUIVALENCE_PASS\`
- \`C23_STACK_FRAME_BUDGET_PASS\`
- \`C23_HOST_WORKSPACE_AUDIT_PASS\`
- \`C24_EXACT_EQUIVALENCE_PASS\`
- \`C25_SCRIPT_SYNTAX_PASS\`
- \`C25_PROFILE_BUILD_PASS\`
- \`C25_HOST_PLANNER_PROFILE_PASS\`
- \`C25_HOST_PROFILE_PASS\`
- \`C2_4_C2_5_A_ACCEPTED\`

All listed input/evidence SHA256 checks in the supplied log returned \`OK\`.

**Result:** C2.4 compact Planner and C2.5-A Host-only profiling passed the committed runner on the A5 host. This does not certify production Forward integration, DevicePlan Pack, H2D, ACL/CANN, NPU execution, Prefetch overlap, GM Bypass, or UB contention.

## 2. C2.4 compact Planner results

### 2.1 Exact output equivalence

The candidate was built against the pinned C2.2 baseline and compared over:

- 7 workload fixtures.
- 2 Planner modes per fixture.
- 14 serial baseline/candidate comparisons.
- 56 candidate parallel calls across 8 Python worker threads.
- All compared semantic output fields matched exactly.
- Workspace reported by the candidate: 66,544 bytes per thread.

The test compares the semantic MTP output fields, including active task/row data, offsets, visible values, features, loads, and the predicted/base values. It is not an exhaustive proof over every possible B16/Q4 input.

### 2.2 Stack-frame report

| Metric | Baseline | Candidate |
|---|---:|---:|
| Maximum single-function GCC \`.su\` frame | 109,472 B | 2,576 B |
| Function with maximum frame | \`mtp_plan\` | \`generate\` |
| Candidate \`mtp_plan\` frame | — | 2,032 B |

The maximum reported single-function frame fell by 97.65%, or about 42.5x.

This is a per-function static frame comparison from GCC \`.su\` output. It is not a measurement of the cumulative nested call-chain high-water mark or total thread stack residency.

### 2.3 Workspace compaction

The candidate Workspace is 66,544 B (64.984 KiB) per thread and satisfies the 70 KiB compile-time ceiling.

Compared with the previously recorded C2.3 Workspace size of 120,304 B, the current size is lower by 53,760 B (44.69%) per thread. This is a comparison with the earlier C2.3 measurement, not a separately rebuilt C2.3 library in this run.

The compact layout uses:

- \`Task\`: 8 B.
- \`Plan\`: 3,228 B.
- \`Plan::next\`, \`head\`, and \`tail\`: 16-bit indices.
- 32-bit load/trunk/task-count accounting fields remain unchanged.

The 16-bit ranges are bounded by the current frozen B16/Q4 geometry: task coordinates are at most 4,096 tiles and task indices at most 255, with -1 retained as the empty-link sentinel.

## 3. C2.5-A Host Planner profile

The test measures the exact \`geometry()\`, \`select_plan()\`, and \`pack_mtp()\` functions in the planner translation unit through a test-only profiling shim. It compares normal and instrumented \`MtpPacked\` output byte-for-byte.

Default test settings:

- 300 paired warm samples per case/mode.
- 30 warm-up iterations per case/mode.
- 7 fixtures × 2 modes = 14 case/mode combinations.
- 8 concurrent workers, each with 1 first-use call and 100 warm calls.

### 3.1 Warm P50 results

All times below are microseconds.

| Case | Mode | Normal P50 | Profile P50 | Geometry | Select Plan | Pack MTP |
|---|---:|---:|---:|---:|---:|---:|
| smoke | 0 | 2.38 | 2.75 | 0.160 | 0.510 | 0.370 |
| smoke | 1 | 2.41 | 2.77 | 0.160 | 0.530 | 0.380 |
| smoke_q2 | 0 | 2.39 | 2.77 | 0.160 | 0.510 | 0.370 |
| smoke_q2 | 1 | 2.40 | 2.79 | 0.160 | 0.540 | 0.370 |
| v05 | 0 | 2.43 | 2.78 | 0.170 | 0.510 | 0.370 |
| v05 | 1 | 86.66 | 86.94 | 0.160 | 84.460 | 0.540 |
| v07 | 0 | 2.39 | 2.76 | 0.160 | 0.510 | 0.370 |
| v07 | 1 | 80.21 | 80.56 | 0.160 | 78.130 | 0.440 |
| v08 | 0 | 2.40 | 2.77 | 0.170 | 0.520 | 0.370 |
| v08 | 1 | 65.42 | 65.67 | 0.170 | 63.280 | 0.450 |
| v09 | 0 | 2.40 | 2.77 | 0.160 | 0.510 | 0.380 |
| v09 | 1 | 79.70 | 80.13 | 0.160 | 77.710 | 0.450 |
| v10 | 0 | 2.40 | 2.75 | 0.160 | 0.510 | 0.370 |
| v10 | 1 | 80.70 | 81.04 | 0.160 | 78.630 | 0.450 |

### 3.2 Main performance finding

For the search-heavy mode-1 cases v05/v07/v08/v09/v10:

- Normal Planner P50: 65.42–86.66 us.
- \`select_plan()\` P50: 63.28–84.46 us.
- Geometry P50: 0.16–0.17 us.
- MTP output packing P50: 0.44–0.54 us.
- \`select_plan()\` accounts for approximately 96.7%–97.5% of the normal-call P50.

Therefore, the current local Host Planner hot path is candidate generation, candidate feature evaluation, admission/ranking, and effective-target search inside \`select_plan()\`. Geometry and final MTP packing are not the first optimization targets based on these measurements.

The current profile does not split \`select_plan()\` internally. It cannot yet attribute the 63–84 us to \`generate()\`, its capacity attempts, \`effective()\` target candidates, \`mf()\` feature scans, Plan copies/resets, deduplication, or final ranking individually.

For mode 0, which sets the baseline flag and returns after constructing the Count plan, normal P50 is 2.38–2.43 us. The short smoke mode-1 cases also remain around 2.40 us, consistent with the early-gate path avoiding the full candidate search. The log does not print the selected gate field, so the exact gate hit should be recorded in the next instrumentation pass.

### 3.3 Instrumentation overhead

The observed normal/profile P50 difference is approximately:

- Search-heavy mode 1: 0.25–0.43 us, or about 0.32%–0.54% of normal P50.
- Short/baseline paths: 0.35–0.39 us, or about 14%–16% of normal P50.

The absolute delta is small and broadly similar. Its percentage is larger on short paths because the underlying Planner call is only about 2.4 us. Treat this as the measured wall-time delta between the two entry points, not a perfectly isolated timer cost.

### 3.4 TLS first-use cost

The reported first-use \`tls_init\` values range from 3.71 us to 48.20 us. These are first calls on newly created test threads and include the thread-local initialization path plus the timing boundary. They are not a constructor-only microbenchmark.

The Workspace is approximately 65 KiB per thread. The actual service memory cost therefore scales with the number of Host threads that invoke the Planner. Production worker-pool thread count and first-request latency should be checked; a startup prewarm must execute on each worker thread, not just on the main thread.

### 3.5 Concurrent profile smoke

The profiling entry completed with:

- 8 workers.
- 100 warm loops per worker, plus one first-use call per worker.
- 808 total calls.
- 10.433 ms measured aggregate wall time.
- 77,446.79 calls/s aggregate reported throughput.

This is a Host microbenchmark of the profiling entry point on the tested machine. It is not a production service throughput result or an NPU throughput result. The C2.5 concurrent loop checks successful return codes; the separate C2.4 differential test is the evidence for 8-worker semantic-output isolation of the production \`mtp_plan()\` entry.

## 4. Interpretation and limits

### Confirmed

1. C2.4 preserves the tested Planner semantic outputs against the pinned baseline.
2. The maximum single-function static stack frame is reduced to 2,576 B.
3. The current thread-local PlannerWorkspace is 66,544 B and satisfies the 70 KiB bound.
4. The C2.5 profiling shim returns byte-identical \`MtpPacked\` output to the normal entry on all 14 case/mode combinations.
5. In search-heavy mode 1, \`select_plan()\` is the dominant measured Host Planner stage.

### Not yet confirmed

1. C2.4/C2.5-A correctness over the full production input distribution.
2. Actual production Host worker count, aggregate TLS memory, and cold-start behavior.
3. Whether Host Planner time is material to end-to-end TPOT after DevicePlan Pack, H2D, ACL/CANN, and NPU work are included.
4. The exact internal cost split within \`select_plan()\`.
5. Any performance effect on Prefetch, GM Bypass, UB contention, or NPU execution.

## 5. Next recommended stage: C2.5-B

Do not change the planner algorithm based only on the aggregate \`select_plan()\` timer. First add test-only substage timers and counters around:

1. Baseline Count construction and initial feature/cost evaluation.
2. Optimistic lower-bound and admission-gate checks, recording which gate returns.
3. Fixed Split2/Split4/Split8 and Fill/Equal candidate generation.
4. General capacity search: attempted targets/caps, success/failure, and duplicate candidates.
5. Effective-target search: the nine target percentages, unique targets, successful plans, and per-candidate feature/cost evaluation.
6. Candidate comparison, Plan copy/reset, and final selection.

Keep the production algorithm and Forward path unchanged in this measurement stage. Preserve exact baseline-output comparisons. Only after identifying the dominant substage should we choose pruning, candidate reuse, reduced copies, or other algorithmic changes.

## 6. Run evidence

The supplied terminal log reports all source validation, C2.4 differential, stack budget, profile build, 14 case/mode runs, concurrent smoke, and SHA256 checks as PASS.

The output directory is:

\`/tmp/nextgen-c25-host-profile-20261201-repo1\`

It contains the raw \`profile.json\`, logs, compiled test library/object, stack report, input hashes, evidence hashes, and compiler/Python version files. These raw artifacts were retained on the A5 host and were not committed as binaries in this report commit.

The terminal later printed \`bash: USER: unbound variable\` **after** \`C2_4_C2_5_A_ACCEPTED\`. Based on the supplied ordering, this is outside the completed C2.4/C2.5-A runner acceptance sequence. Its exact source is not established by this log and should be diagnosed separately if it recurs.
