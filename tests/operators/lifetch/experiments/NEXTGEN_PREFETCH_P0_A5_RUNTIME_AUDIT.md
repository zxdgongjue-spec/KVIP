# NextGen Prefetch P0 — A5 Device Runtime Audit

Date: 2026-12-01

## 1. Baseline and scope

Audit branch:

\`experiment/nextgen-v4-prefetch-p0-a5-runtime-audit\`

Base revision:

\`5cae2572b23bfc3b5a83eed06622d3517dc9e4af\`

The previous P0 build-lifecycle gate passed with both JOBS=1 and JOBS=8. This audit moves to A5 device execution.

Important scope distinction: the current implementation is **P0-B Candidate generation**, not a complete KVAF Prefetch transport path. The current combined Host entry launches:

1. \`nextgen_finalize_prefetch_kernel\`
2. \`nextgen_prefetch_candidate_kernel\`

on the caller-provided stream. It does not submit KVAF WQEs, launch the streaming Resolver, consume a CQ, or publish fetch completion. \`PrefetchRequestState.transport\` overlays the 64-byte region used by Candidate prefix scratch; the transport view must be initialized by a later P0-C stage after Candidate generation.

Therefore this audit starts with a device-side Candidate AIV test using synthetic but epoch-valid upstream records. It isolates Candidate correctness and does not claim that Finalize, Global TopK, KVAF submission, Resolver, or CQ has passed.

## 2. Source audit — execution and ownership

### 2.1 Launch geometry

The opt-in NextGen shape is fixed to B=16, resident=16384, indexHeads=32, AIC=32, splitQ=1, finalWorkers=4.

- \`liCores = batch * (1 + splitQ) = 32\`.
- The Finalize kernel is launched with \`shape.liCores\` and uses the mixed AIC_1_2 execution mode. Its AIV side has two vector lanes per AIC, so the 32-block mixed launch services 64 logical query rows.
- Finalize indexes logical query rows by \`GetBlockIdx()\` and bounds them by \`batch * 4 = 64\`.
- Candidate is an AIV-only kernel launched with \`shape.batch = 16\`; one AIV block owns one request and processes its four Q rows serially.

The Candidate gate checks the four Global TopK status records belonging to its request, then the four Finalize query-error/epoch records belonging to the same request.

### 2.2 Finalize publication contract

For each logical query row, Finalize:

1. Locates the request/query error record using a 32-word stride.
2. Clears the Finalize epoch word before classifying the externally completed TopK row.
3. Runs \`FinalizeExternalTopK\` and the existing final classification path.
4. Publishes the requested epoch only if the query error word is zero.

Candidate accepts a query only when:

- \`queryErrors[query * 32 + 2] == expected_global_epoch\`;
- \`queryErrors[query * 32] == 0\`.

A missing/stale epoch or nonzero query error fails the owning request. Candidate does not infer successful Finalize from kernel launch return code alone.

### 2.3 Global TopK stage status contract

The status ABI contains 64 cache-line records. Each record includes expected epoch, published epoch, code, task/tile counters, error, and reserved words.

Candidate accepts only:

- \`expected_epoch == expected_global_epoch\`;
- \`published_epoch == expected_global_epoch\`;
- \`error == 0\`;
- code is \`kStageComplete\` or \`kStageEmpty\`.

It checks four consecutive records per request. A stale or failed lane fails only that request.

The combined Host wrapper's \`upstream_validated\` argument is a caller assertion. The wrapper checks that it equals 1; it does not itself synchronize and read all 64 Score/Local/Global status records. The production caller must establish that precondition before setting it. Candidate rechecks Global TopK status on device, but it does not independently revalidate all Score and Local status records.

### 2.4 Candidate state and output contract

For each request, Candidate owns:

- one \`PrefetchRequestState\`;
- one request-local dedup bitmap;
- one candidate-ID output row with capacity 2048.

The request state records generation, phase, error, candidate count, accepted count, submitted WQE count, submitted batch count, and completed batch count.

P0-B should finish in \`kPrefetchPhaseFiltered\` or \`kPrefetchPhaseFailed\`. The WQE and completion counters remain zero. Candidate IDs are valid only when generation matches the current invocation, phase is Filtered, error is zero, and candidate_count is within the configured limit.

The Workspace header's \`validation_status == Success\` means the global ABI/layout validation passed. It is **not** a substitute for checking each request state: an individual request can fail its epoch/status checks while the header remains Success.

### 2.5 Epoch discipline

The ABI rejects epoch zero and records the epoch in each request state, but it does not enforce monotonicity or uniqueness across invocations.

The caller must use a fresh, nonzero epoch for each invocation and must accept a request state only when \`state.generation == expected_global_epoch\`. This is especially important when a malformed descriptor causes a block to return before reinitializing its prior request state. Reusing an epoch could make stale state harder to distinguish from current state.

## 3. Runtime test added

New low-level diagnostic entry:

\`kvip_nextgen_prefetch_candidates_only(device_prefetch_args, bindings, stream)\`

It launches only the 16-block Candidate AIV kernel. It is intentionally lower-level than \`kvip_nextgen_finalize_and_build_prefetch_candidates\`, so the Candidate kernel can be tested independently with synthetic upstream status and Finalize records. It performs pointer/alignment checks but does not validate upstream Score/Local completion on behalf of the caller.

The runtime fixture mirrors `pipeline_ab::Args` as a 256-byte `alignas(128)` object (192 bytes of fields plus tail padding); the Candidate kernel reads its `context`, `history`, `resident`, and `queryErrors` fields. The host/device buffer is allocated at 128-byte alignment.

New files:

- \`nextgen_prefetch_p0_device_runtime_test.py\`: constructs the exact C ABI images, allocates A5 device buffers, stages descriptor/header and synthetic inputs on one stream, launches Candidate, synchronizes, and checks every request state and candidate row.
- \`run_nextgen_prefetch_p0_a5_runtime.sh\`: sources the selected CANN environment, builds the current \`v9_bridge\` with the single-root target, checks the diagnostic symbol, and runs the A5 test.
- This document: source audit, runtime scope, and acceptance criteria.

No production Candidate algorithm, Finalize algorithm, Workspace ABI, or KVAF implementation is changed by the test. The only Host API addition is the explicit Candidate-only diagnostic launcher.

## 4. A5 runtime matrix

The runner builds with \`JOBS=8\` and then runs both history endpoints:

- H=32768
- H=524288

For each history it reuses the same Workspace across distinct increasing epochs and runs:

| Case | Expected behavior |
|---|---|
| \`cross_query_dedup\` | Stable first-seen IDs across Q0..Q3; one empty Global TopK lane is accepted |
| \`resolved_and_padding\` | Resolved IDs and -1 padding are excluded; cross-Q duplicates removed |
| \`all_resolved\` | Successful Filtered state with zero candidates |
| \`budget_zero\` | Successful Filtered state with zero candidates |
| \`q0_budget_priority\` | Q0 consumes the budget; later Q rows are still scanned |
| \`capacity_2048\` | Exactly 2048 IDs/request, no output-boundary overwrite |
| \`invalid_after_budget\` | Invalid token after the budget is full still fails only its request |
| \`stale_global_epoch\` | Stale Global TopK lane fails only its request |
| \`stale_finalize_epoch\` | Stale Finalize query epoch fails only its request |

For every request, the test checks generation, phase, error, candidate_count, accepted_count, submitted_wqes, submitted_batches, completed_batches, and exact candidate-ID order.

Expected terminal markers:

\`\`\`text
PREFETCH_CANDIDATE_DEVICE_CASE_PASS ...
NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS
NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS
\`\`\`

A PASS from this runner certifies only the isolated Candidate AIV runtime cases with synthetic upstream records.

## 5. Next gates after Candidate A5 PASS

### Gate B — real Finalize + Candidate integration

Use actual outputs from the production Score/Local/Global chain and the real LI context/bindings. Before setting \`upstream_validated=1\`, synchronize and inspect all 64 upstream status records. Invoke \`kvip_nextgen_finalize_and_build_prefetch_candidates\` on the same stream. Check:

1. all 64 Finalize query epochs are published for the current invocation;
2. query error words are zero for successful rows;
3. all 16 Candidate states have the current generation;
4. candidate IDs match the independent host oracle over the real Global TopK IDs and Finalize locations;
5. repeated invocation with a fresh epoch does not leak prior state;
6. Eager and Graph Replay outputs match exactly.

This gate is not covered by the synthetic Candidate-only test.

### Gate C — KVAF transport integration

The current P0-B code does not submit WQEs. Before implementing or validating transport, audit the exact KVAF producer/consumer APIs and ownership protocol. Required evidence includes WQE reservation, descriptor bounds, SQ head ownership, doorbell ordering, CQ completion ownership, request-state transitions, and error recovery. Do not mark KVAF Prefetch complete from Candidate PASS.

### Gate D — performance

Only after real Finalize + Candidate correctness and KVAF transport correctness pass, compare Prefetch disabled/enabled with identical workload and replay. Measure Candidate/Finalize overhead, KVAF transfer cost, HBM traffic, TPOT P50/P95, and end-to-end throughput. No performance benefit is inferred from this runtime smoke.

## 6. Stop conditions

Stop and preserve evidence if any of the following occurs:

- device launch returns nonzero;
- stream synchronization reports a device error;
- workspace validation status is not Success;
- any request generation differs from the current epoch;
- a successful request is not in Filtered phase or has a nonzero error;
- a failed request emits a nonzero candidate_count;
- candidate output differs from the host oracle;
- any submitted/completed WQE counter becomes nonzero in this P0-B Candidate-only test;
- the process/device state changes unexpectedly.

Record the exact output directory, physical NPU, CANN version, torch_npu version, bridge SHA256, test commit, stdout/stderr, and \`npu-smi info\` before cleanup.


## 7. Source revision

The A5 runtime audit branch head containing the diagnostic launcher, test, runner, and this report is:

`7e77ec45bfe2c3b98f58534b3e22598682ba4419`

The final runner/test refinements are recorded in subsequent commits on the same branch. Always pull the branch head rather than pinning this earlier revision.

The runtime matrix also includes `cross_request_isolation`: every request receives the same token IDs, and all 16 requests must independently emit them. This detects accidental sharing of the per-request dedup bitmap.

## 8. First A5 device execution — 2026-12-01

The first device run reached the Candidate result checker:

- Device build and all recorded build SHA256 checks: PASS.
- Python syntax gate: PASS.
- Candidate launch returned success and stream synchronization completed far enough to copy back and inspect Workspace.
- Workspace `validation_status == Success`.
- Request 0 passed generation, phase (`Filtered`), error (zero), accepted-count, and WQE-counter checks.
- First failing assertion: request 0 `candidate_count == 0`, while the `cross_query_dedup` fixture expected 6 IDs.
- The process emitted an `ERR99999 UNKNOWN application exception` after the Python assertion.

The failure was traced to an **invalid synthetic fixture**, not yet to a Candidate algorithm defect. The fixture used token IDs 7, 8, 9, ... while `resident=16384`, but manually marked every Location as `UINT32_MAX` (cold). The production classifier in `staged_topk_classify.h::ClassifyTopkHalf` treats IDs below `resident` as resident-half entries and assigns a valid resident slot; such rows cannot legitimately be represented as cold misses. Candidate correctly skips any token whose classified Location is not `UINT32_MAX`.

The fixture now uses cold token IDs in `[resident, history)`, while keeping explicit non-`UINT32_MAX` Locations for the resolved-hit cases. The capacity test reuses the same 2048 cold IDs across requests, which is valid because each request owns a separate dedup bitmap. This preserves the intended request-local isolation test without exceeding the 16K cold-token domain at `history=32768`.

A diagnostic-only preflight was also added. Before the first Candidate launch at each history length it synchronizes and reads back the first device TopK row, Locations row, `rotating::Context.locations` pointer and shape, binding slots 9/14/15, and `pipeline_ab::Args.queryErrors`. It asserts the expected device-visible fixture values and prints `PREFETCH_DEVICE_INPUT_PREFLIGHT_PASS`. This distinguishes H2D/ABI fixture corruption from a kernel-side filtering issue without changing the Candidate algorithm.

Next run must use the current branch HEAD, not the earlier pinned SHA. Do not mark Candidate runtime PASS until both history lengths and all ten cases pass.

The runner now preserves the post-run `npu-smi` snapshot and a SHA256 manifest even when the Python runtime test fails. This prevents a failing Candidate case from discarding the evidence needed for diagnosis. The manifest includes the runner, runtime test, relevant ABI/kernel/Host sources, bridge library, build log, runtime log, exported symbols, and before/after device snapshots.

## 9. Second A5 device execution — 2026-12-01 15:55

The corrected cold-token fixture was rebuilt and rerun on physical NPU 6.

- Device build: PASS; the build artifact and source/log SHA256 checks passed.
- Python syntax: PASS.
- Device input preflight for History=32768: PASS. The first device TopK row was `[16391, 16392, 16393, -1]`; the first Locations row was `[-1, -1, -1, -1]`; Context.locations, binding slots 9/14/15, and QueryErrors pointer checks passed.
- Candidate runtime: FAIL, still at request 0 `candidate_count=0` versus expected 6.
- Workspace validation status was accepted by the test and request state reached Filtered with no error; the failure is therefore downstream of descriptor/header validation and upstream epoch checks.

This result falsifies the earlier hypothesis that the original zero count was explained solely by resident IDs being marked as cold. The second fixture is in the cold token range, and the same zero-count symptom remains. Do not change the production filter predicate or token classification based on the first failure.

A temporary P0-B diagnostic was added to the isolated Candidate test branch, without changing the ABI layout: it uses the eight currently reserved 32-bit words in each request state to preserve, for each of the four query calls, (a) the `output_base` supplied by the AICore caller and the SIMT-computed prefix `total`, and (b) the first token/Location as observed by SIMT plus thread-0 selected mask/count. The Python verifier prints `PREFETCH_CANDIDATE_KERNEL_DEBUG` before failing the count assertion.

Interpretation of the next diagnostic:
- Valid/cold first token and nonzero thread-0 selected mask, but `scan_total=0`: inspect SIMT warp/prefix aggregation and synchronization.
- Nonzero `scan_total` for Q0 but Q1/Q2/Q3 `output_base` repeatedly zero: inspect SIMT-to-AICore visibility of `state->candidate_count` between VF calls; avoid reading the value through an incoherent cache path.
- First token/location flags show a different value than the preflight: inspect the Candidate-side L2/GM load path and pointer/stride consumption.
- Correct totals and bases but final state count zero: inspect the state publication/overwrite path after the query loop.

This is diagnostic instrumentation only. Remove it (and restore the reserved words to their intended transport-state ownership) after the failure mechanism is identified, before any production integration or performance measurement.

The per-query SIMT diagnostic also records whether the first token's bitmap bit was already set when its `asc_atomic_or` executed. This distinguishes a failed bitmap clear / stale bitmap state from a token/Location filter or prefix-scan issue.

## 10. Third A5 device execution — 2026-12-01 16:04:42

The P0-B diagnostics isolated the failure to the cross-query Candidate counter handoff.

Observed on request 0, History=32768:

| Query | AICore-supplied output_base | SIMT scan_total | thread-0 selected_count | first bitmap prior bit |
|---|---:|---:|---:|---:|
| Q0 | 0 | 3 | 3 | 0 |
| Q1 | 0 | 2 | 2 | 1 |
| Q2 | 0 | 1 | 1 | 1 |
| Q3 | 0 | 0 | 0 | 0 |

The final request state still reported candidate_count=0. TopK/Locations preflight passed. The SIMT-side token filter, cross-query bitmap deduplication, and prefix aggregation produced the expected per-query totals 3/2/1/0. However, the AICore caller supplied output_base=0 to every VF invocation.

Source audit found the exact producer/consumer mismatch:
- SIMT publishes `state->candidate_count` using `asc_stcg`.
- The AICore caller consumed the same field with an ordinary scalar GM load: `state->candidate_count`.
- The AICore caller also consumed SIMT-mutated `state->error`, `state->phase`, and the final `candidate_count` through ordinary scalar loads.
- On Ascend 950DT, SIMT `asc_stcg` uses the L2/GM path and does not populate DCache. AICore scalar GM loads can use DCache. The ordinary AICore load is therefore not a valid cross-execution-space acquire/read for this producer path; the observed repeated zero is consistent with a stale DCache line.

P0-C fix committed in this branch:
- Read `candidate_count` before each Query with `ReadGmByPassDCache<uint32_t>()`.
- Read `error` after each VF completion with `ReadGmByPassDCache<uint32_t>()`.
- Read final `phase` and `candidate_count` after `FinishCandidateState` with `ReadGmByPassDCache<uint32_t>()`.
- Retain the existing `SetFlag<HardEvent::V_S>/WaitFlag<HardEvent::V_S>` VF completion protocol and SIMT `asc_threadfence()`; the change is specifically the AICore read path, not a replacement of execution synchronization.

The expected output_base sequence for this fixture is now 0, 3, 5, 6, with final candidate_count=6. This is a source-level diagnosis and targeted fix, not yet an A5 runtime PASS. Rebuild and rerun the device runtime test before declaring the issue fixed. Keep P0-B diagnostics until the new run confirms the expected bases and final count; remove temporary reserved-word instrumentation after confirmation.


## 11. Fourth A5 device execution — 2026-12-01 16:09 (P0-B counter-visibility fix)

The P0-B Candidate counter-visibility fix (DCache-bypass reads of SIMT-published state) was built and executed on A5 using the existing isolated Candidate-only runtime harness.

Source revision under test: `aad23267ea0a2e6ae1559d4e4334e22f9b0c0dbc` (Candidate source fix; this report update is a later documentation commit).

### Build and evidence

- Single-root `v9_bridge` build: PASS.
- Finalize AIC/AIV/Host and Candidate AIC/AIV/Host/precompile/preprocess build completion markers: present.
- Host test runner and its evidence manifest: SHA256 verification passed.
- Candidate device build artifacts and evidence manifest: SHA256 verification passed.
- Python syntax check: PASS.
- Before/after `npu-smi` snapshots and runtime metadata were included in the output evidence manifest.
- Runtime terminal marker: `NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS`.
- Audit terminal marker: `NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS`.

Output directory:
`/tmp/nextgen-prefetch-p0-a5-p0c-20261201-160900`

### Candidate counter visibility confirmation

For request 0, History=32768, the device diagnostic now reports:

| Query | AICore output_base | SIMT scan_total | thread-0 selected_count | first bitmap prior bit |
|---|---:|---:|---:|---:|
| Q0 | 0 | 3 | 3 | 0 |
| Q1 | 3 | 2 | 2 | 1 |
| Q2 | 5 | 1 | 1 | 1 |
| Q3 | 6 | 0 | 0 | 0 |

Final `state_count=6`. This is the expected stable cross-query dedup result. The previously observed all-zero `output_base` sequence is no longer present.

### Runtime matrix result

Both History endpoints passed all ten scenarios (20/20 scenario runs total):

- History=32768: cross-query dedup, cross-request isolation, resolved/padding, all-resolved, zero budget, Q0 budget priority, capacity 2048, invalid-after-budget, stale Global epoch, stale Finalize epoch.
- History=524288: the same ten scenarios.

The Python verifier checks all 16 request states per scenario, including generation, phase, error, candidate count, transport counters remaining zero, and exact Candidate ID order against the independent fixture oracle. The run therefore validates the Candidate AIV kernel's isolated behavior over the tested synthetic inputs at both supported History endpoints.

### Scope boundary — do not overstate this PASS

This result certifies the isolated Candidate AIV runtime test only. The test deliberately injects synthetic epoch-valid Global TopK status and Finalize query-error records. It does **not** execute the real Score/Local/Global chain, `FinalizeExternalTopK`, KVAF WQE submission, Resolver, CQ completion, or an end-to-end Prefetch request. It also provides no performance result. Gate B (real Finalize + Candidate integration) and Gate C (KVAF transport integration) remain open.

**Milestone naming:** this is a corrective substep within P0-B Candidate generation. It is not the architecture's separate P0-C milestone (WQE / SQ submission), which remains unimplemented and blocked on the SQ Credit / ownership audit.

### Remaining diagnostic cleanup

The Candidate kernel still writes P0-B diagnostic values into `PrefetchRequestState::reserved[0..7]`, and the Python test decodes those words to print per-query diagnostics. This is intentionally retained for this confirmation run. Before transport integration, audit all readers/writers of the request-state tail, remove the temporary diagnostic writes and test decoding, and verify that the 128-byte ABI/layout and transport ownership remain unchanged. Do not remove the diagnostics before preserving this passing output and its SHA256 manifest.

### Shell wrapper note

The captured output ends with `bash: USER: unbound variable` after both runtime and audit PASS markers and after the output directory was printed. The runner itself defines a safe `USER` fallback before sourcing CANN's environment. This trailing message is therefore not evidence of a Candidate device failure; inspect the outer invoking shell/wrapper for an unguarded `$USER` expansion under `set -u`. Preserve the existing runtime evidence and fix the wrapper separately rather than rerunning the NPU test solely for this shell-variable message.


## 12. Post-PASS diagnostic cleanup — 2026-12-01

After preserving the passing P0-B device log and SHA256 manifest, the temporary per-query diagnostics were removed in two source commits:

- Kernel cleanup: `d2154390e456ece5a6798bc8fa89cebe6c6c5ca5`
- Runtime test cleanup: `8bba5fe1cb5ceed47605929ad415fa9b1f55baac`

Changes:
- Removed the per-query writes into `PrefetchRequestState::reserved[0..7]`.
- Removed diagnostic-only first-token Location / bitmap-prior-bit capture.
- Removed the now-unused `query` parameter from the internal `CompactPrefetchQuery` helper.
- Removed Python decoding/printing of `PREFETCH_CANDIDATE_KERNEL_DEBUG`.
- Added an explicit assertion that the reserved tail remains zero for every request.

ABI and algorithm boundaries:
- `PrefetchRequestState` remains 128 bytes and 128-byte aligned.
- The 64-byte `prefix_scratch[16]` / `transport` union is unchanged.
- The 32-byte `reserved[8]` tail remains reserved and is initialized to zero; it is no longer used as a diagnostic channel.
- Candidate filtering, Bitmap deduplication, prefix scan, output budget, DCache-bypass reads, state transitions, and output layout are unchanged.

**Verification status:** this is a source cleanup only. The previous A5 PASS belongs to the pre-cleanup source revision `aad23267ea0a2e6ae1559d4e4334e22f9b0c0dbc`. The cleaned source has not yet been rebuilt or rerun on A5. Re-run the Host/device build and the same two-History, ten-scenario A5 runtime suite before treating the cleaned revision as verified.

The cleanup is still part of P0-B Candidate stabilization. It does not implement architecture P0-C (WQE / SQ submission).


## 13. Runtime gate hardening — 2026-12-01

The A5 runner's post-test marker checks were strengthened in:

- `b9fe8eae00e2e97b42186ccc7667371d95e50ff8`

The runner now requires every one of the ten named Candidate scenarios to emit its PASS marker at both History endpoints (20 required markers), rather than checking only a sample of scenarios. It also rejects any remaining `PREFETCH_CANDIDATE_KERNEL_DEBUG` output after diagnostic cleanup.

This changes only the test acceptance gate; it does not change the device algorithm or ABI. The cleaned source and hardened runner still require a fresh A5 execution.


## 14. Clean-source rerun stopped during environment setup — 2026-12-01 16:16

The first rerun of the post-diagnostic-cleanup source was invoked at 16:16:55 with commit `da5438ed213940bf77018f8e03c111f5b555c480` and physical NPU 6.

Observed evidence:

- Git checkout and clean-worktree checks passed.
- All three preflight paths passed: CANN `set_env.sh`, AscendC CMake module, and KVAF device header.
- The runner created its output directory and wrote only the four initial metadata files (`test_commit.txt`, `test_branch.txt`, `physical_npu.txt`, `build_jobs.txt`).
- No `build.runner.log`, CMake log, runtime log, or `npu-smi.before.txt` was created.
- No Prefetch runner/build/runtime process remained.
- `npu-smi` showed no process on physical NPU 6; physical NPU 1 was occupied by vLLM. NPU 5 showed a health Warning, unrelated to the selected device 6.

This narrows the exit boundary to the CANN environment sourcing block: it runs after the four metadata writes and before the runner's first `OUTPUT_DIR`/build messages. The exact underlying `set_env.sh` return code was not captured in this attempt, so do not claim a confirmed CANN package defect.

Runner fix committed:

- `80f59ed86c67c41aab92fd22e5a920f1f437d1a8`

The runner now emits an explicit `CANN_ENV_SETUP_PASS` or `CANN_ENV_SETUP_FAILED rc=<n>` marker and captures a non-zero return from the sourced CANN environment script instead of silently exiting under the caller's `errexit` setting.

**Next action:** fetch the updated branch head and rerun once on physical NPU 6 with a new, non-existing output directory. If CANN setup fails, preserve its return code and trace before any build or NPU runtime retry. The Candidate source cleanup itself remains unverified on A5 until the full 20-case matrix passes.
