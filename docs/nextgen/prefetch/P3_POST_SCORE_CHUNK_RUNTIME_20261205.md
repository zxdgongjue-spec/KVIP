# LIFetchV2 PostScoreChunk Prefetch Runtime — P3 implementation

**Date:** 2026-12-05  
**Branch:** `work/lifetchv2-prefetch-runtime-20261205`  
**Base:** `e2451b6a0fd9e80f031b9e40f58607d62c9e6470`  
**Scope:** KVIP only. KVAF source and its WQE/CQ protocol are not modified.

## 1. Delivery boundary

This branch now contains the first production-path implementation of the LIFetchV2 `PostScoreChunk` Prefetch mode:

- a versioned 128-byte extended launch ABI;
- a per-row Prefetch candidate-state header and deduplication bitmap;
- rank-major union of cold TopK candidates from Q0–Q3;
- shared Host/Device Prefetch budget policy;
- reservation through the existing LRU cursor and `pendingSlots` map;
- Prefetch WQE submission through the existing `SubmitTerminalWqes()` path and the same Q0 Jetty / SQ / CQ;
- CQ completion gating, then the existing LIDU mapping commit;
- a slot becomes `Consumable` only after CQ success and mapping commit;
- an opt-in A5 benchmark path using `lifetch_v2_prefetch_launch`.

The legacy `lifetch_v2_launch` and 224-byte `ScoreBindings` remain unchanged. The new path is opt-in; a zero Prefetch budget continues to use the legacy launch.

**Important verification boundary:** the earlier P0–P2 Host Contract PASS was run by the user against base `e2451b6`. It does not validate these subsequent P3 changes. The new Host Contract, Python syntax check, CANN Device build, and A5 runtime matrix still need to be executed on this branch. No performance gain is claimed yet.

## 2. Runtime call path

### 2.1 Host launch

`lifetch_v2_prefetch_launch()` performs, on the caller's stream:

1. `lifetch_v2_reset_ready` — resets the existing per-round synchronization workspace.
2. `lifetch_v2_reset_prefetch` — clears per-row candidate state, slot records, and Prefetch queue-ledger records; writes the current generation and bitmap geometry.
3. `lifetch_v2_prefetch` — runs the same LIFetchV2 Score / Post pipeline with the extended ABI pointer.

The original `lifetch_v2_launch()` path is retained for Prefetch-OFF.

### 2.2 Score and candidate export

The Score scheduling path is shared. After all four Q TopK vectors are available, the four post AIV lanes publish `TopKReady`. Q0 then:

1. reads each query's valid TopK prefix;
2. starts at `prefetchRankStart`;
3. traverses rank-major across Q0–Q3, avoiding a bounded-buffer bias toward Q0;
4. removes tokens already present in `tokenToSlot` or `pendingSlots`;
5. deduplicates by a per-row bitmap;
6. exports at most `candidateCapacity` cold tokens.

An invalid token ID rejects the Prefetch candidate batch rather than exposing a partial list to transport.

### 2.3 Budget and slot reservation

The Device Runtime calls the same `prefetch_policy::ComputeBudget()` used by the Host Oracle. The budget intersects:

- candidate capacity;
- remaining LRU slot capacity;
- request token limit;
- transport token limit;
- per-window limit;
- available SQ entries after `finalFetchSqReserve`;
- CQ request-window capacity after `finalFetchCqReserve`;
- queue poison state.

The current implementation uses one Prefetch epoch per row. It reserves physical slots by advancing the existing row cursor, writes the token-to-slot reservation into `pendingSlots`, and appends the token / destination to the same `uniqueTokens` / `destinations` arrays later consumed by LIDU mapping commit.

Before reservation, the runtime validates the candidate source addresses against the Jetty's remote DDR range and validates the local output range against the entity's HBM bounds, using the same address limits as the FinalMiss path.

The authoritative `tokenToSlot` and `slotToToken` maps are not committed during reservation.

### 2.4 WQE, CQ and FinalMiss

Prefetch WQEs are built with the existing `LoadPostChunk()` and `SubmitTerminalWqes()` functions. They use the existing Q0 Jetty, KVAF entity, queue state, SQ producer index, CQ consumer index, and `QueueLedgerCursor`. No second SQ head, CQ consumer, or KVAF protocol is introduced.

To keep the initial implementation conservative, before admitting a new row's Prefetch batch Q0 drains any pending batches from the preceding row on that Jetty. The current row then has room for one Prefetch request and the FinalMiss request while retaining one CQ request slot for FinalMiss. If an unusually large FinalMiss batch still cannot fit in the remaining SQ after Prefetch, Q0 drains the pending window before submitting FinalMiss; if SQ capacity is still insufficient, the row fails with `QueueCapacity`. This is a correctness-first serialization boundary; it is not the final throughput-optimized service schedule.

After Prefetch submission, `PrepareV2Misses()` treats a token in `pendingSlots` as already reserved. `PackUniqueLocal()` starts from the cursor advanced by Prefetch and allocates only remaining FinalMiss tokens. The FinalMiss WQE path starts at `prefetchCount`, so Prefetch tokens are not fetched twice.

### 2.5 CQ and mapping commit

The queue is drained through the existing `DrainQueue()`. The Prefetch ledger record and slot records move through:

`Reserved → Submitted → CqCompleted → MappingCommitted → Consumable`

Any CQ error, queue poison, invalid row status, or mapping-commit failure leaves the Prefetch slot in `Failed`; it is never exposed as a cache hit. The final row-wide mapping commit still uses the existing `ClearLiduVictims()` / `InstallLiduSlots()` path.

## 3. ABI and workspace

### Extended ABI

`PrefetchBindingsExt` remains 128 bytes and 128-byte aligned. The former 16-byte reserved tail is now:

- `generation` at offset 112;
- `prefetchRankStart` at offset 116;
- one 64-bit reserved field at offset 120.

The original `ScoreBindings` remains 224 bytes.

### Per-row allocations

| Buffer | Shape / layout | Purpose |
|---|---|---|
| candidate buffer | `[batch, candidateCapacity]` u32 | cold candidate IDs |
| candidate state | `[batch, PrefetchStateStrideWords(history)]` u32 | 64-byte header + bitmap |
| slot records | `[batch, candidateCapacity, 16]` u32 | token / victim / physical slot / lifecycle |
| queue ledger | `[batch, maxEpochs, 16]` u32 | SQ/CQ request ranges and completion state |

The current A5 benchmark uses `candidateCapacity=2048`, `maxEpochs=1`, a caller-selected token budget, a 64-entry FinalFetch SQ reserve, and one FinalFetch CQ request reserve.

## 4. A5 build gate

Run from the new worktree after fetching the latest branch:

```bash
bash tests/operators/lifetch/experiments/run_lifetchv2_prefetch_runtime_a5_gate.sh
```

The gate executes:

1. P0–P2 Host Contract tests, including the shared budget policy;
2. Python syntax compilation for the LIFetchV2 workload parser and benchmark;
3. CANN 9.2.1 Device Library build;
4. Host bridge build;
5. exported-symbol check for `lifetch_v2_prefetch_launch`.

The gate does not run the Prefetch ON device correctness or performance matrix.

## 5. A5 runtime command

After the gate passes and the built bridge is selected by the test configuration, run a small opt-in matrix first:

```bash
python3 tests/operators/lifetch/test_lifetch.py bench \
  --operator lifetchv2 \
  --transport urma \
  --device 4 \
  --batches 1,4,8 \
  --history 131072 \
  --resident 16384 \
  --miss-percent 10 \
  --prefetch-tokens 512 \
  --prefetch-rank-start 1024 \
  --warmup 4 \
  --iterations 20
```

The report includes per-row candidate, admitted, CQ-completed, duplicate, and truncated counts. The benchmark fails if:

- the Prefetch state generation / bitmap geometry is inconsistent;
- Prefetch exceeds the token or slot budget;
- any admitted slot is not `Consumable`;
- the committed token-to-slot and slot-to-token mappings disagree.

Run Prefetch-OFF and Prefetch-ON with the same fixture and replay settings. Then expand to BS4 / BS16, miss 5% / 10% / 20%, multiple history lengths, and Graph Replay. Do not compare against a different fixture or cache residency state.

## 6. Known limitations and next gates

1. **Initial A5 compile and BS1 runtime gates have passed.** The first BS1 Prefetch ON run passed functional checks but showed a severe latency regression; the wider runtime matrix and performance acceptance remain blocked pending diagnosis.
2. **No CQ fault injection yet.** Validate SQ error, CQ error, timeout, queue poison, and replay reset before enabling production traffic.
3. **Conservative per-row drain.** The current Q0 implementation drains preceding pending batches before admitting the next Prefetch. Measure the Host / CQ cost before designing a more overlapped service schedule.
4. **No ScoreProgress mode.** Only `PostScoreChunk` is accepted; unsupported modes fail closed.
5. **No performance claim.** Compare same-condition Prefetch-OFF / ON P50, throughput, final-miss tail latency, and SQ/CQ counts after correctness passes.
6. **No KVAF changes.** Any transport or queue protocol fix must be separately reviewed; this branch only reuses the existing KVAF ABI and protocol.

## 7. A5 compile round 1 — namespace and GM address-space correction

The first A5 build at commit `8c004e2e14459074af9e706487a4d98a82f40988` passed the Host Contract, Python syntax, CMake configure, and the standalone Score precompile. The AIV/AIC Device compile then stopped in `prefetch_runtime.h`.

Two compile-time defects were identified from the CCE diagnostics:

1. `post_group.h` is included from inside an anonymous namespace in `score.cpp`. Including `prefetch_runtime.h` there nested its `namespace lifetchv2` inside the anonymous namespace, while the ABI structs and policy declarations live in the global `::lifetchv2`. This produced unresolved unqualified type names.
2. The three Prefetch metadata accessors returned ordinary pointers even though their storage is in GM. Subsequent conversions to `__gm__ uint32_t*` / `__gm__ uint8_t*` were rejected by CCE.

Both issues were corrected in commit `4282e9b1dca05d5b42884462666754573eb37c59`:

- include `prefetch_runtime.h` from `score.cpp` before entering the anonymous namespace;
- remove its nested include from `post_group.h`;
- declare the candidate-state, slot-record, and queue-ledger accessors with `__gm__` return pointer types.

The correction is committed to the Prefetch runtime branch and PR #7. The Host CI previously passed on the parent commit; the corrected commit still requires a fresh A5 Device compile. No Device build or runtime PASS is claimed until the gate is rerun against this exact commit.

## 8. A5 compile round 2 — device-callable layout helpers and AIV guard

The rebuild at `a0d727b069900439d44db221207b2fd6b2fb7ee8` confirmed that the namespace and GM pointer errors from round 1 were gone. Host contracts, CMake configure, and the standalone C++ precompile passed. Device preprocessing then reported:

- `PrefetchBitmapWords` and `PrefetchStateStrideWords` were ordinary Host `constexpr` functions in the shared ABI header and could not be called from `__aicore__` functions.
- `if ASCEND_IS_AIV && block >= ...` was not valid with the CCE `ASCEND_IS_AIV` control macro; the diagnostic expanded into a parse failure around the macro expression.

Fix committed as `15fd6162f109d0e6f14759cbd541e1f4e8ce8f36`:

- Added `PrefetchBitmapWordsDevice` and `PrefetchStateStrideWordsDevice` as `__aicore__ inline` helpers in `prefetch_runtime.h`; the shared Host-only ABI helpers remain unchanged for Host tests and callers.
- Switched Device candidate-state addressing, bitmap initialization, and reset-kernel layout calculations to the Device helpers.
- Rewrote the AIV post-lane condition as the established nested form: `if ASCEND_IS_AIV { if (block >= ...) { ... } }`.

CI on the exact commit `15fd6162f109d0e6f14759cbd541e1f4e8ce8f36` passed both the LIFetchV2 Prefetch Host Contract and KVAF Direct AIV SQ-CQ Host Model workflows. The A5 CCE Device rebuild is still pending; this commit is not yet a Device compile or runtime PASS.

## 9. A5 compile round 3 — Device compile passes; preprocess merge reruns and fails

The A5 gate at commit `3834cf331f46d5a69414294452896810ab03ba18` passed:

- Host Contract and Python syntax checks;
- CMake configure and Score precompile;
- AIC and AIV compilation in the `lifetchv2_preprocess` stage;
- the independent `lifetchv2` static library build, including AIC/AIV device objects and host stub.

The gate then failed while building `lifetchv2_bridge`. The log shows that after the standalone `lifetchv2` target completed, the build entered `lifetchv2_precompile` and `lifetchv2_preprocess` a second time. During this second preprocess pass, `ld.lld` reported `unknown file type` for the existing `aic_obj/.../score.cpp.o` and `aiv_obj/.../score.cpp.o` files at the `merge_aic_obj_text` / `merge_aiv_obj_text` steps.

The build gate had explicitly requested both `lifetchv2` and `lifetchv2_bridge`, even though the bridge links the `lifetchv2` target and CMake already builds that dependency. The gate was changed to request only `lifetchv2_bridge`, allowing CMake to build its dependency graph once. This is a build orchestration correction, not a Device source change.

**Verification still required:** rerun the A5 gate from a fresh, empty output directory on this commit. Confirm that the preprocess merge is executed once and that the bridge links and exports `lifetch_v2_prefetch_launch`. If the same `unknown file type` error remains on the first preprocess pass, inspect the generated `build.make` commands and the AIC/AIV object file types; do not make further source edits based on the current log alone.

## 10. A5 compile round 4 — complete Device and Bridge compile PASS

The user reran `run_lifetchv2_prefetch_runtime_a5_gate.sh` from a fresh output directory at commit `76461b53dde871582e990de73511400aaf755a27`.

The complete gate passed:

- Prefetch Host Contract and Python syntax checks;
- CANN 9.2.1 CMake configure and Score precompile;
- AIC and AIV compilation in `lifetchv2_preprocess`;
- AIC/AIV object text merge in that preprocess pass;
- generated AIC and AIV device object builds and final device object merge;
- Host stub and `liblifetchv2.a` link;
- `liblifetchv2_bridge.so` link;
- exported `lifetch_v2_prefetch_launch` symbol check.

The earlier `unknown file type` error did not recur after the gate requested only `lifetchv2_bridge`; CMake built its `lifetchv2` dependency once. This is an A5 compile/link PASS only, not a runtime PASS.

## 11. Next gate — A5 runtime correctness

The runtime benchmark uses `tests/operators/lifetch/test_lifetch.py bench --operator lifetchv2`. A positive `--prefetch-tokens` value selects `lifetch_v2_prefetch_launch`; zero selects the unchanged `lifetch_v2_launch`.

Start with identical synthetic geometry, seed, miss ratio, and replay settings for Prefetch-OFF and Prefetch-ON. The ON report must show a positive admitted count for the smoke case, CQ-completed count equal to admitted count, all admitted slot records in `Consumable`, status zero, and exact token/slot agreement in both forward and inverse mappings. The existing benchmark also checks TopK correctness, fetched KV payloads, and final mapping consistency.

Recommended progression:

1. BS1, all-cold fixture, Prefetch-OFF then Prefetch-ON, small token budget (128), one warmup and three measured replays.
2. Repeat at BS4 and BS16 with the same OFF/ON pairing.
3. Run the existing Prefetch-OFF `check` suites `basic,boundary,stateful` to verify the legacy path.
4. Only after correctness passes, compare latency and queue counts. Do not claim a performance gain from compile success or from an ON/OFF run with different fixtures.

KVAF remains an external dependency for the runtime test. Use the already pinned KVAF worktree and running service; this KVIP branch does not modify KVAF.

## 12. First A5 BS1 runtime result — correctness PASS, performance regression

**Run date:** 2026-12-05  
**Source:** user-provided A5 console log  
**Geometry:** BS1, Q4, history=131072, resident=16384, 100% miss, seed=43, Prefetch rank start=1024, Prefetch token budget=128, warmup=1, measured graph replays=3.

### 12.1 Functional result

- Prefetch-OFF benchmark: process exit 0; correctness PASS.
- Prefetch-ON benchmark: process exit 0; correctness PASS.
- Legacy regression: 10/10 checks PASS, including BS1/2/4/8/16/32, all-hit, all-miss, regular boundary, and stateful.
- The benchmark's code path checks Prefetch state status, CQ-completed count against admitted count, every admitted slot's Consumable state, bidirectional token/slot mapping, TopK correctness, and fetched KV payload correctness.

**Caveat:** the console summary does not print the per-row Prefetch candidate/admitted/completed counts. The saved `report.json` and `completed_timings.json` must be inspected to confirm that `admitted > 0`; the current check accepts `admitted == 0` if the remaining state is consistent. Therefore, the console's Prefetch-ON PASS proves launch and general correctness, but by itself does not prove that the configured 128-token Prefetch budget was actually exercised.

### 12.2 Timing result

| Metric | Prefetch OFF | Prefetch ON |
|---|---:|---:|
| Fused mean | 239.40 us | 2799.89 us |
| Fused P50 | 239.52 us | 2798.35 us |
| Fused P90 | 240.12 us | 2814.15 us |
| Fused P99 | 240.25 us | 2817.70 us |

The ON/OFF fused mean ratio is **11.70x** (an additional **2560.49 us**, approximately **1069.5% higher latency**). This is a preliminary BS1 result with only three measured graph replays, not a general performance conclusion. It is nevertheless too large to proceed to BS4/BS16 as a performance rollout.

### 12.3 Environment caveat

The interactive run printed `Build KVIP first: .../scripts/build.sh` and `STOP: KVIP_ENV_FAILED` while sourcing `scripts/env.sh`, but execution continued after the shell reported `There are stopped jobs`. The benchmark processes then completed. Before using these measurements as a clean baseline, verify the KVIP custom-op library and `ASCEND_CUSTOM_OPP_PATH`, and rerun from a controlled non-interactive shell after environment initialization succeeds. Do not ignore this warning merely because the benchmark process returned 0.

### 12.4 Diagnosis required before expanding the matrix

The current implementation performs candidate generation and Prefetch submission on Q0 after all four Q TopK lanes reach `TopKReady`; Q1–Q3 wait at `PrefetchComplete`. Candidate generation scans the configured rank interval, performs resident/pending/bitmap lookups, and exports a bounded list. It then reserves slots, builds up to the admitted number of WQEs, and submits the Prefetch batch before the normal FinalMiss path continues.

The current post trace records TopK, LIDU, post, CQ and commit timestamps, but does not isolate:
- candidate bitmap clear and rank-major scan;
- slot reservation and address validation;
- Prefetch WQE construction / SQ publication;
- Prefetch-to-FinalMiss barrier wait;
- CQ drain and mapping commit.

Instrument these sub-stages behind the existing diagnostic trace path (no always-on production timing overhead) before changing the algorithm. In parallel, inspect the saved Prefetch request counts to establish the actual admitted count and check whether the budget is being spent.

**Decision:** keep Prefetch opt-in and do not merge/enable it in production yet. Preserve the legacy `lifetch_v2_launch` path. First establish a clean environment, confirm positive admission, and localize the approximately 2.56 ms incremental cost. Only then run a small controlled token-budget/rank-start sensitivity test and expand to BS4/BS16.

## 13. Follow-up evidence: positive admission confirmed; candidate scan is the leading P1 target

**Source:** user-provided A5 report.json and source audit of this branch.

### 13.1 Prefetch admission is real

The ON report contains:

- candidates = 1,863
- admitted = 128
- completed = 128
- duplicates = 2,233
- truncated = 1,735

Thus the configured 128-token Prefetch budget was exercised and all 128 requests reached CQ completion. This closes the earlier uncertainty about a possible zero-admission PASS.

The candidate and duplicate counts sum to 4,096. With `prefetchRankStart=1024`, `TopK=2048`, and four queries, the current rank-major loop visits exactly `(2048-1024) * 4 = 4,096` query/rank positions. In this run, every visited position was either a newly discovered cold token or a duplicate; 1,735 of the 1,863 unique cold candidates were then discarded by the 128-token admission budget.

### 13.2 Confirmed candidate-generation work amplification

`BuildColdPrefetchCandidates` currently:
1. Clears all `(history+31)/32 = 4,096` bitmap words using scalar volatile GM stores.
2. Serially traverses all 4,096 rank-major query positions on the Q0 post lane.
3. Performs token-map, pending-map, and bitmap checks and exports all 1,863 unique candidates.
4. Only after returning does `RunPrefetchPostScoreChunk` compute the queue-aware budget and reduce the usable set to 128.

The Q1–Q3 post lanes wait at `PrefetchComplete` while Q0 performs this work. This is a strong, source-backed performance hypothesis for the 2.56 ms fused-path regression, not yet a measured attribution.

### 13.3 Confirmed redundant bitmap initialization

The host `lifetch_v2_prefetch_launch` always launches `lifetch_v2_reset_prefetch` before the Prefetch operator. That reset kernel zeros the full candidate-state allocation, including the bitmap. `BuildColdPrefetchCandidates` then clears the same 4,096 bitmap words again.

This duplicate clear is avoidable under the current host-launch contract. Remove it only while preserving the reset-before-prefetch launch invariant and adding a regression that exercises repeated graph replay.

The reset kernel also zeros the entire slot-record allocation (2,048 × 16 words = 128 KiB) and queue-ledger allocation. The current check reads only the first `admittedCount` slot records, and the queue record is populated before use. These clears are additional optimization candidates, but should be removed only after auditing all failure and no-admission paths.

### 13.4 Timing interpretation

The ON/OFF fused means differ by 2,560.49 us. Native-chain P50 is 376.36 us ON versus 403.19 us OFF; OFF native-chain mean is distorted by a single 1,824.88 us sample. The dominant regression is therefore isolated to the measured fused prototype path, not demonstrated in the separate native-chain timing.

### 13.5 Environment/source provenance is not yet clean

The user sourced `/tmp/KVIP-prefetch-runtime-20261205/scripts/env.sh`; it returned 1 with `Build KVIP first`. The script requires exactly one `csrc/operators/lidu/_custom_opp/vendors/*/op_api/lib/libcust_opapi.so` under that worktree. The inherited `ASCEND_CUSTOM_OPP_PATH` instead points to `/tmp/KVIP-prefetch-device-integration-20261205/...`.

The benchmark itself may have been launched from a different worktree than the manually checked `WT`; `run_v2_bench` builds/loads the LIFetchV2 bridge from the invoking source root and prints its absolute library path and SHA-256 in `cases/bench/worker.log`. Until that log and `cases/bench/config.json` are checked, do not claim the timed binary and LIDU vendor library came from one pinned worktree. The measured result is valid as an observed run, but source provenance remains unverified.

### 13.6 Next engineering gate

1. Recover `cases/bench/worker.log` and `cases/bench/config.json`; record the exact source root, branch, HEAD, LIFetchV2 bridge path/SHA, and all loaded LIDU vendor paths.
2. Make environment initialization succeed for the exact source root; do not silently reuse a different worktree's OPP library.
3. Add opt-in per-stage device-cycle counters using the existing `PrefetchCandidateState::reserved[5]` and `PostTrace::reserved` storage (no ABI-size change): candidate build, previous-queue drain, budget, address validation/reservation, WQE build/submit, and Q-lane wait.
4. Rebuild and run the same BS1 fixture with diagnostic tracing. Keep trace disabled in the measured performance replay.
5. After attribution, optimize candidate scan: preserve rank-major order but stop once a safe upper bound on the token allowance has been collected. The upper bound must include candidate/slot/request/transport/window limits and post-drain SQ/CQ capacity; do not simply hard-code 128.
6. Remove the redundant bitmap clear only under the verified reset-launch contract. Then repeat OFF/ON with more measured replays before expanding the matrix.

**Decision:** correctness PASS and positive Prefetch admission are confirmed. Keep the feature opt-in and PR draft. Do not merge until the source-provenance, staged timing, and repeated-run performance gates pass.

## 14. Trace-only Prefetch stage instrumentation added

**Commit series:** based on the source audit; latest instrumentation commit is `c4364eb878d97f79d43dc27b6275dfc5bd20dbe4`.

The following diagnostics were added without changing the size or offsets of the existing device ABI structures:

- `PrefetchCandidateState::reserved[0]`: candidate build duration.
- `reserved[1]`: previous queue drain duration.
- `reserved[2]`: budget calculation duration.
- `reserved[3]`: address validation plus slot reservation duration.
- `reserved[4]`: template load, descriptor preparation, WQE submission and publication duration.
- `PostTrace::prefetchTicks` (the previous reserved 64-bit word at the same offset): per-Q span from after `TopKReady` through `PrefetchComplete`, including Q-lane waiting.
- `v2_bench.py` now exports these fields under `prefetch_timing` in the diagnostic `v2_timeline.json`.

Instrumentation is guarded by the existing optional `postTrace` pointer. Normal performance runs with tracing disabled should not execute the added cycle reads or write the stage counters.

**Not yet A5-compiled or runtime-verified.** The next run must use the exact source root identified from the previous `worker.log`, verify the built `liblifetchv2_bridge.so` path/SHA and LIDU vendor path, then run one BS1 `diagnose --level 1` case. Diagnostic timings are for attribution only; rerun the ordinary untraced benchmark for performance acceptance.

## 15. Source provenance result from the 2026-12-05 BS1 Prefetch ON run

**Evidence:** the user-provided `config.json` and `worker.log`.

The measured ON run used:
- batch = 1; batch_per_round = 8; post_aiv_count = 8
- history = 131072; resident = 16384; miss_percent = 100
- prefetch_tokens = 128; prefetch_rank_start = 1024
- warmup = 1; iterations = 3
- KVAF root = `/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205`
- KVAF server = `127.0.0.1:54735`

The actual loaded LIFetchV2 bridge was:
`/tmp/KVIP-prefetch-runtime-20261205/build/lifetch/be843d086436dee6caa5/liblifetchv2_bridge.so`

Its logged SHA256 and independently computed SHA256 both equal:
`80aadb2d182904a25e289b043eb48e77d6f7012de363003ea475c276f51a652a`

The bridge's source root was the expected runtime Worktree, branch `work/lifetchv2-prefetch-runtime-20261205`, at HEAD:
`99e2fca27ca0238bdad5b99ff0725ad1d0e16b3d`

The Worktree was clean. GitHub comparison confirms that this tested HEAD is an ancestor of the current trace-instrumentation branch; the branch is 7 commits ahead, with the functional source changes limited to the trace additions/field rename and their diagnostic JSON export. The earlier timing therefore belongs to the expected runtime branch's pre-instrumentation implementation, not to the device-integration Worktree's LIFetchV2 bridge.

### Remaining OPP provenance gap

The runtime Worktree contained zero local `libcust_opapi.so` files at the time of this audit. Its inherited `ASCEND_CUSTOM_OPP_PATH` contained the separate `lifetchv2-prefetch-device-integration-20261205` vendor directory. The supplied output does not show the actual `libcust_opapi.so` path mapped into the worker process.

Consequently:
- LIFetchV2 bridge provenance: **confirmed**.
- LIDU custom OPP provenance: **not confirmed**.
- Whole-process binary provenance: **not yet closed**.

The worker's `run_worker()` explicitly prepends the current Worktree's local LIDU vendor directories to `ASCEND_CUSTOM_OPP_PATH`, but the pre-run worker had no local vendor artifact. Build the runtime Worktree's own LIDU OPP before the next test. Keep only the required FLA vendor paths inherited, then source this Worktree's `scripts/env.sh`; do not retain the device-integration Worktree's OPP directory.

### Rebuild and diagnostic gate

Reuse the pinned, already-built KVAF checkout from the recorded config and rebuild KVIP's LIDU and LIFetch libraries from this Worktree. Then verify exactly one local LIDU `libcust_opapi.so`, its SHA256, the resulting bridge path/SHA, and the worker's effective OPP path.

Only after that provenance gate passes, run one BS1 Prefetch ON `diagnose --level 1` case using the same geometry and admission settings. Preserve the generated `v2_timeline.json`, `report.json`, `worker.log`, and the exact bridge/OPP SHA256 values. The diagnostic replay is for attribution only; performance acceptance still requires a separate untraced OFF/ON replay with more samples.

## 16. Runtime OPP provenance logging added

Commit: `f3faf98771bf3680ba60bacef44d345f97870a0f`.

The isolated worker now emits:
- `KVIP_LIDU_OPAPI`: exact local `libcust_opapi.so` path and SHA256.
- `KVIP_ASCEND_CUSTOM_OPP_PATH`: effective OPP search path after the worker prepends this Worktree's vendor directory.
- `LOADED_RUNTIME_MAPS`: paths for `libcust_opapi.so` and `liblifetchv2_bridge.so` still mapped in the worker after the LIFetchV2 run.

This closes the previous logging gap without changing the operator ABI or device kernel. A successful diagnostic run must show the runtime Worktree's vendor directory first in the effective path; if a mapped `libcust_opapi.so` is reported, its path must resolve to that same Worktree. If no OPP mapping appears, retain the configured path/hash and treat actual OPP loading as unproven rather than inferring it.

## 17. Corrected isolated-worker OPP pinning for the V2 path

Commit: `5fee168bd3495605efade63566d3fc1dfd831041`.

A follow-up control-flow review found that V2 synthetic tests take the dedicated `run_config()` → `run_v2_bench()` branch and do **not** pass through the older `run_worker()` setup. Therefore logging only inside `run_worker()` would not have closed the V2 provenance gap.

The OPP setup is now centralized in `configure_lidu_opp()` and invoked by both paths, including immediately before `run_v2_bench()`. It:
1. Requires exactly one local LIDU `libcust_opapi.so` in this Worktree.
2. Resolves the local vendor directory and computes the library SHA256.
3. Removes inherited OPP entries belonging to any KVIP LIDU vendor tree, preventing a stale sibling Worktree from taking precedence.
4. Preserves unrelated custom OPP entries (for example FLA) and prepends this Worktree's own vendor.
5. Logs the exact library path/hash and effective `ASCEND_CUSTOM_OPP_PATH`.

The V2 worker also reports mapped `libcust_opapi.so` / `liblifetchv2_bridge.so` paths after the run. This correction is necessary before the next diagnostic can be considered source-pinned. It is Python worker setup only; no device ABI or kernel behavior changes.

## 18. A5 rebuild and single-case diagnostic procedure

Use the exact source Worktree and pinned KVAF root from the prior run. The build reuses the already-built KVAF binaries, but rebuilds this Worktree's LIDU OPP, Python extension, and LIFetch/LIFetchV2 libraries.

```bash
(
set +e
set +u
set +o pipefail

WT=/tmp/KVIP-prefetch-runtime-20261205
BRANCH=work/lifetchv2-prefetch-runtime-20261205
CODE_GATE=5fee168bd3495605efade63566d3fc1dfd831041
KVAF=/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205
KVAF_REV=54b5fd0b4703ed849467f357cfaca9f499236798
CANN=/usr/local/Ascend/cann-9.2.1
PY=/usr/local/python3.12.13/bin/python3
FLA=/usr/local/python3.12.13/lib/python3.12/site-packages/fla_npu/opp/vendors/fla_npu_transformer

DIRTY=$(git -C "$WT" status --porcelain)
if [ -n "$DIRTY" ]; then
    echo "STOP: RUNTIME_WORKTREE_DIRTY"
else
    git -C "$WT" fetch origin "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
    FETCH_RC=$?
    if [ "$FETCH_RC" -eq 0 ]; then
        git -C "$WT" merge --ff-only "origin/$BRANCH"
        MERGE_RC=$?
    else
        MERGE_RC=99
    fi

    CURRENT_BRANCH=$(git -C "$WT" branch --show-current)
    CURRENT_HEAD=$(git -C "$WT" rev-parse HEAD)
    git -C "$WT" merge-base --is-ancestor "$CODE_GATE" HEAD
    CODE_GATE_RC=$?

    KVAF_HEAD=$(git -C "$KVAF" rev-parse HEAD 2>/dev/null)
    if [ "$FETCH_RC" -ne 0 ] || [ "$MERGE_RC" -ne 0 ] ||
       [ "$CURRENT_BRANCH" != "$BRANCH" ] || [ "$CODE_GATE_RC" -ne 0 ] ||
       [ "$KVAF_HEAD" != "$KVAF_REV" ] ||
       [ ! -f "$KVAF/build-npu/bin/kvaf_execute_batch_get_kernels.o" ] ||
       [ ! -f "$KVAF/build-npu/bin/kvaf_execute_batch_put_kernels.o" ] ||
       [ ! -d "$FLA" ]; then
        echo "STOP: SOURCE_OR_KVAF_PREFLIGHT_FAILED"
        echo "BRANCH=$CURRENT_BRANCH HEAD=$CURRENT_HEAD KVAF_HEAD=$KVAF_HEAD"
    else
        source "$CANN/set_env.sh"
        CANN_RC=$?
        if [ "$CANN_RC" -ne 0 ]; then
            echo "STOP: CANN_ENV_FAILED=$CANN_RC"
        else
            export PATH="$(dirname "$PY"):$PATH"
            export ASCEND_CUSTOM_OPP_PATH="$FLA:$FLA/op_api/lib"
            PYTHON="$PY" "$PY" "$WT/scripts/build.py" --kvaf-root "$KVAF" --skip-kvaf-build --cann "$CANN" --soc Ascend950DT_9582 --jobs 8
            BUILD_RC=$?
            echo "KVIP_BUILD_RC=$BUILD_RC"

            if [ "$BUILD_RC" -eq 0 ]; then
                echo "===== LOCAL LIDU OPP ====="
                find "$WT/csrc/operators/lidu/_custom_opp/vendors" -path '*/op_api/lib/libcust_opapi.so' -type f -print
                find "$WT/csrc/operators/lidu/_custom_opp/vendors" -path '*/op_api/lib/libcust_opapi.so' -type f -exec sha256sum {} +

                source "$WT/scripts/env.sh"
                ENV_RC=$?
                echo "KVIP_ENV_RC=$ENV_RC"
                echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
                echo "===== LIFETCHV2 BRIDGE ====="
                find "$WT/build/lifetch" -name liblifetchv2_bridge.so -type f -print
                find "$WT/build/lifetch" -name liblifetchv2_bridge.so -type f -exec sha256sum {} +
            fi
        fi
    fi
fi
)
```

Before running the diagnostic, verify that the KVAF server is still listening on the recorded `127.0.0.1:54735`; if not, substitute the actual active server endpoint. Run one case:

```bash
(
set +e
set +u
set +o pipefail

WT=/tmp/KVIP-prefetch-runtime-20261205
KVAF=/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205
PY=/usr/local/python3.12.13/bin/python3
SERVER=127.0.0.1:54735
OUT=/tmp/lifetchv2-prefetch-runtime-diagnose-20261207-r1

if [ -e "$OUT" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS=$OUT"
else
    cd "$WT"
    PYTHONUNBUFFERED=1 "$PY" tests/operators/lifetch/test_lifetch.py diagnose --operator lifetchv2 --transport urma --input synthetic --kvaf-root "$KVAF" --kvaf-server "$SERVER" --device 4 --batches 1 --batch-per-round 8 --post-aiv-count 8 --queries 4 --index-heads 32 --history 131072 --resident 16384 --miss-percent 100 --prefetch-tokens 128 --prefetch-rank-start 1024 --warmup 1 --iterations 3 --level 1 --output "$OUT" --timeout-seconds 900
    echo "DIAG_RC=$?"
fi

echo "===== PROVENANCE ====="
grep -R -nE 'Running LIFetchV2|KVIP_LIDU_OPAPI|KVIP_ASCEND_CUSTOM_OPP_PATH|LOADED_RUNTIME_MAPS' "$OUT" --include='worker.log' 2>/dev/null

echo "===== DIAGNOSTIC ARTIFACTS ====="
find "$OUT" -type f \( -name report.json -o -name v2_timeline.json -o -name worker.log \) -print
)
```

Expected evidence:
- one local LIDU `libcust_opapi.so` and its SHA256;
- effective OPP path starts with this Worktree's `vendors/<vendor>`, with no sibling KVIP vendor path;
- the bridge path is under this Worktree's `build/lifetch/<hash>/`;
- `v2_timeline.json` contains per-row `prefetch_timing` counters.

If any build/provenance gate fails, stop before interpreting the stage timings.

## 19. A5 build + BS1 diagnostic result (2026-12-07)

**Source evidence:** user-provided build and diagnostic console output.

### Build gate: PASS

- Runtime branch: `work/lifetchv2-prefetch-runtime-20261205`
- Built HEAD: `bf565357fd272b2713c519e300b6a63e66703dd8`
- Pinned KVAF HEAD: `54b5fd0b4703ed849467f357cfaca9f499236798`
- CANN: 9.2.1; SoC: `Ascend950DT_9582`
- `scripts/build.py --skip-kvaf-build --jobs 8`: exit 0
- Runtime LIDU OPP:
  `.../KVIP-prefetch-runtime-20261205/csrc/operators/lidu/_custom_opp/vendors/customize/op_api/lib/libcust_opapi.so`
  SHA256: `05bdc9755f150f20ea56150fb5587e0c294c677f945cf04f826426b4d6df014d`
- Runtime LIFetchV2 bridge used by the diagnostic:
  `.../KVIP-prefetch-runtime-20261205/build/lifetch/23956d29b74d2e6582a5/liblifetchv2_bridge.so`
  SHA256: `8a06fc2743c571e9bed5b9b6c33d3bdd97469e250f2e239b5b103f507d6e1743`

### Correctness gate: PASS

- BS=1, History=131072, Resident=16384, Miss=100%
- Prefetch token limit=128; rank start=1024
- Post AIVs=8; batch-per-round=8; device=4
- `DIAG_RC=0`; worker exit=0; correctness PASS
- V2 unique misses = serial unique misses = 2646

### Performance: observation only, not acceptance

- Serial mean: 375.82 us (N=3)
- Fused V2 + Prefetch mean: 2780.01 us (N=3)
- The fused path is approximately 7.40x the serial mean in this single BS1 / 100%-miss diagnostic case. This is not a robust performance conclusion: sample count is three, and the test is a single synthetic workload.

The timeline reports (device ticks):
- LI: 11,291
- TopK + write: 23,293
- field labelled `LIDU`: 2,534,217
- Validate + post: 15,866

The `LIDU` interval is specifically `liduDone - topkDone` in `RunPost`. It includes the Prefetch phase (four-Q coordination, candidate build, queue drain, budget, address/slot reservation, WQE submission), subsequent miss preparation/packing, and slot/address validation. It must **not** be interpreted as the isolated execution time of the LIDU custom operator. Its share of the sum of the four printed intervals is about 98.05%, so the next analysis must decompose it using `prefetch_timing` from `v2_timeline.json`.

### New runtime provenance failure

Although the effective `ASCEND_CUSTOM_OPP_PATH` logged by the worker starts with the Runtime Worktree and contains no Device Integration Worktree path, `/proc/self/maps` after the run contains both:
- Runtime Worktree `libcust_opapi.so`
- Device Integration Worktree `libcust_opapi.so`

Therefore the OPP provenance gate is **not closed**. The map only proves both libraries are mapped; it does not prove which copy supplied a particular operator symbol or kernel registration. Possible sources include inherited `LD_LIBRARY_PATH`, `LD_PRELOAD`, another OPP path variable, or a library loaded before the current OPP path was reset. The supplied log does not include those environment values or the time at which the sibling library first became mapped.

### Staged loader-provenance instrumentation

Commit `2de621acea8211908ec40f139654e0c465e3d9f0` adds `RUNTIME_PROVENANCE` snapshots at:
1. `worker_entry` (after module-level imports, before run_config imports KVAF);
2. `after_configure_lidu_opp`;
3. `after_v2_bench_import`;
4. `after_lifetchv2`.

Each snapshot records `ASCEND_CUSTOM_OPP_PATH`, `ASCEND_OPP_PATH`, `LD_LIBRARY_PATH`, `LD_PRELOAD`, `LD_AUDIT`, `PYTHONPATH`, and the currently mapped LIDU/bridge library paths. This is diagnostic-only; it does not yet remove inherited loader paths.

**Next gate:** run the same single BS1 diagnostic with a new output directory. Determine the first snapshot containing the Device Integration OPP. Do not remove arbitrary CANN/FLA loader paths or accept performance results until this source is isolated. Also retain and inspect the raw `v2_timeline.json` `prefetch_timing` block; the console table alone is insufficient to identify the dominant Prefetch substage.


## 20. A5 BS1 diagnostic r2 — stale OPP appears during LIFetchV2 execution

**Run date:** 2026-12-07  
**Diagnostic output:** `/tmp/lifetchv2-prefetch-runtime-diagnose-20261207-r2`  
**Source commit tested:** `8852a3b40e0a37145d8e130c6ec00b0fd62d1f64`  
**Pinned KVAF:** `54b5fd0b4703ed849467f357cfaca9f499236798`

### 20.1 Preflight and functional result

The user-provided console output confirms:

- Runtime branch and HEAD match the expected source.
- CODE_GATE and TRACE_GATE ancestry checks both returned zero.
- Exactly one Runtime Worktree LIDU `libcust_opapi.so` exists; SHA256:
  `05bdc9755f150f20ea56150fb5587e0c294c677f945cf04f826426b4d6df014d`.
- Existing LIFetchV2 bridge SHA256:
  `8a06fc2743c571e9bed5b9b6c33d3bdd97469e250f2e239b5b103f507d6e1743`.
- KVAF server `127.0.0.1:54735` is reachable.
- KVIP environment initialization and BS1 diagnostic both returned zero.
- Correctness PASS; serial and V2 unique misses both equal 2,646.

Geometry: BS1, history=131072, resident=16384, miss=100%, Prefetch token limit=128, rank start=1024, post AIVs=8, batch-per-round=8, warmup=1, measured iterations=3.

### 20.2 OPP loading-stage finding

The provenance snapshots show no mapped `libcust_opapi.so` at:

1. `worker_entry`;
2. `after_configure_lidu_opp`;
3. `after_v2_bench_import`.

At `after_lifetchv2`, both the Runtime Worktree and Device Integration Worktree LIDU OPP libraries are mapped.

The initial worker environment still contained repeated Device Integration Worktree paths in `LD_LIBRARY_PATH` and many sibling Worktree entries in `PYTHONPATH`. `configure_lidu_opp()` successfully removed the sibling LIDU vendor from `ASCEND_CUSTOM_OPP_PATH`, but did not previously sanitize those other loader/import paths.

At the final snapshot, the Device Integration vendor path had also reappeared at the front of `ASCEND_CUSTOM_OPP_PATH`. The precise component that reintroduces it was not yet identified. The evidence narrows the issue to the runtime/import/loader path after the initial worker configuration; it does not yet prove which library supplied any particular operator symbol.

### 20.3 Performance observation

| Metric | Serial | Fused V2 + Prefetch |
|---|---:|---:|
| Mean | 362.36 us | 2773.96 us |
| P50 | 362.78 us | 2775.29 us |
| P90 | 363.41 us | 2776.28 us |
| P99 | 363.55 us | 2776.51 us |
| Samples | 3 | 3 |

The fused mean remains approximately 7.65x the serial mean. This is a single BS1 synthetic diagnostic with three samples and is not a performance acceptance result.

The device timeline reports LI=11,632 ticks, TopK+write=23,615 ticks, LIDU=2,544,582 ticks, and Validate+post=16,339 ticks. The LIDU interval is `liduDone - topkDone` and includes the Prefetch phase, coordination, candidate processing, queue work, subsequent miss preparation/packing, and validation. It is not an isolated custom-operator duration.

The console excerpt did not include the raw `prefetch_timing` JSON. Preserve and inspect `v2_timeline.json` in the next run; do not infer substage attribution from the LIDU aggregate.

### 20.4 KVIP-only remediation committed

Two commits were added to this Runtime branch after the r2 diagnostic:

- `8d92ff3cc72c339678d9768699a2692919d64a3b`: sanitize foreign KVIP Worktree paths from `PYTHONPATH`, `LD_LIBRARY_PATH`, `ASCEND_CUSTOM_OPP_PATH`, and `ASCEND_OPP_PATH` in the isolated worker environment and again when pinning the local LIDU OPP. Non-KVIP CANN, FLA and selected KVAF paths are preserved.
- `255084f6e49c5a1f575a7ecbc98e3d0e11a756c6`: add provenance snapshots after torch_npu import, bridge load, KVAF runtime creation, KVAF page upload, and immediately before/after the first LIFetchV2 submit.

These are Python worker/provenance changes only. They do not modify KVAF, the LIFetchV2 device ABI, or Device Kernel logic.

**Verification boundary:** both commits are present on the remote branch, but have not yet been executed on A5. No claim is made that the duplicate OPP mapping or performance regression is fixed.

### 20.5 Next A5 gate

1. Fast-forward the clean Runtime Worktree to `255084f6e49c5a1f575a7ecbc98e3d0e11a756c6`.
2. Verify the worker startup reports removed foreign KVIP entries from `LD_LIBRARY_PATH` and `PYTHONPATH`; verify the worker's initial and post-configuration snapshots no longer contain the Device Integration Worktree.
3. Run the same BS1 diagnostic geometry into a fresh output directory.
4. Identify the first new snapshot containing the Device Integration OPP, if any. If no snapshot contains it, verify the final `/proc/self/maps` has only the Runtime LIDU OPP.
5. Extract the complete `prefetch_timing` array from `v2_timeline.json` and report each substage in device ticks.
6. Only after provenance is clean, run untraced OFF/ON performance comparisons with a larger sample count. Do not expand to BS4/BS16 before the BS1 regression is explained.

**Current decision:** Prefetch remains opt-in. The r2 functional result is PASS, but the OPP provenance and performance gates remain open.


## 21. A5 BS1 diagnostic r3 — stale KVIP OPP removed; candidate scan dominates Prefetch

**Run date:** 2026-12-07  
**Diagnostic output:** `/tmp/lifetchv2-prefetch-runtime-diagnose-20261207-r3/20261207_102507_54282_014230`  
**Source commit tested:** `ed351442ececee438091acfa1699a6eef2acb190`  
**Pinned KVAF:** `54b5fd0b4703ed849467f357cfaca9f499236798`

### 21.1 Preflight and correctness

- Fast-forward to the expected source commit succeeded.
- CODE_GATE and TRACE_GATE both passed.
- Python syntax check passed.
- Existing Runtime bridge and Runtime LIDU OPP artifacts were present with their previously recorded SHA256 values.
- CANN and KVIP environment setup passed; KVAF server `127.0.0.1:54735` was reachable.
- BS1 diagnostic exited zero in 14 seconds.
- Geometry remained BS1, Q4, history=131072, resident=16384, miss=100%, Prefetch token limit=128, rank start=1024, post AIVs=8, batch-per-round=8, device=4, warmup=1, measured iterations=3.
- Serial and V2 unique misses both equal 2,646.

### 21.2 KVIP OPP isolation: PASS

The Device Integration Worktree path was removed from the worker's `ASCEND_CUSTOM_OPP_PATH`, `LD_LIBRARY_PATH`, and `PYTHONPATH` by the worker sanitizer. The R3 `/proc/self/maps` snapshots no longer contain the Device Integration Worktree `libcust_opapi.so`.

The mapped libraries include the Runtime Worktree LIDU OPP, FLA OPP, and (by the pre-submit snapshot) the CANN Batch Invariant OPP. These are distinct sources; the presence of multiple `libcust_opapi.so` files alone is not evidence of duplicate KVIP Runtime/Device Integration loading.

The Runtime Worktree LIDU OPP is absent through `after_kvaf_runtime_create` and first appears in the `after_kvaf_upload_pages` snapshot. This localizes its first observed mapping to the interval inside the `upload_pages()` sequence, which includes `link_to`, `initialize`, KVAF `batch_put` plus stream synchronization, and `prepare_access_table`. It does not yet prove which one of those calls caused the mapping.

The CANN Batch Invariant OPP is not present in the `after_kvaf_upload_pages` snapshot but is present by `before_first_lifetchv2_submit`; its precise first-load operation is also not yet isolated.

**Decision:** the stale sibling-KVIP OPP contamination gate is closed for this run. Do not remove FLA or CANN paths; they are separate vendor/runtime components.

### 21.3 Performance and Prefetch sub-stage attribution

| Metric | Serial | Fused V2 + Prefetch |
|---|---:|---:|
| Mean | 367.26 us | 2,774.96 us |
| P50 | 367.44 us | 2,774.56 us |
| P90 | 367.64 us | 2,776.32 us |
| P99 | 367.69 us | 2,776.71 us |
| Samples | 3 | 3 |

The fused mean is 7.56x the serial mean, or 655.58% slower. This remains a single synthetic BS1 diagnostic with three samples, not a performance acceptance result.

Device timeline: LI=10,932 ticks; TopK+write=23,337 ticks; LIDU interval=2,543,774 ticks; Validate+post=16,206 ticks. The LIDU interval is `liduDone - topkDone` and includes Prefetch coordination, candidate build, queue work, reservation, WQE submission, subsequent miss preparation/packing, and validation. It is not an isolated operator duration.

The saved `v2_timeline.json` reports:

| Prefetch sub-stage | Device ticks | Share of LIDU interval |
|---|---:|---:|
| Candidate build | 2,318,402 | 91.14% |
| Previous queue drain | 124 | 0.005% |
| Budget calculation | 309 | 0.012% |
| Address validation + slot reservation | 161,242 | 6.34% |
| WQE build + submit | 15,550 | 0.61% |

Other counters:
- candidates collected by the full scan: 1,863;
- admitted: 128;
- CQ completed: 128;
- configured rank-major scan positions: `(2048 - 1024) * 4 = 4,096`;
- 1,735 of the 1,863 collected cold candidates were beyond the 128-token admission allowance;
- per-Q Prefetch spans are approximately 2.498 million ticks, showing that the other Q lanes wait for the Q0 leader's Prefetch phase.

**Primary diagnosis:** the current implementation scans the full four-query rank tail and only applies the queue/slot budget after candidate generation. It spends most of the critical path constructing candidates that cannot be admitted. Address validation/reservation is a secondary cost; queue drain, budget arithmetic, and WQE submission are not the leading bottlenecks in this run.

### 21.4 Follow-up code changes committed after the R3 source was tested

The following changes are now on this Runtime branch; they have **not** yet been built or executed on A5:

- `d091d660df3e9d4699b196b0f4ecafac778e274c` and `908d3a2e98a4394395b644029b0f77adc8d0b7f1`: add provenance snapshots around KVAF `link_to`, `initialize`, first `batch_put` submit/sync, `upload_kv_pages`, and `prepare_access_table`. This isolates the OPP mapping interval without changing KVAF.
- `aadc41af535c5a4bb64d27fc951c43764b104a62`, `8de9f1e9b394396c7dbe40ea438c5355667bd9bf`, `e2d06491e38392439211f1fded0b0b8f8462bc34`, `63b0219ea5add57917f577375ddae0c5e5c022d5`, `69432a22664ee91407c16f4982f83ad2f000ed55`, `b4480d81819a79bdd8aef4cff4836e8dfc568fdf`, `4d4bc1735aacf8560d9e837bc9ae37db8c0aa969`, and `805d763a813fe5fbbd1bf1e51bbe8440a203bf26`: implement and model a budget-bounded rank-major candidate prefix.

The candidate-prefix optimization:
1. Computes a safe upper bound using the post-drain queue state, candidate capacity, slot capacity, request/transport/window limits, and FinalFetch SQ/CQ reserves.
2. Stops the rank-major scan once that many cold candidates have been collected.
3. Preserves the exact prefix that the old full scan would have admitted; the existing queue drain still occurs only when at least one candidate is found.
4. Recomputes the actual budget after the real queue drain before slot reservation/submission.
5. Exposes a `scan_limited` diagnostic flag and adds a Host Model test that checks prefix equivalence.

The duplicate bitmap clear remains unchanged in this patch so the next A5 result isolates the bounded-scan optimization. The reset kernel and candidate builder currently both clear the bitmap; removing that duplicate clear is a separate follow-up after measuring this patch.

### 21.5 Host CI and verification boundary

At commit `805d763a813fe5fbbd1bf1e51bbe8440a203bf26`:
- `host-contract`: PASS.
- `kvaf-sqcq-host-model`: PASS.

These CI results validate Host-side contracts/models only. They do not validate CANN Device compilation, A5 runtime correctness, or performance.

### 21.6 Next A5 gate

1. Fast-forward the clean Runtime Worktree to the latest branch HEAD.
2. Run the existing Host Contract and Python syntax gates.
3. Rebuild KVIP using the pinned KVAF root and `--skip-kvaf-build`; rebuild the Runtime LIDU OPP, Python extension, and LIFetchV2 bridge from this Worktree. Do not modify or rebuild KVAF.
4. Verify the new bridge path/SHA and exactly one Runtime Worktree LIDU OPP artifact.
5. Run the same BS1 diagnostic into a fresh output directory.
6. Confirm the new KVAF sub-stage snapshots identify the first operation that maps Runtime LIDU OPP.
7. Confirm `scan_limited=true`, admitted=128, completed=128, and exact TopK/KV/map correctness.
8. Compare candidate-build ticks against the R3 baseline of 2,318,402. Do not claim a performance win until the rebuilt Device path passes and the timing confirms it.
9. Keep Prefetch opt-in. Do not yet remove the duplicate bitmap clear or change address reservation; measure the bounded scan first.

**Current decision:** the stale sibling KVIP OPP contamination is resolved in R3. The dominant performance issue is now localized to full candidate generation before budget truncation. The bounded-prefix optimization is committed and Host CI passes, but A5 Device build/runtime verification remains open.


## 22. A5 BS1 diagnostic r4 — bounded candidate scan validated; Address Reserve is the next bottleneck

**Run date:** 2026-12-07  
**Diagnostic output:** `/tmp/lifetchv2-prefetch-runtime-diagnose-20261207-r4/20261207_105630_56551_036000`  
**Source commit tested:** `d8ffee1c5815f945ffaa32e00b15a3b1d4162b67`  
**Pinned KVAF:** `54b5fd0b4703ed849467f357cfaca9f499236798`

### 22.1 Preflight, build and correctness

- Fast-forward to `d8ffee1`: PASS.
- CODE_GATE and TRACE_GATE ancestry checks: PASS.
- Host Contract: all prefetch ABI, queue ledger, namespace and policy model checks PASS.
- Python syntax: PASS.
- KVIP build with `--skip-kvaf-build --jobs 8`: exit 0.
- KVAF server `127.0.0.1:54735`: reachable.
- Runtime LIDU OPP artifact count: exactly one in the Runtime Worktree; SHA256 remains `05bdc9755f150f20ea56150fb5587e0c294c677f945cf04f826426b4d6df014d`.
- Build output reports the newly built LIFetchV2 bridge at `build/lifetch/478c08805baffdb8358e/liblifetchv2_bridge.so`, SHA256 `48d0c6caf326446682c6915c97d01c11dff0e995bb07376abace85965d4896f8`. Older bridge artifacts remain in the build tree; the complete worker provenance line identifying the loaded bridge was omitted from the supplied console excerpt and must be retained in the next run.
- Worker sanitizer reports removal of inherited Device Integration Worktree entries from `LD_LIBRARY_PATH` and `PYTHONPATH`.
- BS1 diagnostic: exit 0; elapsed 14.1s.
- Geometry unchanged: BS1, Q4, history=131072, resident=16384, miss=100%, Prefetch token limit=128, rank start=1024, post AIVs=8, batch-per-round=8, device=4, warmup=1, measured iterations=3.
- Serial and V2 unique misses both equal 2,646.

The R4 excerpt includes the sanitizer result and one Runtime OPP artifact, but omits the detailed stage-by-stage `RUNTIME_PROVENANCE` lines. Therefore, the sanitizer action is confirmed; the exact first OPP mapping stage in R4 is not independently confirmed from the excerpt. Preserve the full worker log for the next run.

### 22.2 Bounded candidate scan: Device result PASS

R4 reports:
- `scan_limited=true`;
- candidates=128;
- admitted=128;
- completed=128.

The previous R3 full scan collected 1,863 cold candidates and then admitted only 128. R4 stops at the safe 128-candidate rank-major prefix. End-to-end correctness remains PASS and the unique-miss count remains identical to Serial.

This validates that the bounded candidate scan is active in the A5 Device path, rather than only in the Host Model.

### 22.3 Performance

| Metric | R3 | R4 |
|---|---:|---:|
| Serial mean (us) | 367.26 | 376.88 |
| Fused mean (us) | 2,774.96 | 613.28 |
| Fused P50 (us) | 2,774.56 | 612.75 |
| Fused P90 (us) | 2,776.32 | 614.76 |
| Candidate build (ticks) | 2,318,402 | 149,585 |
| Address reserve (ticks) | 161,242 | 157,855 |
| LIDU interval (ticks) | 2,543,774 | 372,145 |

Derived changes:
- Candidate Build reduced by 93.55%.
- LIDU interval reduced by 85.37%.
- Fused mean reduced by 77.90% (about 4.53x faster than R3).
- R4 Fused remains 62.73% slower than Serial in this one BS1 synthetic case. This is still diagnostic evidence, not performance acceptance.

R4 Prefetch sub-stage timings:
- Candidate Build: 149,585 ticks.
- Queue Drain: 95 ticks.
- Budget: 694 ticks.
- Address Reserve: 157,855 ticks.
- WQE Build + Submit: 15,769 ticks.
- Q prefetch spans: 326,571 / 326,840 / 327,035 / 326,463 ticks.

The five measured Prefetch sub-stages sum to 323,998 ticks. Address Reserve is now the largest sub-stage (48.72% of that sum), narrowly ahead of Candidate Build (46.17%). The full LIDU interval is 372,145 ticks; it also includes coordination and later miss preparation/packing/validation, so the five sub-stage sum is not expected to equal LIDU.

### 22.4 Address Reserve code-path review

In `RunPrefetchPostScoreChunk`, the current Address Reserve interval includes:

1. Output/local-HBM and remote-DDR range validation.
2. A loop over the admitted candidates that loads each token's remote address and checks the address range.
3. `ReservePrefetchSlots` validation pass:
   - candidate token and LRU physical slot bounds;
   - `tokenToSlot[token]` is unmapped;
   - `pendingSlots[token]` is unmapped;
   - victim token and reverse `tokenToSlot[victim]` mapping are consistent.
4. `ReservePrefetchSlots` publication pass:
   - write `pendingSlots`, `uniqueTokens`, `destinations`, and per-slot reservation metadata;
   - clean each individual `pendingSlots[token]` cache line.
5. Cursor update and bulk cache cleans for cursor, unique tokens, destinations, and slot records.

The aggregate R4 counter cannot yet identify which of these sub-stages dominates. Do not remove address checks, weaken victim/map validation, or batch cache maintenance until the internal timings identify the cost.

### 22.5 Follow-up diagnostic instrumentation committed after R4

The trace-instrumentation code is in `710aa575fa478ca19323369aed0fe6461020d501`; `ca1d1ced044253c27c2f44dac992c101d62ff2dc` documents the reserved-word usage and records the passing Host CI result. The subsequent branch-head changes only refresh this handover document. The instrumentation adds trace-only timing fields:

- `address_validation_ticks`;
- `slot_validation_ticks`;
- `slot_publish_ticks`;
- `slot_flush_ticks`.

These counters are stored in the first `PrefetchSlotRecord`'s existing reserved words and read from the slot buffer after the diagnostic replay. The existing aggregate `address_reserve_ticks` is retained. The PrefetchSlotRecord size and alignment are unchanged; normal untraced execution does not write these trace counters.

At code-bearing commit `ca1d1ced044253c27c2f44dac992c101d62ff2dc`:
- `host-contract`: PASS.
- `kvaf-sqcq-host-model`: PASS.
- The slot-record size/alignment assertions remain unchanged.
- No A5 Device build or runtime verification has yet been performed for the instrumentation commits.

### 22.6 Next A5 gate

1. Fast-forward the clean Runtime Worktree to `710aa575fa478ca19323369aed0fe6461020d501`.
2. Run Host Contract and Python syntax gates.
3. Rebuild KVIP LIDU OPP, Python extension and LIFetchV2 bridge against the same pinned KVAF root using `--skip-kvaf-build`. Do not modify or rebuild KVAF.
4. Confirm the worker actually loads the new bridge SHA, not one of the stale bridge artifacts still present in the build tree.
5. Repeat the same BS1 diagnostic geometry into a fresh output directory.
6. Confirm correctness, unique misses, `scan_limited=true`, admitted=128 and completed=128.
7. Extract the four new reservation sub-stage counters. Their sum should be close to the existing aggregate Address Reserve counter, allowing for counter placement and trace publication overhead.
8. Only after identifying the dominant internal stage, design a single-variable optimization. Candidate options to evaluate include combining address validation with the reservation validation pass, and batching pending-slot cache maintenance; neither is approved for implementation until the new timing evidence is available.
9. Keep Prefetch opt-in and do not expand to larger Batch until BS1's remaining regression is understood.

**Current decision:** the bounded candidate scan is validated on A5 and removes most of the R3 regression. The next task is to decompose Address Reserve, not to further change candidate generation or KVAF.


## 23. A5 BS1 diagnostic r5 — Address Reserve decomposed; validation fusion experiment

**Run date:** 2026-12-07  
**Diagnostic output:** `/tmp/lifetchv2-prefetch-runtime-diagnose-20261207-r5/20261207_111822_58794_977060`  
**Runtime source requested:** `c17f68719062baae24287d6356eb77f282de18cc`  
**Pinned KVAF:** `54b5fd0b4703ed849467f357cfaca9f499236798`

### 23.1 Build and correctness

- Runtime branch fast-forward to requested HEAD `c17f687`: PASS.
- KVAF revision equals the pinned revision: PASS.
- Host contract: all Prefetch ABI, queue ledger, namespace and policy model checks PASS.
- Python syntax checks: PASS.
- KVIP-only rebuild was started; KVAF was not rebuilt.
- Device diagnostic: `DIAG_RC=0`, PASS, elapsed 14.8s.
- Serial and V2 unique misses both equal 2,646.
- Prefetch summary: candidates=128, admitted=128, completed=128, `scan_limited=true`.
- Full worker provenance and build artifact SHA output were omitted from the supplied console excerpt. The worker sanitizer did report removal of the old Device Integration Worktree entries from `LD_LIBRARY_PATH` and `PYTHONPATH`; retain the full `RUNTIME_PROVENANCE` and loaded-bridge SHA lines in the next run to close the binary-provenance audit.

### 23.2 End-to-end diagnostic performance

| Metric | R4 | R5 |
|---|---:|---:|
| Serial mean (us) | 376.88 | 364.91 |
| Fused mean (us) | 613.28 | 608.84 |
| Fused P50 (us) | 612.75 | 609.08 |
| Fused P90 (us) | 614.76 | 610.55 |
| LIDU interval (ticks) | 372,145 | 375,330 |

R5 fused mean is 66.85% slower than Serial for this one BS1 / 100%-miss synthetic diagnostic. R5 is an instrumentation run, not a performance acceptance result. The small R4→R5 timing differences must not be interpreted as a code optimization because the Serial baseline also moved and the measured sample count is three.

### 23.3 Address Reserve sub-stage breakdown

| Stage | R5 ticks | Share of Address Reserve |
|---|---:|---:|
| Address Validation | 45,065 | 28.00% |
| Slot Validation | 55,412 | 34.42% |
| Slot Publish | 42,583 | 26.45% |
| Slot Flush | 17,750 | 11.03% |
| **Address Reserve total** | **160,969** | **100%** |

- Address + Slot Validation = 100,477 ticks, 62.42% of Address Reserve.
- Four measured sub-stages sum to 160,810 ticks.
- Difference from aggregate Address Reserve is 159 ticks (0.099%). The breakdown closes to 99.90%.

Slot Validation is the largest individual stage. The first optimization target is therefore to fuse the separate address-validation and slot-validation loops into one read-only validation pass. Slot Publish remains the second target; it includes per-token `pendingSlots` cache cleaning and should be decomposed separately only if validation fusion is insufficient.

### 23.4 R6 experiment: fuse address and slot validation

A separate experiment branch was created from the R5 source baseline:

`experiment/lifetchv2-prefetch-address-slot-validation-fusion`

The change is deliberately limited to validation traversal:

1. Move the remote address range check into `ReservePrefetchSlots`.
2. Read each candidate token once in the validation pass; validate its remote address and, when the slot range is valid, validate its physical slot and forward/reverse mapping.
3. Keep the entire pass read-only. No `pendingSlots`, cursor, destination, unique-token or slot-record reservation writes occur until every candidate passes validation.
4. Preserve error precedence: an invalid remote address is reported as `InvalidTransportAddress` before a slot-capacity or mapping failure is returned. When the slot range is invalid, the function still checks remote addresses but does not dereference the LRU slot array.
5. Check `token < history` before dereferencing the address or token-indexed maps.
6. Keep the existing publish and flush loops unchanged.

The trace layout now reports:
- `address_slot_validation_ticks`: the fused read-only validation pass;
- `slot_publish_ticks`: unchanged;
- `slot_flush_ticks`: unchanged.

The old R5 baseline for the fused validation comparison is 100,477 ticks (Address Validation + Slot Validation). Do not compare the new combined counter with either old sub-stage alone.

No KVAF source, V2 native ABI, PrefetchBindingsExt size, or PrefetchSlotRecord size/alignment is intentionally changed. The new implementation has not yet been compiled or run on A5.

### 23.5 R6 A5 acceptance gate

Keep the R5 geometry unchanged: BS1, Q4, history=131072, resident=16384, miss=100%, Prefetch limit=128, rank start=1024, post AIVs=8, batch-per-round=8, device=4, warmup=1, iterations=3. Prefer three fresh diagnostic output directories to assess run-to-run variance.

Required checks:
- KVIP-only build succeeds against the same pinned KVAF; do not modify or rebuild KVAF.
- Worker provenance identifies the R6 Runtime Worktree bridge and OPP artifacts, with hashes recorded.
- Serial and V2 unique misses remain 2,646.
- candidates=128, admitted=128, completed=128, `scan_limited=true`.
- Every admitted Prefetch slot is consumable and the final tokenToSlot/slotToToken mappings remain bijective.
- `address_slot_validation_ticks` is compared against the R5 combined baseline of 100,477 ticks.
- Aggregate `address_reserve_ticks`, LIDU interval and Fused mean are compared against R5 (160,969 ticks, 375,330 ticks and 608.84 us respectively). Use repeated-run medians; do not accept a local stage reduction if end-to-end Fused performance regresses.
- Boundary and stateful Prefetch regression tests remain PASS.

**Decision after R6:** retain the fusion only if correctness is unchanged and the repeated-run measurements show a real reduction in Address Reserve and no end-to-end regression. Otherwise revert this experiment and profile Slot Publish (especially per-token `pendingSlots` cache cleaning) as the next independent variable.


### 23.6 Source-contract and review status

The experiment branch also adds:

`tests/operators/lifetch/experiments/nextgen_prefetch_reserve_fusion_contract_test.py`

Run it from the repository root:

```bash
python3 tests/operators/lifetch/experiments/nextgen_prefetch_reserve_fusion_contract_test.py .
```

It checks the fused address predicate, token bounds before address dereference, LRU bounds before slot reads, no reservation writes before validation completion, typed error mapping, parser field naming, and unchanged ABI size assertions.

R6 source + runner baseline: `3ab3819b88b4016e2710dd7125cdfe03320a1326`; runner branch/KVAF preflight hardening: `4937d2f92090f1e0ea0d46783cd2b849bbdad77a`.

A repeatable A5 runner is also committed:

`tests/operators/lifetch/experiments/run_lifetchv2_prefetch_reserve_fusion_r6.sh`

It performs the Host Contract, fused-reservation source contract, Python syntax checks, KVIP-only build with `--skip-kvaf-build`, artifact hash listing, and three same-geometry A5 diagnostic runs. It prints the full worker provenance lines and the fused validation timing from each run.

**Not yet verified:** A5 Device compilation, A5 execution, repeated-run timing, and boundary/stateful regression. Do not merge this experiment into `main-nextgen` or replace the R5 baseline branch until those gates pass.


**Timing comparability note:** the fused validator receives the original `stageBegin` timestamp from `RunPrefetchPostScoreChunk`. Therefore `address_slot_validation_ticks` includes the same caller-side output-range prechecks that were included in R5 `address_validation_ticks`, plus the fused slot checks. The new counter can be compared against the R5 sum of 100,477 ticks; a small fixed difference remains possible from the changed function-call and cursor/capacity-check placement.
