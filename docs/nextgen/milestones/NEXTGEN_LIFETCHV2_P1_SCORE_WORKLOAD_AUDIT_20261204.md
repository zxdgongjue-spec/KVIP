# LIFetchV2 P1 — Native Score Scheduling and Q-Weighted Workload Audit

- Date: 2026-12-04
- Repository: `zxdgongjue-spec/KVIP`
- Audited source: `d0cf10c66900a0d1cedc4ac96decc7bc048876e6`
- Integration branch: `experiment/lifetchv2-nextgen-dynamic-integration`
- CPU oracle commit: `9ba5a3b2dddc29e2e367da3c92c8ee7b3ef3ac04`
- Scope: P1-A/P1-B are source audit and CPU-only scheduling oracles with no production scheduling change. P1-C adds opt-in diagnostic timing via an optional sidecar; no NPU performance claims until A5 validation.
- Stage handoff: [P1-C migration and workload strategy summary](NEXTGEN_LIFETCHV2_P1C_MIGRATION_AND_WORKLOAD_STRATEGY_20261204.md).

## 1. Native V2 Score scheduling contract

Relevant source:
- `csrc/operators/lifetchv2/include/round_schedule.h`
- `csrc/operators/lifetchv2/op_kernel/score.cpp`
- `csrc/operators/lifetchv2/op_kernel/post_group.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/arch35/quant_lightning_indexer_kernel_arch35.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/quant_lightning_indexer_common.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer_v2/op_kernel/arch35/common/lightning_indexer_v2_kernel_base_arch35.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/arch35/quant_lightning_indexer_service_cube_arch35.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/arch35/quant_lightning_indexer_service_vector_arch35.h`

### 1.1 Round and core reservation

- Maximum batch is 32.
- One Score tile is 128 S2 tokens.
- Internal Score cut alignment is 16 tiles (2,048 tokens).
- `batchPerRound` partitions the batch into consecutive row groups.
- `postAivs` must be at least 4, divisible by 4, and smaller than twice the cube-core count.
- `reservedAic = postAivs / 2`.
- Round 0 uses all cube cores for Score: `ScoreCores(0) = cubeCores`.
- Later rounds use `cubeCores - reservedAic` Score cores.
- The reserved Post AIV vectors begin at `FirstPostVector() = (cubeCores - reservedAic) * 2`.

This is an intentional overlap structure: the reserved AIV vectors participate in Score during round 0, then leave the later Score rounds and enter `RunPost`. A Planner must preserve this round/core contract initially; it must not treat every round as having the same Score-core budget.

### 1.2 Current row order and cut calculation

For each round, the current code:
1. Clips each request's key length to `history`.
2. Converts it to `tiles = ceil(keyLength / 128)`.
3. Stable-sorts rows by ascending tile count.
4. Forms one concatenated tile coordinate over the sorted rows.
5. For each Score core cut `c`, calculates `target = totalTiles * c / scoreCores`.
6. Converts the global target back into a row-local tile boundary.
7. Snaps an internal row boundary to 16-tile alignment using the round-rotating bias 8, 0, 15.

The same order and boundaries are recomputed by `RunPost` to build its active-producer mask before it waits on Score-ready flags. Therefore any new schedule must be shared exactly by:
- the Score producer in `score.cpp`; and
- the Score-ready consumer-mask calculation in `post_group.h`.

Changing only the producer would make Post wait on the wrong producer set or fail to wait for a producer that actually ran.

## 2. Actual-Q work is present in the kernel but absent from the current scheduler

### 2.1 What QLI actually computes

The V2 Score kernel passes `ScoreBindings.queryLengths` into QLI as `actualSeqLengthsQ`.

Source constants and calculations establish:
- `S1_BASE_SIZE = 4`.
- `gSize = 32`.
- `mBaseSize = S1_BASE_SIZE * gSize = 128`.
- QLI clamps the actual S1/query count to the static Q4 shape.
- For active Q in 1..4, `gS1SplitNum = ceil(activeQ * 32 / 128) = 1`.
- The actual M extent for that one group is `activeQ * 32`.
- Each S2 tile invokes one AIC MM1 path and its paired AIV vector path.
- The two AIV vectors divide the active query rows: Q1 gives 1/0, Q2 gives 1/1, Q3 gives 2/1, Q4 gives 2/2.

Consequently, a first-order arithmetic/Score-work proxy is:

```text
tiles[row] = ceil(min(keyLength[row], history) / 128)
score_work[row] = activeQ[row] * tiles[row]
```

This follows the actual S1 extent consumed by QLI. It is not yet a calibrated latency model.

### 2.2 Do not use queryEnds as the Score-work Q factor

The V2 QLI tiling is constructed with `sparseMode = 0`. The per-query `queryEnds` are consumed later by Post to limit TopK visibility. They are not passed as an independent Score-pruning mask into QLI.

For Score workload estimation, use the request's `actualSeqLengthsQuery` / `queryLengths` value (clamped to Q4), not the number of nonzero `queryEnds` and not the sum of per-query visible lengths.

### 2.3 Current test coverage gap

In `tests/operators/lifetch/support/v2_bench.py`:
- `qlength` is initialized as `scratch((batch,), QUERIES)`, i.e. every synthetic request has Q4.
- Real replay also starts with that Q4 `qlength`; it uploads captured `query_ends` separately and derives key length from the final visibility bound.
- `validate_v2_geometry` documents the current comparison fixture as Q4-only.

Thus the existing V2 benchmark does not currently exercise a mixed active-Q batch. Existing Q4 performance data cannot validate a Q-weighted Planner. A dedicated partial-Q correctness/performance fixture is required before any production integration.

## 3. Candidate: stable Q-weighted tile scheduling

The isolated candidate uses:

```text
work[row] = activeQ[row] * ceil(min(keyLength[row], history) / 128)
```

Candidate steps:
1. Read the same key lengths and query lengths consumed by QLI.
2. Clamp active Q to 0..4, matching QLI's static Q4 bound.
3. Stable-sort rows by ascending `work[row]`.
4. Partition the concatenated Q-weighted work coordinate evenly across the round's Score cores.
5. Convert a weighted cut back to a row-local tile offset by dividing by that row's active Q.
6. Apply the existing 16-tile alignment and the same round bias 8/0/15.
7. For Q=0, emit no Score tile range. QLI already returns before MM1/vector work for a zero actual S1 length.

Uniform-Q parity is an important safety property: when every request is Q4, the weighted schedule must produce exactly the same per-row/per-core tile ranges as the current schedule. The CPU oracle asserts this.

## 4. CPU oracle added

File:
`tests/operators/lifetch/experiments/lifetchv2_weighted_score_planner_oracle.cpp`

The oracle:
- includes the production `round_schedule.h` and uses its exact baseline order/boundary helpers;
- implements the weighted candidate separately, without changing production code;
- checks RoundSchedule reservation behavior;
- checks exact Q4 range parity;
- checks Q=0 Score-range elimination;
- checks contiguous/no-gap/no-overlap tile coverage;
- checks preservation of total Q-weighted work;
- runs 2,000 deterministic randomized schedule/shape cases.

Build and run inside the shared KVIP worktree:

```bash
set +e
set +u

WT=/home/z00945955/Fuse/lifetchv2-nextgen-dynamic-integration/KVIP

c++ -std=c++17 -O2 -Wall -Wextra -Werror \
  -I "$WT/csrc/operators/lifetchv2/include" \
  "$WT/tests/operators/lifetch/experiments/lifetchv2_weighted_score_planner_oracle.cpp" \
  -o /tmp/lifetchv2_weighted_score_planner_oracle

BUILD_RC=$?
echo "ORACLE_BUILD_RC=$BUILD_RC"

if [ "$BUILD_RC" -eq 0 ]; then
  /tmp/lifetchv2_weighted_score_planner_oracle
  echo "ORACLE_RUN_RC=$?"
fi
```

The example workload is B16, history 512K, batchPerRound 16, cubeCores 32, postAivs 16, with mixed active Q values including Q=0. The output compares the current tile-only schedule and the Q-weighted candidate in Q-tile work units.

**Interpretation restriction:** max-core-work and max/mean are integer-model load-balance indicators only. They are not NPU latency, throughput, TPOT, or expected speedup. The C++ oracle must pass before these model values are used for further candidate ranking.

## 5. Production integration constraints

No production scheduling change is included. P1-C adds opt-in ScoreRange timing instrumentation only; normal graph runs leave the sidecar null and retain the original Ready layout.

If the candidate survives CPU validation, the first production experiment must:
- add the active-Q input to the schedule calculation using the existing `queryLengths` binding (no new active-Q ABI field);
- preserve null-pointer semantics: a null query-length pointer means static Q4, matching QLI;
- clamp the active Q count exactly as QLI does;
- use the same weighted row order and weighted boundary in `score.cpp` and `post_group.h`;
- keep the existing `ReadyWord` row/producer layout and reset behavior;
- preserve the round-0 all-core rule and later-round Post reservation;
- keep native tile-only scheduling as a fallback until device correctness and paired performance tests pass.

Q=0 requires particular attention: Score must publish no expected producer for that row, and Post must compute an empty active mask rather than wait for flags that will never be published.

## 6. Cost-model limitations to calibrate

`activeQ * tiles` captures the leading QLI MM1/vector work dimension, but omits:
- fixed per-`ScoreRange` invocation and synchronization cost;
- per-core AIC/AIV critical-path differences;
- 16-tile alignment waste;
- partial final tile and key-scale DMA grouping;
- key-page/block-table locality and HBM behavior;
- the overlap between Score rounds and Post service;
- per-row TopK/Post work, which is not the Score Planner's objective.

The next calibration must use mixed-Q inputs and the existing V2 per-AIV Score trace, not just whole-graph time. The current benchmark must first be extended or supplemented to produce Q1/Q2/Q3/Q4/zero-query cases while preserving a valid Q4 reference path.

## 7. Next acceptance sequence

### P1-A — CPU oracle
- Build with host C++ compiler.
- Require `LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS`.
- Retain the raw command output.

### P1-B — mixed-Q correctness fixture
- Cover active Q = 0, 1, 2, 3, 4.
- Cover key lengths at 0, 1 tile, 15/16/17 tiles, 64K, 128K, and history boundary.
- Verify QLI score outputs and ensure Post does not wait on skipped Q=0 Score producers.
- Keep the existing Q4 fixture unchanged.

### P1-C — Score timing calibration
- Capture per-AIV Score begin/end for each request and active producer.
- Compare measured per-request/per-core Score time against tile-only and Q-weighted work.
- Fit fixed shard overhead and AIC/AIV effects only after obtaining paired data.

### P2 — Planner candidate ranking
- Retain the native tile-only schedule as candidate zero.
- Compare several weighted/alignment-aware candidates using the calibrated Cost Model.
- Select a candidate only if it improves held-out maximum Score completion time without correctness or Post-overlap regressions.

### P3 — controlled device integration
- Integrate the chosen schedule into both producer and consumer.
- Run eager correctness, Graph Replay correctness, and paired device timing.
- Keep the native schedule as rollback path.

## 8. Current state

- A5 host NPU and container minimal torch_npu compute: PASS on selected NPU 7.
- P1-A CPU oracle: strict GCC 12.3.1 build and execution PASS at commit `94d43707132420c69e0e46068e00338a551f5c53`.
- P1-A result: `LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS`, `PASS tests=4 random_cases=2000`.
- Mixed-Q example: modeled maximum per-core work 1,728 -> 1,152 (33.33% reduction); this is an integer scheduling result, not NPU latency.
- Production Score scheduling: unchanged.
- KVAF main graph-resource API compatibility: remains a separate unresolved integration item from M0.1.

## 9. Strict host-build warning cleanup and P1-A acceptance

The first GCC 12.3.1 host build with `-Wall -Wextra -Werror` rejected two source warnings:
- `-Wcomment`: a backslash at the end of a `//` comment line triggered translation-phase line splicing.
- `-Wunused-function`: the helper `MakeRequests()` was defined but never used.

Both were fixed without weakening compiler flags or changing the scheduling model:
- replace the multi-line commented shell command with a documentation reference;
- remove the unused helper.

Fix commit: `d11f2c57c1f9ff9986558e91f5350b244ed0a267`.

The user subsequently pulled commit `94d43707132420c69e0e46068e00338a551f5c53`, built with `-std=c++17 -O2 -Wall -Wextra -Werror`, and executed the oracle successfully:
- `BUILD_RC=0`
- `LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS`
- `PASS tests=4 random_cases=2000`
- `ORACLE_RC=0`

P1-A is therefore accepted. The reported 33.33% remains model-only and must not be described as measured kernel speedup.

## 10. P1-B: mixed-Q scheduling and Ready-mask contract

### 10.1 QLI source evidence

The V2 Score kernel passes `args->queryLengths` to QLI as `actualSeqLengthsQ`. QLI reads the actual S1 length for each row and derives the active query count:
- `quant_lightning_indexer_kernel_arch35.h::GetS1S2ActualSeqLen` reads and clamps `actS1Size`.
- `lightning_indexer_v2_kernel_base_arch35.h::CalcGS1LoopParams` derives the active M extent from `actS1Size * gSize`.
- Current V2 constants are `gSize=32`, `S1_BASE_SIZE=4`, `mBaseSize=128`.
- `CalcS2LoopParams` sets `actMBaseSize` to the remaining active S1-by-G extent.
- `quant_lightning_indexer_service_cube_arch35.h::ComputeL0c` sets MMAD M to `CeilAlign(s1gL0RealSize, BLOCK_CUBE)`.
- `quant_lightning_indexer_service_vector_arch35.h::ProcessVec1` divides the active S1 rows across the two AIVs.

For Q=1..4, the raw active M extents are 32, 64, 96, and 128. However, the Cube service first pads the S1G extent to `2 * gSize = 64`, then pads MMAD M to `BLOCK_CUBE = 16`. The resulting MMAD M is 64, 64, 128, and 128. The Vector service independently splits active S1 rows as [1,0], [1,1], [2,1], and [2,2] across its two AIVs. Therefore `Q * S2Tiles` is only a coarse proxy; P1-C measures AIC and AIV ScoreRange intervals separately.

### 10.2 Producer/Consumer synchronization constraint

The current producer in `score.cpp` uses `OrderScoreRows()` and `ScoreBoundary()`, then publishes Ready after `ScoreRange()`. The current consumer in `post_group.h::RunPost` independently reconstructs the same Tile-only plan to build its active producer mask.

QLI `ScoreRange()` returns early when actual S1 or S2 length is zero. However, the current outer producer still publishes Ready after that call returns. A weighted plan that gives Q0 no range would instead publish no Ready flags for that row. Therefore the weighted Producer and Post Consumer must switch to the same weighted plan together; a Producer-only change can leave the old Consumer waiting on flags that will never be published.

### 10.3 P1-B test additions

Commit `111789d471ad6873c767b45d06e3ff0801b4d761` extends the CPU oracle:
- `TestUniformQParity`: 512 deterministic-seed schedule configurations across uniform Q1/Q2/Q3/Q4; weighted ranges must exactly match the native Tile-only plan.
- `TestMixedQReadyMaskParity`: 2,000 random mixed-Q schedule configurations; modeled weighted Producer and weighted Consumer masks must match.
- A deterministic negative control proves that the weighted Q0 Producer mask is empty while the legacy Tile-only Consumer mask is nonempty for the same row. This captures the asymmetric-integration hazard.
- Existing Q0 fast-skip and random tile-coverage checks remain enabled.

Expected output after strict host build/run:
`PASS tests=5 random_cases=2000 uniform_q_cases=512 ready_mask_cases=2000`.

The P1-B source extension was first compiled on the A5 host with `-std=c++17 -O2 -Wall -Wextra -Werror`. The first attempt failed at the uniform-Q random fixture because `std::mt19937::result_type` was list-initialized into the `uint32_t` request length without an explicit cast (`-Werror=narrowing`). This was a host C++ test-source issue, not a device-kernel or algorithm failure.

Fix commit: `e820465a4a391fd8b686b4c64eea94914465cd6e`. The random expression is now explicitly cast to `uint32_t`; the generated range and test logic are unchanged.

The user ran the fixed source on the A5 host at commit `1db22b492b83f1708732ddf627f173e5ecc911cc`:
- `BUILD_RC=0`
- `LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS`
- `PASS tests=5 random_cases=2000 uniform_q_cases=512 ready_mask_cases=2000`
- `ORACLE_RC=0`

P1-B is accepted. This remains a CPU scheduling/synchronization oracle result, not NPU latency evidence.

### 10.4 Scope

- P1-B itself did not change production scheduling or launch behavior.
- No CANN build or NPU kernel launch was part of P1-B.
- P1-C subsequently added opt-in ScoreRange trace instrumentation; it preserves the Ready layout and does not change the Tile-only schedule.


## 11. P1-C: AIC/AIV ScoreRange profiling

### 11.1 Corrected QLI cost geometry

The initial arithmetic proxy `activeQ * S2Tiles` is insufficient as a separate AIC/AIV model. The checked-in Arch35 path shows:
- `CalcGS1LoopParams` derives the active M extent from `activeQ * gSize`.
- Cube pads `s1gL1RealSize` to `2 * gSize` before the L0 loop.
- `ComputeL0c` then sets MMAD M to `CeilAlign(s1gL0RealSize, BLOCK_CUBE)`.
- Vector `ProcessVec1` splits active S1 rows between two AIVs using `ceil(Q/2)` and `floor(Q/2)`.

With `gSize=32`, `mBaseSize=128`, and 16-row Cube alignment, Q1/Q2 have MMAD M=64 and Q3/Q4 have MMAD M=128. AIV row splits are [1,0], [1,1], [2,1], [2,2]. Therefore P1-C records AIC and AIV timings separately; it must not use a single linear Q multiplier as the final cost model.

### 11.2 Optional device trace layout

The first instrumentation draft expanded each per-AIV Ready record from 16 to 32 uint64 words. That was rejected during migration-isolation review because it increased the existing Ready reset footprint for every invocation.

The corrected implementation preserves the original 16-word Ready record and adds an optional `scoreTrace` sidecar pointer at the end of `ScoreBindings`:
- Ready words 0..15 retain the original one-cache-line-per-AIV layout;
- AIV words 1/2 and 3/4 record AIV `ScoreRange` begin/end ticks and assigned S2 tile begin/end;
- `scoreTrace` is an optional `uint64[batch][aic_count][16]` buffer, with one isolated 128-byte cache line per AIC;
- AIC words 0/1 and 2/3 record AIC `ScoreRange` begin/end ticks and assigned S2 tile begin/end.

The sidecar is allocated only for an instrumented diagnostic replay. Normal graph runs pass a null `scoreTrace` pointer and keep `postTrace=0`; no AIC timestamp reads/writes or sidecar allocation occur. The Ready record size, ReadyWord stride, and reset footprint remain unchanged. Existing ScoreBindings fields retain their offsets; the optional pointer is appended after the existing packed scalar fields. This is an internal binding extension only: the exported `lifetch_v2_launch` signature and all pre-existing field offsets remain unchanged; the binding payload appends one optional pointer, set to zero for normal runs.

These intervals include each side's QLI cross-core synchronization and pipeline waits. They are ScoreRange-side elapsed intervals, not isolated MMAD or vector instruction times. Device ticks are retained without converting to microseconds until the counter frequency is verified. The current report does not claim that AIC and AIV absolute timestamps share a verified epoch/frequency; compare durations within each engine and do not infer cross-engine overlap from the HTML timeline until that alignment is checked.

### 11.3 Active-Q diagnostic fixture

Commits `2db284721d5308a443c2431ae7070c2a1f8e9757` and `c6581f04238f28e0c03eae07b9670d8efc261cf9` add:
- synthetic active-Q broadcast or one explicit active-Q value per request;
- inactive Q lanes with zero visible length and correctness checks that require no TopK IDs;
- a profile option that skips the current Q4-only native LIDU/Fetch serial comparison;
- a diagnostic native QLI TopK reference for Q1/Q2/Q3/Q4, comparing score multisets rather than exact IDs so tied cutoffs remain valid;
- extraction of per-AIC and per-AIV intervals, assigned tile ranges, P50/P90/P99/max durations, and ticks-per-tile summaries grouped by active Q and S2 tile count; AIV lane 0 and lane 1 are summarized separately;
- an HTML per-core timeline with AIC and its two AIV intervals; the JSON marks cross-engine clock alignment as unverified.

The CPU-only contract test is `tests/operators/lifetch/experiments/lifetchv2_score_profile_contract_test.py`. It validates active-Q vector handling, QLI padded-M geometry, AIV row splitting, AIC interval extraction, per-core tile attribution, and summary grouping.

### 11.4 Current source revision and validation status

- Branch: `experiment/lifetchv2-nextgen-dynamic-integration`
- P1-C implementation code revision before this status update: `b56f1145d729f88928208db9e6fa834b32d79901`
- The earlier P1-B A5 result at `1db22b492b83f1708732ddf627f173e5ecc911cc` remains valid for that source revision.
- The CPU oracle has since gained a Ready/ScoreBindings layout assertion and must be rerun at the current HEAD; do not reuse the earlier P1-B PASS as evidence for this added assertion.
- P1-C Python contract, CANN build, native QLI parity, and A5 Q1/Q2/Q3/Q4 profiling are not yet reported as executed.
- No weighted Score scheduling has been integrated. The production scheduling policy remains Tile-only; this milestone measures the existing path to calibrate a future candidate.

### 11.5 P1-C acceptance gate

P1-C source is committed but still requires validation on the A5 host:
1. Re-run the strict host C++ oracle build and execution; it now asserts the original 16-word Ready stride, unchanged PostTrace offset, and appended optional AIC trace pointer offset. Expected summary: `PASS tests=6 random_cases=2000 uniform_q_cases=512 ready_mask_cases=2000`.
2. `py_compile` all changed Python files and run the CPU profile contract test.
3. Build the LIFetchV2 CANN library with the current CANN 9.2.1 toolchain.
4. Run B16, one round, History=131072, Resident=16384, PostAIV=16 for uniform Q1, Q2, Q3, and Q4. Use the native serial reference for Q4.
5. For every run, require V2 end-to-end internal checks and `native_qli_topk_parity=PASS`; inspect `v2_timeline.json`.
6. Require nonempty `score_aic_intervals`, `score_producers`, and `score_profile_summary`; verify the AIC/AIV lane counts and request identities.
7. Compare AIC, AIV lane 0, and AIV lane 1 P50/P90/P99 independently. Repeat selected cases before fitting a cost model.
8. Compare the uninstrumented Q4 Graph Replay path at baseline commit `1db22b492b83f1708732ddf627f173e5ecc911cc` and the P1-C revision, using separate worktrees/build caches and identical inputs. Both runs must keep `postTrace=0` and `scoreTrace=0`. Require no repeatable regression beyond run-to-run noise; otherwise move the instrumentation into a separate diagnostic build or compile-time variant before accepting it.

No weighted Producer/Consumer production scheduling change is included in P1-C. The production kernel still uses the native Tile-only partition. P1-C is measurement instrumentation and fixture support only.
