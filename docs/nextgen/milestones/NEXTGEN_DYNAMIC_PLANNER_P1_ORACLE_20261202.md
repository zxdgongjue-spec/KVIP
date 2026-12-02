# NextGen Dynamic Planner P1：Oracle 阶段审计与候选搜索结论

日期：2026-12-02

## 1. 研发边界

- Repository: zxdgongjue-spec/KVIP
- Baseline branch: experiment/nextgen-v4-prefetch-reuse-p1
- Baseline HEAD at P1 start: cfd177e97e19369e01394d7d143db1a4755cd6cb
- Independent branch: experiment/nextgen-dynamic-planner-opt-p1
- Draft PR: https://github.com/zxdgongjue-spec/KVIP/pull/2
- Hardware target: Ascend A5 / Ascend950DT_9582
- Target software: CANN 9.2.1 / torch_npu 2.10.0.post7

P1 branch is based on the current Prefetch P1 branch so the two workstreams share the same integration baseline. The Dynamic Planner P1 branch changes only test / workflow / documentation files. It does not modify production Planner, DevicePlan, Prefetch, Kernel, or runtime code.

The following production files have identical Git blob SHAs at the P1 baseline and the preceding Prefetch integration snapshot:

- op_host/nextgen/planner_core.hpp
- op_host/nextgen/mtp_planner.cpp
- op_host/nextgen/mtp_planner.h
- op_host/nextgen/device_plan.cpp
- tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py

This confirms that the current Planner audit is not silently mixing a different MTP implementation from the Prefetch branch.

## 2. Current Planner structure

The current MTP planner has three relevant layers:

1. Generic candidate generation in planner_core.hpp: Count, Split2, Split4, Split8, Fill, Equal, General.
2. MTP-specific planning in mtp_planner.cpp: Geometry, Effective Capacity, nine Target ratios, MTP Cost, and final Gate / Plan selection.
3. Host descriptor construction in device_plan.cpp: QueueOffsets, Tasks, RowOffsets, RowIds and fixed DevicePlan ABI.

Important distinction:

- Generic General candidate generation uses estimate(features(plan), lengths) to retain one General candidate.
- Final MTP admission uses cost(MFeatures, Geometry, label, mode).
- Effective uses a different capacity builder and a nine-point Target set.
- These are separate search mechanisms and must be measured independently.

## 3. Oracle methodology

The P1 Oracle is deliberately an offline Host tool. It is not a production planner and does not change runtime behavior.

### 3.1 Frozen baseline replay

Reconstruct the exact B16/Q4 Geometry and call the existing production select_plan() implementation for V07, V08, V09 and V10. Compare:

- selected label;
- task count;
- predicted MTP cost;
- Host MtpPacked packing;
- production PackDevicePlan validation.

### 3.2 Effective Target Sweep

Keep the existing effective_capacity() algorithm unchanged. Evaluate every integer Target in:

[Geometry.lower, Geometry.upper]

For each feasible plan:

- calculate mf(plan, geometry, true);
- calculate the existing cost(..., Effective, 1);
- find the minimum max_tiles;
- retain candidates inside the same 105% load-quality envelope used by production;
- apply the exact production tie-break tuple: cost, task count, candidate count, max tiles, Target.

This is an offline oracle for the current Greedy capacity constructor. It is not a proof of globally optimal AIC assignment.

### 3.3 General candidate enumeration

Replicate the existing cap / percentage loops and retain every distinct feasible General plan that survives the production deduplication rules. Compare:

- the plan selected by estimate(features(plan), lengths);
- every retained General plan under the actual MTP cost() function and both cost modes.

This identifies ranking mismatches without changing the production generate() implementation.

## 4. Frozen V07–V10 baseline reproduction

A separate Python source-replica independently reproduced the current C++ MTP cost calculation for the four historical cases:

| Case | Expected selected label | Expected tasks | Historical model | Independent replay |
|---|---|---:|---:|---:|
| V07 | Split4 | 44 | 341.351974 | 341.351974 |
| V08 | Split8 | 46 | 239.018451 | 239.018451 |
| V09 | Fill | 48 | 667.948867 | 667.948867 |
| V10 | Split4 | 44 | 341.158228 | 341.158228 |

The source-replica matches the historical Planner model values to the displayed precision. This is a useful parity check, but it is not yet a compiled C++ test result.

The new source-coupled C++ harness is intended to repeat these checks directly against the included production implementation and validate each plan through pack_mtp() and PackDevicePlan(). Its CI execution is still pending; do not mark the C++ harness PASS until a run result is available.

## 5. Effective Target Sweep findings

### 5.1 Historical V07–V10

The exhaustive integer sweep found no lower-cost Effective Target than the current nine-point set for V07–V10.

This only establishes that the current nine points are sufficient for these four known cases. It does not establish general sufficiency.

### 5.2 Synthetic B16/Q56–64 with small causal gaps

A deterministic 100-case stress sample used:

- B=16;
- actual Query count 3 or 4 per request, total 56–64;
- K lengths 32K–128K;
- visible-length gaps sampled from 0, 128, 129 and 255 tokens;
- Target Sweep over every integer in the feasible interval.

Results:

| Metric | Result |
|---|---:|
| Cases | 100 |
| Sweep found a lower cost() than the nine-point set | 86 |
| Median model-cost improvement | 2.2865 |
| Minimum improvement among positive cases | 0.1068 |
| Maximum improvement | 18.1168 |
| Cases where final selected strategy changed | 0 |

These are synthetic Host cost-model results, not measured device microseconds. In this length range, the improvements did not cross the existing 5% / 5-us final admission Gate in the tested sample.

### 5.3 Synthetic B16/Q56–64, 64K–512K

A second 10-case stress sample used the same small causal-gap values but longer K lengths from 64K to 512K.

| Metric | Result |
|---|---:|
| Cases | 10 |
| Sweep found a lower cost() than the nine-point set | 10 |
| Median model-cost improvement | 3.4166 |
| Minimum improvement | 1.5467 |
| Maximum improvement | 14.4677 |
| Cases where the final selected strategy changed | 6 |

One reproducible counterexample is encoded in the C++ Oracle:

- K lengths in 128-token Tiles: [768,1536,3072,768,4096,768,1024,512,1024,1024,1024,3072,3072,4096,2048,3072]
- actual_q: [4,4,4,3,3,3,3,4,3,3,3,4,4,4,4,4], total 57
- per-request visible gaps: [128,255,0,0,255,255,0,255,129,129,128,128,255,128,129,255] tokens
- Geometry.lower=1935, Geometry.upper=4095
- current nine-point Effective Target: 1974; model cost 572.426538; 55 tasks; max visible load 1974
- exhaustive sweep Target: 1952; model cost 557.958821; 55 tasks; max visible load 1952
- current full Planner choice: General, model cost 562.126721
- swept Effective plan is lower than the current full Planner choice by about 4.1679 model units and passes the existing admission Gate.

The swept plan's physical row ranges were checked in the source-replica for contiguous full-row coverage and no row exceeded the eight-shard limit. The C++ harness additionally sends the candidate through production pack_mtp() and PackDevicePlan().

### 5.4 Reduced Target Band：当前最有希望的生产候选集

在完整整数 Sweep 之上，又验证了一个更小的候选集合：

- 保留当前九个 coarse Target；
- 额外枚举整数 Target：Geometry.lower 到 min(Geometry.upper, ceil(1.05 * Geometry.lower))；
- 对合并后的 Target 去重，再执行原有 effective_capacity() 和原有 105% load-quality envelope / Cost tie-break。

与全整数 Sweep 对照，当前 source-replica 已完成 224 组输入的逐计划比较：

| 输入矩阵 | Cases | 相同 Target | 相同 Plan | 相同 Cost |
|---|---:|---:|---:|---:|
| 短序列 / 小 causal gap | 100 | 100 | 100 | 100 |
| 短序列 / 大 visible gap | 100 | 100 | 100 | 100 |
| 长序列 64K–512K / 小 causal gap | 10 | 10 | 10 | 10 |
| 长序列 64K–512K / 大 visible gap | 10 | 10 | 10 | 10 |
| 历史 V07–V10 | 4 | 4 | 4 | 4 |
| **合计** | **224** | **224** | **224** | **224** |

候选数量对比（220 组随机合成输入，不含 V07–V10）：

- Reduced Band + coarse 候选数：中位数 35，最大 122。
- Full Sweep 可行候选数：中位数 421.5，最大 3406。
- Reduced 候选数 / Full Sweep 可行候选数：中位数约 7.28%，最大约 18.55%。

这说明当前最值得进入 Host Benchmark 的不是 9 点原方案，也不是 4K 点全量搜索，而是“lower 到 105% lower 的整数带 + 原有 coarse 点”。

重要限制：

1. 224/224 是当前合成输入和历史回放矩阵上的精确匹配，不是对所有输入的数学证明。
2. 这些比较是 Host cost-model / Plan 结果，不是设备耗时。
3. 需要补充真实生产分布的 holdout，并在 C++ source-coupled Oracle 中复核。
4. 不能因为候选数更少就直接合入生产；必须先测 Planner P50/P95/P99。

C++ Oracle 已增加对该 Reduced Band 的校验：在固定长序列反例中，要求其 Target、Plan 和 Cost 与 Full Sweep 完全一致，并分别通过生产 pack_mtp() 和 PackDevicePlan()。另外增加了一个 test-only streaming 实现：

- 每个 Target 只构造一个临时 Plan；
- 只保留按 max_tiles 分桶的轻量 Summary，不保存全部 Plan；
- 确定 105% load envelope 后，重新构造最终获胜 Plan；
- 与 vector-based Reduced Band 和 Full Sweep 比较 Target / Plan / Cost。

该测试路径还会对当前 mtp_plan() 与 test-only mtp_plan_reduced() 做 10 次 warmup + 100 次 Host P50/P95/P99 计时。计时值只代表执行测试的 CPU 环境，不自动代表 A5 Host 性能。C++ 执行结果仍待 CI / Host 实际运行确认。

### 5.5 Interpretation

The nine ratios are not mathematically sufficient to find the minimum of the current cost function. The target cost surface is discrete and non-monotonic because Target changes:

- task count;
- per-core load;
- per-row shard count;
- merge-row count;
- critical-path scan proxy.

The issue is not that a percentage ratio is inherently wrong. The issue is that the current coarse set can skip local integer minima that change the final Gate decision.

Do not put the full integer sweep into production. For long sequences, the sweep can evaluate thousands of Target values per invocation and is an offline oracle only.

## 6. General estimate / MTP cost ranking

The code-level mismatch is real:

- generate() retains one General plan by estimate(features(plan), lengths);
- select_plan() later evaluates that one plan using MTP cost().

A 10,000-case synthetic small-gap source-replica found 834 cases where the retained General plan had a higher MTP cost than another feasible General candidate; the largest observed gap was 4.511 model units.

However, this does not yet justify changing General candidate generation:

- In a 2,500-case shorter-sequence full-selection sample, General was never selected because the existing admission Gate retained Count.
- In a 1,500-case longer-sequence sample, General was selected in 1,039 cases; 21 cases had a General ranking mismatch, but none of the tested cases showed that another General candidate would change the final selected strategy.

Decision: keep General ranking mismatch as a verified algorithmic inconsistency, but prioritize Effective Target refinement first because its impact on final strategy selection was more directly observed.

## 7. Correct interpretation of mode

A previous discussion described mode too strongly as an invalid execution mode. The precise interpretation is:

- mode is a Host cost-accounting choice, not a device execution mode.
- mode=0 calls mf(..., clip=false) and accounts for the physical Task extent in per-core load.
- mode=1 calls mf(..., clip=true) and accounts for the visible-clipped work.
- Score Kernel always applies VisibleEnd() when executing a Task.
- The selected mode is not written into DevicePlan and does not change Kernel behavior.

Therefore, the existence of mode is not itself an ABI or execution bug. It represents two cost-model hypotheses. The remaining question is whether both hypotheses are calibrated and whether the conservative un-clipped estimate should remain a candidate. Do not remove the mode until this is measured.

## 8. Host cost and production implications

The full Target Sweep is an oracle, not a proposed production implementation.

For the largest current geometry, the integer range can span roughly four thousand Targets. Evaluating every Target can be much more expensive than the current nine-point search. The next optimization must reduce the candidate set while retaining most of the oracle's decision quality.

Candidate directions to test, in priority order:

1. Benchmark the Reduced Band: all integers from lower through min(upper, ceil(1.05 * lower)), plus the existing coarse targets.
2. Record candidate count, attempted / feasible Target count, and Host wall time.
3. Compare the Reduced Band against Full Sweep on a fixed train / holdout matrix and real replay distributions.
4. Only if the Reduced Band misses a holdout case, add exact quotient breakpoints derived from visible row lengths divided by shard counts 1..8.
5. Keep a small neighborhood around the best coarse Target as a fallback comparison, not as the primary candidate generator.

The reduced search is accepted only if it preserves the full-sweep selected plan or stays within a declared cost-model tolerance, while keeping Host Planner P50/P95 within budget.

## 9. Current repository artifacts

- tests/operators/lifetch/experiments/nextgen_planner_p1_oracle.cpp：source-coupled Oracle、Full Sweep、Reduced Band、streaming Plan summary、Host benchmark。
- tests/operators/lifetch/experiments/run_nextgen_planner_p1_oracle.sh：C++17 Host build / run / SHA256 evidence。
- .github/workflows/nextgen-dynamic-planner-p1.yml：独立 Host Oracle workflow。

These files are test / workflow artifacts only. No production source file has been changed.

## 10. C++ Host Oracle CI status

The first PR-triggered compile reached g++ and found one test-harness signedness warning under -Werror: uint32_t MtpPacked.label was compared directly with int Choice.label. This was fixed with an explicit uint32_t cast in commit b308d12fd0aa63cb95eab159eb0fa46ab9725c4c.

The corrected source-coupled Host Oracle then passed:

- Workflow run: 46828772002
- PR: https://github.com/zxdgongjue-spec/KVIP/pull/2
- CI commit: 3fa4dcca5723f7a74e65994c38163f394860c657
- Compiler: GCC 13.3.0
- OS: Ubuntu 24.04
- Diff check: PASS
- Shell syntax: PASS
- C++17 build with -Wall -Wextra -Werror: PASS
- V07–V10 baseline parity: PASS
- Full Sweep / vector Reduced Band / streaming Reduced Band parity: PASS
- MtpPacked / production PackDevicePlan validation: PASS
- General candidate ranking counterexample: PASS
- Host benchmark: PASS

Important exact output from the run:

- V07: label=2, tasks=44, model=341.351974
- V08: label=3, tasks=46, model=239.018451
- V09: label=4, tasks=48, model=667.948867
- V10: label=2, tasks=44, model=341.158228
- Target Sweep counterexample: lower=1935, upper=4095; coarse Target=1974; full/reduced Target=1952; 102 feasible Reduced Band candidates vs 2159 feasible Full Sweep candidates.
- General ranking: 4 feasible candidates; current estimate-selected target=608/cap=8; MTP-cost best target=669/cap=2; model-cost gap=4.510996.

### Host timing warning: full Reduced Band is not production-ready

The first 100-sample Host benchmark on the generic Ubuntu CI runner showed that scanning all integer Targets in the lower+5% band is too expensive. The later feature-only evaluator reduces some overhead, but does not make the full band suitable for production.

Run #44 (GCC 13.3 / Ubuntu 24.04) compared four paths:

| Metric | Current mtp_plan | Plan-per-Target Band | Feature-only Full Band | Quarter-percent Grid |
|---|---:|---:|---:|---:|
| P50 | 61.867 us | 333.369 us | 300.589 us | 114.196 us |
| P95 | 71.277 us | 343.508 us | 311.424 us | 122.217 us |
| P99 | 79.410 us | 347.437 us | 313.848 us | 125.924 us |

The full feature-only band remains about 4.86x slower than the current Planner at P50. The quarter-percent grid is about 1.84x slower at P50 and is a substantially better candidate for A5 Host measurement.

### Quarter-percent Target Grid：当前优先验证的折中方案

The grid evaluates:

- quarter-percent steps from 100% through 105% of Geometry.lower;
- the existing coarse ratios outside that band;
- deduplicated integer Targets;
- the same feature-only evaluator, 105% load-quality envelope and production Cost tie-break.

For the fixed long-sequence counterexample:

- Full Sweep winner: Target=1952, cost=557.958821.
- Quarter-percent Grid winner: Target=1955, cost=558.474382.
- Model-cost regret: about 0.51556.
- Final selected strategy remains Effective, rather than the current Planner's General.
- Grid evaluates 26 feasible candidates, versus 2,159 feasible Full Sweep candidates.

A separate Python source-replica compared the quarter-percent grid with Full Sweep over 220 synthetic cases:

| Input matrix | Cases | Same final strategy as Full Sweep |
|---|---:|---:|
| Short sequence / small causal gap | 100 | 100 |
| Short sequence / broad visible gap | 100 | 100 |
| Long sequence 64K–512K / small causal gap | 10 | 10 |
| Long sequence 64K–512K / broad visible gap | 10 | 10 |
| **Total** | **220** | **220** |

The maximum observed final Planner model-cost regret was 0.6874 in this matrix. The 0.5% grid is a faster alternative with 17 candidates, but its maximum observed regret was 2.7035. The quarter-percent grid is therefore the current preferred Host-validation candidate.

These are synthetic source-replica results, not a proof over all production inputs and not device latency measurements. The generic CI CPU timing is diagnostic only; the A5 server CPU must be measured before deciding whether the extra Host cost is acceptable.

### Feature-only evaluator parity

The new feature-only Effective Capacity evaluator avoids constructing a full Plan for every Target. It reproduces the greedy assignment state and MFeatures directly, then rebuilds the winning Plan once through the production effective_capacity() implementation.

The C++ Oracle compares all MFeatures fields against production mf() for 104 candidate Targets in the fixed counterexample, including the integer band and coarse points outside it. All comparisons pass. The final candidate is also rebuilt and validated through production pack_mtp() and PackDevicePlan().

### Half-percent Grid：C++ source-coupled Host Oracle（2026-12-02）

The C++ Oracle now includes a test-only half-percent Target Grid:

- Evaluate 100.0% through 105.0% of Geometry.lower in 0.5-percentage-point increments.
- Retain the legacy coarse Target ratios outside the refined band.
- Deduplicate integer Targets and use the same feature-only evaluator, 105% load envelope and production Cost tie-break.
- Rebuild the selected Plan through the production effective_capacity() path, then validate MtpPacked and DevicePlan.

PR-triggered CI evidence:

- Commit: `75b1f19cf609962ef33ca3779e102fcc6e9d02f7`
- Workflow run: `46831376918` (run #52)
- GCC 13.3.0 / Ubuntu 24.04
- C++17 build with `-Wall -Wextra -Werror`: PASS
- V07–V10 baseline parity: PASS
- Half-grid feature-evaluator parity is included in the 104-target MFeatures comparison: PASS
- Half-grid MtpPacked / DevicePlan validation: PASS
- Full Host Oracle: PASS

For the fixed long-sequence Target Sweep counterexample:

| Metric | Full Sweep | Quarter-percent Grid | Half-percent Grid |
|---|---:|---:|---:|
| Selected Target | 1952 | 1955 | 1955 |
| Model Cost | 557.958821 | 558.474382 | 558.474382 |
| Model-cost regret | 0 | 0.515560 | 0.515560 |
| Feasible candidates | 2159 | 26 | 16 |

Both grids select Effective and produce the same selected Target / model cost for this counterexample. This is one fixed case only; it does not replace the 220-case source-replica result or establish holdout-wide equivalence.

The same CI run reported the following 100-sample Host timings (10 warmups; generic Ubuntu runner):

| Strategy | P50 (us) | P95 (us) | P99 (us) |
|---|---:|---:|---:|
| Current nine-point Planner | 62.813 | 69.433 | 75.141 |
| Half-percent Grid | 82.412 | 90.474 | 95.121 |
| Quarter-percent Grid | 106.318 | 114.430 | 132.927 |
| Feature-only Full Band | 292.823 | 305.643 | 320.595 |
| Plan-per-Target Full Band | 355.126 | 364.910 | 370.339 |

On this runner, Half-percent Grid is about 1.31x the current Planner P50, compared with 1.69x for Quarter-percent Grid. These timings are diagnostic only: they are from a generic CI CPU, use a fixed sequential benchmark order, and are not A5 Host measurements. A paired/interleaved benchmark on the A5 server CPU is still required.

No production Planner source has been changed. No A5 NPU testing has been performed.

### 12-case C++ source-coupled holdout matrix（2026-12-02）

The Oracle was extended with 12 deterministic B16 MTP shapes. The matrix includes:

- Q2 requests with an empty second Query Group, plus Q3 / Q4 combinations;
- total valid Query counts from 56 through 63;
- short boundaries (17 / 19 Tiles), uniform lengths, long/short mixtures, one-long / two-long / four-long / eight-long patterns, and deterministic seeded varied lengths;
- visible gaps sampled from 0, 1, 127, 128, 129, 255 and 256 tokens, subject to the production minimum-visible-length contract.

For every case, the C++ harness compares the final Planner selection from the integer Full Sweep against the quarter-percent and half-percent grids. It also:

- checks the feature-only evaluator against production `effective_capacity()` + `mf()` for every deduplicated grid Target;
- validates the Full Sweep, quarter-grid and half-grid selected Plans through production `pack_mtp()` and `PackDevicePlan()`;
- records strategy agreement and absolute model-cost delta.

PR-triggered CI evidence:

- Commit: `44881d3eb4ff9c591e92c7407adf239ce7d9e4b8`
- Workflow run: `46831767682`
- GCC 13.3.0 / Ubuntu 24.04
- C++17 `-Wall -Wextra -Werror`: PASS
- 12 / 12 quarter-grid cases selected the same final strategy as Full Sweep.
- 12 / 12 half-grid cases selected the same final strategy as Full Sweep.
- Feature-only MFeatures parity: 271 candidate Targets passed.
- Full Sweep / quarter-grid / half-grid DevicePlan validation: PASS.
- Overall Host Oracle: PASS.

| Holdout metric | Quarter-percent Grid | Half-percent Grid |
|---|---:|---:|
| Same final strategy as Full Sweep | 12 / 12 | 12 / 12 |
| Maximum absolute final Planner model-cost delta | 2.124864 | 2.296794 |
| Candidate density on the fixed long-sequence counterexample | 26 feasible | 16 feasible |

The 12-case matrix supports the grid strategies on the tested shapes, including Q2 empty-group cases. It is not a proof over all B16 geometries, and the model-cost delta is not a measured device-time delta.

The same CI run reported these Host timings (100 samples, 10 warmups; generic Ubuntu runner):

| Strategy | P50 (us) | P95 (us) | P99 (us) |
|---|---:|---:|---:|
| Current nine-point Planner | 48.063 | 48.542 | 56.595 |
| Half-percent Grid | 63.335 | 68.963 | 70.736 |
| Quarter-percent Grid | 81.653 | 87.171 | 87.672 |
| Feature-only Full Band | 225.489 | 238.138 | 257.457 |
| Plan-per-Target Full Band | 265.480 | 272.981 | 280.051 |

On this runner, Half-percent Grid is about 1.32x the current Planner P50; Quarter-percent Grid is about 1.70x. These are diagnostic generic-CI CPU timings, not A5 Host results. The fixed sequential benchmark order also means a paired/interleaved A5 measurement is still required.

### Interleaved Host Benchmark：消除固定执行顺序偏差（2026-12-02）

The initial Host benchmark measured each strategy in a separate block. That fixed order could bias results through CPU frequency / system-load drift. The harness now measures all five variants round-robin, rotating the first variant on each sample round:

- Current nine-point Planner
- Plan-per-Target Full Band
- Feature-only Full Band
- Quarter-percent Grid
- Half-percent Grid

The warmup and measurement order are interleaved; each variant receives 10 warmups and 100 measured samples. The timing scope remains the full Host `mtp_plan`-equivalent call, including Geometry, search and MtpPacked construction.

PR-triggered CI evidence:

- Commit: `2d027b1be1c70c979893a2f1cd38266c0ee9a019`
- Workflow run: `46832074598`
- GCC 13.3.0 / Ubuntu 24.04
- C++17 `-Wall -Wextra -Werror`: PASS
- V07–V10 baseline parity and 12-case holdout matrix: PASS
- `benchmark=interleaved_rotating_order`: PASS

| Strategy | P50 (us) | P95 (us) | P99 (us) |
|---|---:|---:|---:|
| Current nine-point Planner | 98.418 | 106.363 | 130.416 |
| Half-percent Grid | 126.296 | 139.438 | 173.995 |
| Quarter-percent Grid | 161.869 | 174.687 | 228.496 |
| Feature-only Full Band | 385.589 | 407.927 | 424.543 |
| Plan-per-Target Full Band | 448.347 | 474.574 | 484.894 |

Relative to Current, Half-percent Grid measured 1.283x / 1.311x / 1.334x at P50 / P95 / P99; Quarter-percent Grid measured 1.645x / 1.642x / 1.752x. Half-percent Grid was about 22% faster than Quarter-percent Grid at P50 on this run.

The absolute values vary substantially across generic CI runs, while the relative ordering is consistent. These are still generic Ubuntu runner timings, not A5 Host results. The A5 CPU benchmark is now ready to use the same interleaved method; no NPU is allocated or launched by this Host-only runner.

No production source has been changed. No A5 NPU testing has been performed.

## 11. Next steps

1. Expand the C++ source-coupled matrix from 12 to 50–100 deterministic seeded shapes and add replay-derived holdout inputs; retain Q2/empty-group, long/short and visible-gap boundary coverage.
2. Compare quarter-percent and half-percent grids against Full Sweep on the expanded holdout; preserve exact selected-strategy agreement where possible and report bounded model-cost delta separately.
3. Run the new interleaved Host-only benchmark on the A5 server CPU, without allocating or launching an NPU workload; repeat at least three times and compare P50/P95/P99 ratios.
4. If A5 Host overhead is acceptable, run paired A5 Eager / Graph Replay for V07–V10 plus the new long-sequence counterexample.
5. Compare actual Score / Local / Global Kernel savings against added Host Planner time; reject any case where net Forward benefit is negative.
6. Only then prepare a single-variable production patch in mtp_planner.cpp and coordinate with the Prefetch workstream.

No A5 NPU test has been run in this P1 stage. No production behavior change is approved by this report.
