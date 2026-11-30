# LIFetch 统一测试

唯一入口：`test_lifetch.py`。URMA、UBmem 共用 `check`、`bench`、`diagnose`，
通过 `--transport` 选择。调用仓库正式算子，不保留历史优化版本选择开关。
完整接口及日志字段见[测试设计](../../../docs/performance/lifetch-tests.md)。

## 代码结构

```text
lifetch/
  test_lifetch.py
  README.md
  support/
    workloads.py       # 配置、合成负载、真实输入及转换、轮间前态
    execution.py       # 初始化、共享资源、正式算子执行、进程管理
    correctness.py     # 数值参考、状态约束、固定检查用例
    performance.py     # 图计时、串行/融合配对、Fetch-only
    diagnostics.py     # 算法统计、阶段/逐核打点、带宽、失败现场
    reporting.py       # JSON、CSV、终端表格
```

## 准备

在 KVIP 根目录运行，使用已构建的 KVIP/KVAF 和已启动的对应 CPU service：

```bash
source /usr/local/Ascend/cann/set_env.sh
source scripts/env.sh
```

默认 `--device 0 --kvaf-root third_party/KVAF`；其他安装或设备显式指定。
URMA 和 UBmem 命令相同，但 KVAF 目录及服务必须与所选 transport 对应。

## check：正确性

```bash
python tests/operators/lifetch/test_lifetch.py check \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 --timeout-seconds 600
```

默认覆盖初始化、BS1/2/4/8/16、全命中/全 miss、预算为零、跨 Q 重复/空补拉、
冷启动、冲突、LRU 候选外兜底、padding、连续多轮和非法参数。
`--suite basic --cases basic_bs1` 可筛选；`--suite contract` 不需要 NPU。
冲突/兜底/padding 的实际覆盖证据写入 `coverage.json`，不以普通用例 PASS 代替触发证据。

## bench：配对性能

```bash
python tests/operators/lifetch/test_lifetch.py bench \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 \
  --batches 1,2,4,8,16 --miss-percent 3,5,10,15 \
  --warmup 4 --iterations 50 --timeout-seconds 3600
```

同一输入对比原生串行 LI/LIDU/Get 与正式融合完整图。终端只展示最终表格，
按命令的 miss、BS 顺序排列；保存 mean/p50/p99、原始样本、正确性和实际读取量。
默认合成器为内置标量参数的 `compact_builtin_v1`，无需 trace 或外部参数文件。
目标 miss 调整 hot residency；实际逐 Q miss 写入报告。check 仍使用可精确控制分支的固定 fixture。

一个 worker 共用最大 BS 的 DDR、runtime 和 HBM 参考 KV；DDR Put 一次，后续 case 不重复 Put。
构建使用运行时 shape 缓存，不按 BS/miss 编译。每组独立恢复 Index/hot/LRU，恢复及校验在计时外。
bench 不运行诊断打点或 check 的边界专项；资源准备、复用次数及墙钟成本保存在结果目录。

## diagnose：算法与时间拆解

```bash
python tests/operators/lifetch/test_lifetch.py diagnose \
  --transport urma --device 4 \
  --kvaf-root /vllm-workspace/vllm-ascend/third_party/KVAF \
  --kvaf-server 127.0.0.1:28885 \
  --batches 4 --miss-percent 10 --level 3 --iterations 3 --timeout-seconds 600
```

各等级均按“算法/KV 统计”和“时间拆解”组织：

- level 1：总需求、miss、预取/补拉/unused、读取字节、完整图及阶段时间、区间有效带宽。
- level 2：逐请求/逐 Q/逐窗口数量、活动核、Fetch 分组计数与时间。
- level 3：逐核时间线、内部步骤和等待、LI 分类细节、可用的 Fetch-only 配对。

`--stages li,resolve,update,fetch` 筛选展示，不跳过执行依赖。性能图与打点图分开采样。
URMA 合成负载支持 Fetch-only；UBmem 和真实回放仍使用完整图诊断。
`all` 执行默认 check 后，用同一次配对测试生成 bench 和 level 1 诊断，不另跑 report。

## 真实回放与旧 trace 转换

已有 schema-4 `dp*/series.json` 可直接连续回放，必须包含真实 Q、Index keys/scales、weights、query scale：

```bash
python tests/operators/lifetch/test_lifetch.py bench --input real \
  --trace-root /path/to/trace --group 10 --round-range 1:16 \
  --transport urma --device 4 --kvaf-server 127.0.0.1:28885
```

串行与融合从相同初态各自演进；完整序列重复时才恢复初态。
Q/Index 来自采集，KV 使用可校验的身份数据；此项验证算子回放，不是模型服务 TPOT。
形状从 trace 读取，不再传 synthetic 的 BS/history/miss 参数。

历史 `pid*-sample*.pt` 或之前转换出的 analysis bundle 使用同一入口转换，仅需 CPU、NumPy、PyTorch：

```bash
python tests/operators/lifetch/test_lifetch.py convert-trace \
  /vllm-workspace/vllm-ascend/experiments/kvaf/results/lifetch-inputs-dp2-bs4 \
  --output /tmp/lifetch-real-replay
```

这替代了原 `convert_trace.py` 加 `convert_replay.py` 两步命令。
输出 `capture-00000` 等独立快照和 `conversion.json`；终端显示各快照的 BS、group 和校验结果。
旧采集不能证明跨轮稳定请求身份，因此每个快照独立运行，`--round-range 1:1`，group 取转换输出：

```bash
python tests/operators/lifetch/test_lifetch.py bench --input real \
  --trace-root /tmp/lifetch-real-replay/capture-00000 --group 10 --round-range 1:1 \
  --transport urma --device 4 --kvaf-server 127.0.0.1:28885
```

每次运行结果由唯一目录保存，失败也保留已完成 case。

## Fixed score and last-window Q1 on A5

`run_fixed_q4_combo_a5.sh` compares four fused routes in the same bridge, built
from an experimental branch of `perf/lifetch-fixed-q4-bs1-32` at `af52a02b`.
The four routes independently enable fixed history sharding and four single-Q
workers for the final Cold window. Extra physical score producers publish their
existing readiness and retire. The original logical AIV lanes perform the Q1
work after score retirement. The original window owner joins the query headers
and keeps responsibility for cross-Q deduplication and WQE submission.

The default is BS1/W2 and BS4/W4 at miss 5% and 15%, with Q4, 128K history, 16K
resident, and prefetch caps of 512 per request and 128 per window. The runner
requests W4 in every arm. BS1 clamps to W2 and retains the 128-entry window cap.
The two knobs leave the earlier windows, thresholds, rank selection and
Terminal policy intact. BS2/W4 and BS8/W4 can be selected using `--batch`.
Miss 10% and 20% are also supported. `--batch` and `--miss-percent` are repeatable.

Prepare the existing KVAF checkout pinned at
`813f1750a50b7e6c92d5f5397f2fbc05befef6da` on the host and build it with the
container's CANN toolchain. The comparison uses synthetic fused-only URMA
replay and validates Top2048, KV, Index and Get receipts. The runner uses the
configured KVAF service, or starts a temporary CPU service when its loopback
endpoint is free.

```bash
bash tests/operators/lifetch/run_fixed_q4_combo_a5.sh --dry-run
export KVIP_KVAF_ROOT=/path/to/KVAF-unified-813f1750
export KVIP_A5_DEVICE=0
bash tests/operators/lifetch/run_fixed_q4_combo_a5.sh \
  --batch 1 --miss-percent 5 --warmup 1 --iterations 2
bash tests/operators/lifetch/run_fixed_q4_combo_a5.sh --warmup 2 --iterations 5
```

The printed output directory contains the manifest, raw profiler traces,
`arms.csv` with Graph Event, kernel stage times and Get counts, and
`comparison.csv` with marginal and combined savings. Positive savings indicate
less time. `q1_savings_on_fixed_us` measures the Q1 increment after fixed Score,
and `interaction_savings_us` subtracts the Q1 saving measured with P2 Score
from that increment. Check each row's Get-match field before using raw timing
to infer work saved.

### BS4 Cold width and Service backpressure

`run_fixed_q4_combo_a5.sh --pressure` uses MR40 fixed Score plus last-window Q1
as the reference. BS4/W4 is fixed. Hot continues to launch 32 MIX groups. Cold
uses 32 groups (P8) or 16 groups (P4). Each width is measured with or without
deferred result-bank credit.

Deferred credit applies to the first three tiles of W2/W3 on the group whose
AIV owned W1/W2 Service. It can issue the next K/Q loads and MMAD into AIC-local
storage sooner. Both AIV credits are still required before the first Fixpipe
write to the result bank. The bank count, score progress, rotating Service
order, W3 Q1 ownership and prefetch budgets are preserved.

The default runs four checked Graph Event arms at each of miss 5% and 15%.
Once all eight pass, it captures one checked, warmed eager msprof invocation
per arm at miss 15% for the P8 control and the P8 deferred-credit route. The
same Cold width makes this pair useful for analyzing credit placement. The
regular matched rate can be selected with `--msprof-miss`. Use `--skip-msprof`
for timing only or repeat `--miss-percent` to restrict the run.

Open `msprof_pair/comparison_trace.json` in Perfetto for the four labeled
kernel stages. `msprof_pair/comparison.csv` contains their durations and
`msprof_pair/comparison.json` records trace attribution and Get-count matching.
Use the per-arm raw CANN exports and `msprof/window_cycles.json` for further
inspection. If the CANN export lacks identifiable tasks, the runner retains
the original trace and reports the attribution error. Use the main
`comparison.csv` for Graph Event latency and per-request Get comparability.


### Matched Cold-window Q matrix

Inside the A5 container, use the same built KVAF checkout described above and
select the visible logical device. This comparison defaults to miss 10% with
14 arms across BS1/2/4/8/16. Its serial Q4, last Cold window Q1, and all Cold
windows Q1 arms keep Score geometry and prefetch fixed within each batch.
BS1 has a single Cold window, so it runs two distinct arms. Resident W0 keeps
its original policy for every arm.

```bash
runner=tests/operators/lifetch/run_fixed_q4_combo_a5.sh
bash "$runner" --window-q-matrix --dry-run
bash "$runner" --window-q-matrix --warmup 2 --iterations 5
bash "$runner" --window-q-matrix --trace-only --batch 4 --batch 16 --warmup 1
```

Repeat `--batch` or `--miss-percent` to select the test cells. Unmarked timings
save per-arm Graph Event KV ready, stage times, and Get counts in `arms.csv`.
The `comparison.csv` reports last-window versus serial and all Cold versus
last-window with per-request Get-count agreement. Trace-only mode saves a
separate checked replay per arm and the aligned per-cell
`staged_matrix/bs<B>/miss<M>/comparison_q1_trace.json`. Use its individual
`lifetch_msprof_trace.json` exports to inspect the original device tasks.

### BS4 next-window Score reassignment

`--score-reassign` compares `fixed_q1` against `score_reassign_q1` at BS4,
Q4, W4, 128K history and miss 10% by default. Both arms launch 32 MIX
groups and use four independent Q workers only in W3. The candidate moves
next-window Score off the two MIX groups whose AIVs own the previous Cold
window's Service. Its active Cold Score groups are 32/30/30 across W1–W3.
The rotating WQE owners and prefetch budget are the same for both arms.

```bash
runner=tests/operators/lifetch/run_fixed_q4_combo_a5.sh
bash "$runner" --score-reassign --dry-run
bash "$runner" --score-reassign --warmup 2 --iterations 5
bash "$runner" --score-reassign --trace-only --warmup 1
```

The timing comparison includes KV ready, all four kernel stages and actual
prefetch/final Get counts. Trace mode checks the prior Service owner groups
against the following window's Score lanes, preserves both full timelines,
and saves `staged_matrix/bs4/miss10/comparison_score_reassign_trace.json`.

On the a5-12 host, `run_score_reassign_a5_12_host.sh` fetches the current
MR44 head, imports a Git bundle into `kvaf_vllm_ascend`, and runs the timing
and trace comparison in that container. Set `KVIP_A5_PHYSICAL_NPU` to the
selected physical NPU (the launcher defaults to 2) and use
`KVIP_A5_CONTAINER` to override the container name. The container entry point
`run_score_reassign_a5_12.sh` resolves the physical NPU with ACL. The host
entry also accepts `--dry-run`, `--timing-only`, and `--trace-only`.

### BS8 and BS16 last-window query granularity

`--last-window-q-granularity` runs six arms at Q4, 128K history, 16K
resident, W4 and miss 10%. Within each batch all arms use the same fixture,
threshold, 32 Hot and Cold MIX groups, and prefetch limits of 512 tokens per
request, 128 per window and rank start 1024. BS8 uses Fixed P4 and BS16 uses
native P2. The three W3 Top2048 layouts are one AIV for Q0–Q3, two AIVs for
Q0/Q1 and Q2/Q3, and four AIVs for one Q each. One owner per request still
deduplicates candidates across Q and submits WQE.

```bash
runner=tests/operators/lifetch/run_fixed_q4_combo_a5.sh
bash "$runner" --last-window-q-granularity --dry-run
bash "$runner" --last-window-q-granularity --warmup 2 --iterations 5
bash "$runner" --last-window-q-granularity --trace-only --warmup 1
```

Read `comparison.csv` for unmarked KV ready, kernel-stage means and Get
counts, including per-request count equivalence. Under
`staged_matrix/bs{8,16}/miss10/`, `last_window_q.csv` gives W3 Top2048, join
and WQE submission envelopes across AIVs, the longest single AIV envelope,
marked Terminal time and unmarked single-call KV ready. Empty scope cells
indicate absent work, such as a join for serial Q4 or WQE when W3 submits
no prefetch. The scopes can overlap. Open
`comparison_last_window_q_granularity_trace.json` for the aligned
source scopes or each arm's `lifetch_msprof_trace.json` for device timing.

### BS8 and BS16 last-window Q3 remap

`--last-window-q3-remap` compares the fastest measured baseline, original
four-way Q1, and Q3 remap. BS8 uses Fixed P4 with Q2+Q2 as the baseline.
The remap places Q3 on the second physical Score shard of the existing
Q1 lane, which has no rotating Service. BS16 uses native P2 with serial Q4
as the baseline. The remap runs Q1 followed by Q3 on the same early helper
because the original four-way layout already assigns all 64 AIVs. Both
remaps remove the old W2 owner's W3 Q3 assignment. Score tiling, resident
threshold, prefetch budget, and the W3 WQE owner stay fixed.

```bash
runner=tests/operators/lifetch/run_fixed_q4_combo_a5.sh
bash "$runner" --last-window-q3-remap --dry-run
bash "$runner" --last-window-q3-remap --warmup 2 --iterations 5
bash "$runner" --last-window-q3-remap --trace-only --warmup 1
```

The timing run writes `comparison.csv` with KV ready savings relative to
both controls and the actual Get counts. The trace run writes
`staged_matrix/bs{8,16}/miss10/last_window_q.csv` with phase envelopes and
`last_window_q_requests.csv` with per-request Q3 placement, Score
completion, snapshot wait, latest Q worker, join and WQE timestamps. Source
times are relative to the Cold kernel start. The phase envelopes can
overlap. Use `comparison_last_window_q3_remap_trace.json` for the aligned
timeline. An empty timestamp means its source scope was absent.

### BS8 and BS16 dynamic TopK in the last window

`--last-window-q-dynamic` compares the fastest baseline, the static Q3
remap, and dynamic Q1–Q3 dispatch in W3. BS8 keeps Fixed P4 and uses Q2+Q2
as the baseline. BS16 keeps native P2 and uses serial Q4 as the baseline.
Each two-request group has one dispatcher. Helpers advertise availability
after finishing their local Score work, and the dispatcher assigns jobs
from requests with a published snapshot. The original owner still
computes Q0, joins the result receipts, and submits WQE. All arms use the
same Score tiling, resident thresholds and prefetch budgets.

```bash
runner=tests/operators/lifetch/run_fixed_q4_combo_a5.sh
bash "$runner" --last-window-q-dynamic --dry-run
bash "$runner" --last-window-q-dynamic --warmup 2 --iterations 5
bash "$runner" --last-window-q-dynamic --trace-only --warmup 1
```

The timing run writes `comparison.csv`. Positive `dynamic_vs_best_savings_us`
and `dynamic_vs_remap_savings_us` indicate lower KV ready latency. The
trace run writes `staged_matrix/bs{8,16}/miss10/last_window_q.csv` with the
latest Q writeback, join, WQE and Service times plus dispatch and join
scope envelopes. `last_window_q_requests.csv` also identifies the query
and core of the last writeback and the number of observed TopK worker AIVs
per request. Serial Q4 uses the row-level state flush for its writeback
timestamp. These timestamps use the source clock relative to Cold start.
Open `comparison_last_window_q_dynamic_trace.json` for the three-way trace.

### Complete staged pressure trace

In the same A5 container and with the same KVAF checkout, capture just the
baseline and deferred-credit arms at BS4, miss 15%:

```bash
bash tests/operators/lifetch/run_fixed_q4_combo_a5.sh --pressure --trace-only --msprof-miss 15 --warmup 1
```

Both arms keep 32 Hot and 32 Cold MIX groups, Q4, W4, 128K history and the
original prefetch thresholds and budget. The runner validates each replay's
Top2048, KV, Index and Get receipts as well as actual source scope coverage.
It builds the recorder variant independently of the performance binary and
attaches the capture buffer only for a separate scoped eager replay.

Under the printed `Run output`, open `msprof_pair/comparison_trace.json`
for the aligned, full per-core business traces. Each arm also contains
`baseline_stage_trace.bin`, `baseline_stage_trace.json`,
`baseline_stage_report.json`, `lifetch_business_trace.json`,
`lifetch_msprof_trace.json` and `lifetch_handoff_report.json`.
The CANN timeline preserves the original device tasks and runtime tracks.
The source timeline records sampled instruction-issue and existing
synchronization scopes. It uses an independently calibrated device clock.
Use the unmarked performance matrix for end-to-end latency. The old
kernel-only comparison is available in `kernel_comparison_trace.json`.

#### Independent Q1 and Cold split comparisons

Capture Q4/128K with the same resident threshold and prefetch policy. The Q1
suite defaults to batch 1, 2, 4, 8 and 16. Use repeatable `--batch` to select
a smaller run:

```bash
bash tests/operators/lifetch/run_fixed_q4_combo_a5.sh --pressure --staged-suite q1 --msprof-miss 15 --warmup 1
```

Within each batch, Hot and Cold Score launches stay fixed at P8 for BS1/2/4,
P4 for BS8, and native P2 for BS16. Compare serial Q4, last-window Q1, every
Cold window Q1, and Q1 in all windows including W0. BS1 has just W0 and W1,
so the last-window arm also covers every Cold window. In the all-window arm
W0 parallelizes candidate preparation and publication using the resident
ranking. The original owner still deduplicates and submits prefetch.

`--staged-suite baseline` captures the standalone native P2/Q4 route for the
selected batch sizes. The previous `--staged-suite cold` stays a BS4 P2/P4/P8
experiment with 32 Hot MIX groups and fixed W3 Q1. `--staged-suite all`
combines Q1, native baselines, and the Cold split comparison when BS4 is
selected. Deferred AIC credit is off in these suites.

For multiple batches, output under `staged_matrix/bs<B>/` includes each arm's
`lifetch_business_trace.json`, `lifetch_msprof_trace.json`, and
`lifetch_handoff_report.json`, plus `comparison_q1_trace.json` and
`comparison.json`. A single batch writes these directly under
`staged_matrix/`. The comparison reports per-request window prefetch and
per-Q final Get counts. Marked traces are diagnostic replays.

### MR44 Cold scheduling versus pinned MR41

Run below **inside the existing A5 container** with both source checkouts in
the shared directory. The selected container-visible device and KVAF port
must be available. Use the environment from the built KVAF checkout.

```bash
base=/home/w00568585/vLLM-DSA
repo="$base/third_party/KVIP-mr44"
export KVIP_MR41_ROOT="$base/third_party/KVIP-mr41-ce3968d4"
export KVIP_KVAF_ROOT="$base/third_party/KVAF-unified-813f1750"
export KVIP_A5_DEVICE=0
export KVIP_AB_OUTPUT="$base/results/lifetch-mr44-score-matrix"
runner="$repo/tests/operators/lifetch/run_mr44_score_matrix_a5.sh"

bash "$runner" --dry-run
bash "$runner" --warmup 2 --iterations 5
bash "$runner" --trace-only
```

Repeat `--batch` for a subset. The full experiment uses five BS cells
(1, 2, 4, 8, 16), two arms per cell and one synthetic fixture per cell.
Both arms use Q4, H131072, resident 16384, miss 10%, seed 43, the MR41
prefetch geometry (1024 budget, 256 per window, rank 1024). Four windows
are requested in both arms and BS1 follows the existing W2 clamp. The MR41
baseline uses the production defaults in `ce3968d4`: final-window Q1 for
BS1/2/4/8, expanded Cold width for BS1, and native windows for BS16. The
candidate uses last-window Q1 for each tested batch. The runner loads
the pinned clean MR41 operator Python and builds its device C++ from that
same checkout. Both arms use the same benchmark harness.
The manifest, input hashes, and library hashes identify the actual sources.

The candidate preserves Hot width and uses Cold P16 on BS1/2. BS4/8/16 use
32 Cold MIX launches with per-window active groups of 32/30/30, 32/28/28,
and 32/24/24. The table in `comparison.csv` reports KV ready Graph Event
means, four kernel-profiler stage means, and early and final Get counts.
The checker records per-request count matching instead of rejecting a
scheduling change solely because it changes the early/final split.

Trace capture writes `bs*/miss10/trace_comparison.json`, raw CANN timelines,
and annotated `lifetch_msprof_trace.json` where named device stages are
available. The candidate additionally emits `lifetch_business_trace.json`
and verifies actual per-window Score groups. MR41 uses its unmodified
binary in a single scoped ACL msprof forward and has the native task trace
without MR44 source markers. Each checked trace records the prefetch
admission token identities by request and window separately from Get
counters.

### MR44 BS4 kernel handoff diagnosis

On the A5 host, use `run_mr44_launch_detail_a5_host.sh <full-commit>` to
sync a published MR44 commit into the shared KVIP checkout. Inside the
existing A5 container, run the following against the same checkout.

```bash
base=/home/w00568585/vLLM-DSA
export KVIP_A5_DEVICE=0
export KVIP_KVAF_SERVER=127.0.0.1:28987
runner="$base/third_party/KVIP-mr44/tests/operators/lifetch/run_mr44_launch_detail_a5.sh"
bash "$runner" --dry-run
bash "$runner"
```

The default case uses `score_reassign_q1` at BS4, Q4, H131072, resident
16384, W4 and miss 10%. To match the earlier MR42 fixture, it uses the
512 per-request prefetch budget, 128 per-window cap and rank start 1024.
`--arm fixed_q1` selects the in-tree control with the same fixture.
The capture uses the existing built KVAF. It builds the diagnostic bridge
once in a dedicated output worktree.

Read `handoff_summary.txt` for the marked eager, unmarked eager and
unmarked Graph device intervals, the separate Graph Event timings and
the early/final Get counts. In `eager_marked/`, open
`lifetch_msprof_trace.json` for device intervals and
`lifetch_business_trace.json` for in-kernel phases. Host BEGIN marker,
kernel launch and END marker API calls are in
`lifetch_host_submit_trace.json` on their own monotonic time axis. The
marked eager comparison includes both the device markers and the
in-kernel trace instrumentation.

`terminal_critical_path.json` lists each B/Q's Terminal scopes. The text
summary identifies the last arrival at the per-request join and the last
AIV to finish. Resolve VF and capacity scopes are nested inside Resolve.
Use the unmarked Graph results to compare the full Terminal duration.

## 12 号机 Fixed Q4 九档配对

在现有 A5 容器中复用 CANN、KVAF `813f1750` 和 LIDU。在宿主机用 `npu-smi info` 确认可用的物理卡，容器内设置 `KVIP_A5_PHYSICAL_NPU`。启动脚本使用 ACL 映射进程设备号，串行 oracle 和融合均用当前提交、同一卡。

```bash
# 在容器内生成合成输入，直接跑九档。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-synthetic

# G2_TRACE 是容器内已准备好的真实 G2 回放目录，如 case00002-r2-g2。
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed "$G2_TRACE"
```

覆盖 BS1、2、4、8、16、20、24、28、32，每档 cohort 0。先在同卡为九档生成新的双 GET worker 串行 TopK oracle，再逐档按串行→融合、融合→串行测量。每个计时图包含十次独立状态，整图预热四次。保留 packed 预取预算 1024、W4、rank 1024。每个调用完整校验 TopK、KV 和 Index。CPU service 使用 THP，记录实际 NUMA、UB adapter，并核对 oracle 和两臂的放置。从 `RESULT_ROOT` 下的 `packed_summary.json`、`summary.csv` 读取九档结果。需要保留原始 trace 时追加 `--keep-trace`。若容器已固定 NUMA 或 UB adapter，可传 `--cpu-numa N` 和 `--cpu-ub-device NAME`。

合成入口固定 Q4、history 131072、resident 16384、32 index heads、目标 miss 10% 和 seed 43。合成请求复用同一组算分输入，每个请求保留独立的 KV 页身份。结果标记为 `synthetic`，用于评估分核趋势。真实 G2 性能仍以回放入口的测量为准。

`packed-synthetic --dry-run` 和 `--dry-run` 分别枚举合成及 G2 的九个 oracle 和 36 个计时图。

## 末窗 Q 分工

LIFetch 在图捕获前按 bridge 和 shape 选择路径。支持的小 batch 默认使用末窗四路 Q1，支持的原生大 batch 默认使用 AUTO（mode 0）。在创建绑定前设置 `KVIP_LIFETCH_WINDOW_Q=0` 可恢复原窗口路径。Python 绑定也支持 `window_q=False`。使用原 MR39 的形状支持检查，包括 131072 物理历史和 16384 resident。旧 bridge、UBmem 和其他形状沿用原路由。

沿用原 A5 launcher 运行对照。小 batch 的 `on` 与原生大 batch 的 `deferred_auto` 走上述默认路由。脚本显式关闭 `off`／`native`，固定 Q1、Q2、Q4 保留独立的大 batch 路线。

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q1-pair
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q-policy
# 只对照原生、一波 Q2 和默认 AUTO
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-large-q-policy --q-policy q2 auto
# 只跑原五档，保留串行 oracle 和末窗 Q1 开关对照
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh packed-q1-pair \
  --batch 1 --batch 2 --batch 4 --batch 8 --batch 16
```

在模式名后加 `--dry-run` 查看计划。大 batch 对照固定 BS20/24/28/32、Q4、W4、目标 miss 10% 和正常预取。固定宽度 Q1/Q2/Q4 表示每 AIV 分别处理 1/2/4 个 Q。AUTO 估计各 Q 的新增待扫 tile 数，在 64 AIV 内选择单波分工。每请求由一个 owner 汇合、去重并提交 WQE。正式脚本记录实际 kernel、检查逐 Q 完成回执和分工，把整图、阶段和 Get 对账写入 `RESULT_ROOT/summary.csv` 与 `packed_summary.json`。可选 `--keep-trace` 保留原始 profiler 文件。

## 12 号机 Q1/W2 加倍复测

用两个独立的干净检出目录。MR35 W2 实测版本为 `a9f4fe3b`，主仓基线为 `df8ad259`。

```bash
bash tests/operators/lifetch/run_fixed_q4_a5_12.sh q1-w2 "$Q1_CHECKOUT" "$MAIN_CHECKOUT"
```

保留 24 号机的合成输入、原生 P2 与 W2 Q4/Q2/Q1 四臂、512/128 预取预算、rank 1024、预热两次与五次计时。两轮共 64 臂，保持原矩阵的分组规则。BS20 为 5×BS4，BS24 为 3×BS8，BS32 为 2×BS16。结果放在 `results/q1-w2-card2` 下各次打印的 `Run output`。Fixed Q4 九档使用原生大 batch，按各自的计时口径解读两套结果。
