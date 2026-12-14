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

## LIFetchV2 comparison

The existing `test_lifetch.py` entry point defaults to `--operator lifetch`.
Select `--operator lifetchv2` for URMA graph benchmarking against
native LI, LIDU, and KVAF BatchGet. Both graph measurements exclude the
fixture reset and have separate KVAF queue state. Per-case reports retain
actual miss counts for both paths.

```bash
bash scripts/build.sh
source scripts/env.sh
python tests/operators/lifetch/test_lifetch.py bench \
  --operator lifetchv2 --transport urma --input synthetic \
  --kvaf-server 127.0.0.1:28885 --device 4 \
  --batches 16,32 --batch-per-round 2 --post-aiv-count 16 \
  --queries 4 --index-heads 32 --history 131072 --resident 16384 \
  --miss-percent 5 --warmup 4 --iterations 20 --timeout-seconds 300
```

The build and benchmark use the same source/SoC cache under
`build/lifetch/<hash>/liblifetchv2_bridge.so`. V2 uses Q4, 32 index heads,
BS1–32 and 128-token alignment. The comparison requires at least 2,048
history tokens and resident slots for native LIDU. The device must have
score AICs left after reserving the requested post AIVs in groups of four.
V2 rejects UBmem and V1 prefetch options. The default build produces both
URMA bridges in the same cache.

`--fetch-pipeline-depth` sets the maximum in-flight WQE groups per Fetch
AIV (1–8, default 4). A positive `--fetch-inflight-total` is split across
the Fetch AIVs and then their in-flight groups. For example, four Fetch
AIVs and 1280 credits at depth 4 allow up to 80 WQEs per group.
`--fetch-submit-gap-ticks 1000` spaces groups on each Fetch AIV by at least
1000 device ticks from the end of one submission to the start of the next.
The first group has no pacing delay. The default gap is zero.
For V2 synthetic bench, the default sweep is BS16/24/32 at 5/10/20% miss,
on device 7 with KVAF at 127.0.0.1:29887. LI processes two requests per round by default. Explicit options override these defaults.

### B16 paired AIV and CCU benchmark

Run the nine default V2 synthetic cases on one physical card from a clean
checkout of `test/b16-ccu-lifetch`.

```bash
env -u KVAF_CPU_SERVICE_ADDR bash tests/operators/lifetch/b16_ccu.sh --official-ccu 1
```

This compares the fused AIV operator from main commit
`1ad360fc8460334e1f1ffc28825ac84d9060f848` with `ccu-post7-fast896-c16-a15`.
Both use seed 43, Q4, 131072 history tokens, 16384 resident slots, 16 Post AIVs
and two score rows per round. AIV uses four Fetch AIVs. CCU uses no dedicated
communication AIVs and combines two consecutive rounds into a four-row GET
list. Seven workers process 4, 6 or 8 lists per graph with one final join.
The runner builds both libraries once, starts a local peer for each arm and
alternates which arm runs first. CPU Pull seeds DDR before timing.

Each arm performs four warmups and 20 timed graph replays. The runner checks
queue or header progress across the timed window, verifies the last measured
output and live cache, then checks an additional retained replay for zero
GETs. Paired results require identical inputs, initial mappings, per-row GET
counts and logical KV contents. Actual miss is counted per query before
deduplication. Graph GB/s uses deduplicated GETs times 656 bytes divided by
mean graph time. Speedup is AIV mean divided by CCU mean. A joint win requires
lower CCU mean and P50.

`RESULT_ARCHIVE` contains `results.csv`, `compare.json`, the plan and the
18 records with logs. To rebuild the table offline, run `bash
tests/operators/lifetch/b16_ccu.sh --compare "$run"` with the extracted
directory as `$run`. This comparison skips the serial reference, G7 traces
and the separate correctness-only suites.

### Paired Post pipeline diagnostics

```bash
env -u KVAF_CPU_SERVICE_ADDR bash tests/operators/lifetch/b16_ccu.sh --pipeline-ccu 1
```

This mode rotates three arms across the same nine cases and retains the
two-row LI schedule. It builds the historical AIV operator once and runs
the following two layouts from the same candidate library. Both use seven
CCU workers, 64-read waves, credit 16, lookahead 15, and zero dedicated
communication AIVs.

* Local (`0x731`) writes the first two rows after their eight mapping flags.
  Its last two rows finish the headers, including continuation words for
  the split wave. A short incomplete wave is relocated after the vote.
  Each group issues all its GETs locally. The final CCU gate still requires
  all 16 votes.
* Fast448 (`0x371`) issues multiples of 448 GETs from nonfinal groups
  and carries at most 447 pairs. Both layouts overlap writing output
  slots with the cross-row prefix wait.

The launcher tries to keep the local peer on CPUs in NUMA node 2 for
server 16, physical card 1. It inherits the memory policy. See
`PEER_AFFINITY`, `PEER_LINK_EID_SELECTED` and `STREAM_PEER_NUMA` for
placement. `B16_PEER_NUMA=off` preserves inherited affinity. A numeric
value requests another node. The launcher keeps inherited affinity if
the requested CPUs are unavailable.

The timing window ends before the separate controls. Each CCU worker
process also measures the same MIX producer with header publication
and no CCU consumer. `producer_minus_aiv_mean_us` compares this control
to the complete AIV graph. `ccu_minus_producer_mean_us` includes worker
launch, overlap, contention and join effects. It cannot isolate link
bandwidth. Three additional instrumented replays per arm provide device
times. Intervals inside a plan can overlap and should not be added.

The archive includes `results.csv`, `stages.csv`, `pipeline.html` and
`trace.json` for Perfetto. The HTML overview uses clean measurements.
The detailed lanes use the actual diagnostic replay with median graph
event time, aligned to its own first score. CCU finish stamps are upper
bounds for the entire chain. No per-group DMA duration is inferred.

Post writes row outputs while Fetch drains CQ. Consume output slots and
retained mappings only after successful kernel completion and row status.
Fetch errors fail the device task in normal execution. Diagnostic execution
collects Fetch receipts for reporting. A transport failure requires discarding
affected cache state and rebuilding the transport before replay.


Use the existing real trace arguments for V2 replay:

```bash
python tests/operators/lifetch/test_lifetch.py bench --operator lifetchv2   --input real --trace-root ./lifetch-real-suite/case00002-r2-g2   --group 2 --round-range 1:1 --device 4 --kvaf-server 127.0.0.1:28885
```

Real replay uses captured Q/K/scales, each round's query visibility and
resident tokens, and deterministic 656-byte KV. V2 and serial start from
the same captured residency each round. The worker provisions a free
slot suffix for V2 and records its capacity in the case report. Each
round is measured independently. The native serial reference requires
equal or consecutive Q4 visibility bounds.

```bash
python tests/operators/lifetch/test_lifetch.py check --operator lifetchv2   --suite basic,boundary --device 4 --kvaf-server 127.0.0.1:28885
python tests/operators/lifetch/test_lifetch.py diagnose --operator lifetchv2   --batches 32 --miss-percent 5 --level 3 --device 4 --kvaf-server 127.0.0.1:28885
```

`check --suite real --snapshot PATH` runs the same captured-input check.
V2 diagnose keeps the paired graph benchmark uninstrumented. An extra V2
invocation records per-request LI, queueing, TopK, LIDU, WQE publication,
and CQ/commit tail in device ticks. Level 3 also splits TopK using a separate
invocation. A warmed serial profiling replay reports LI, LIDU and Fetch in
microseconds when available. See `diagnostic_summary.log` and the raw
`v2_timeline.json` in each case.

### Tail latency and worker completion on server 16

In the serving container with physical NPU 1 free, run

```bash
env -u KVAF_CPU_SERVICE_ADDR bash tests/operators/lifetch/b16_ccu.sh --tail-ccu 1
```

Keep the nine official shapes, the historical AIV library and the
64 then 44 + 16 + 4 split. Freeze the FIFO policy selected by the earlier
KW9Jug screen. Use dual for 5% and for 20% BS24, lead for the other cases.
Both candidates issue exactly the same wave policy. Each observes its
own FIFO ticket order and records the actual split.

* **flat** waits on all seven worker events on the MIX caller.
* **fanin** moves six waits to worker zero after its last mission and
  optional observation stamp. It records its completion only after these
  waits. The caller waits once and still depends on all seven workers.
  The SDK logs `GRAPH_FANIN` once per capture. The total wait count stays
  the same.

Rotate the three arms, then confirm only the selected topology and AIV in
reverse relative order in fresh processes. Select by the smaller worst
mean/P50 latency ratio to AIV. Break ties by mean, P50, then flat.
`HYBRID_JOIN` gives the screening difference for fanin minus flat.
`HYBRID_CONFIRM` gives the independent comparison against AIV.
Only a lower mean and P50 together count as a win.

The following changes apply to both partial-ticket policies, including
`--unified-ccu`. The two-row score scheduler computes the original tile
boundaries once per cut. For plain, in-capacity Post, Q0 publishes the
FIFO while Q1–Q3 install map slices. All four still validate addresses.
The slot copy moves past the validation vote, so compare complete Post
durations across revisions. The LIDU end marker now precedes that copy.
For the last direct pair, a single Jetty may coalesce already-ready work
up to the remaining per-lane budget and queue capacity. CQ completion
still covers every WQE in a submitted group.

During the separate delivery replay, one lane samples the direct prefix
and a second samples the next direct ticket against the same CCU suffix.
Each records up to eight observations per group during CQ polling.
`HYBRID_DELIVERY` and `HYBRID_FOLLOWING` report these intervals separately
in the tail comparison. Their overlap bounds can intersect. Do not add
them or subtract their timestamps from the independent device trace.

### Unified AIV and CCU scheduling on server 16

In the serving container, with physical NPU 1 free, run

```bash
env -u KVAF_CPU_SERVICE_ADDR bash tests/operators/lifetch/b16_ccu.sh --unified-ccu 1
```

The benchmark keeps the nine synthetic main cases and 64 first-round
scoring AIVs. Later rounds use 44 scoring, 16 Post and four Fetch AIVs.
The plain FIFO Post specialization visits each group's own two-row rounds.
Both policies read committed FIFO bounds in readiness order. A CCU lease
gets one contiguous suffix per four tickets, in full waves of 64 reads.
The remaining ranges go to the four independent direct queues.

* **dual** keeps a direct prefix of ticket 1 and assigns about half the
  ticket to CCU, rounded to a wave. Tickets shorter than 96 stay direct.
* **lead** starts ticket 1 on AIV and takes the largest full waves from
  the end of ticket 2. Both policies cap CCU at seven waves per group.

The rotating publisher can read its two FIFO boundaries ahead when the
direct queue is full. It advances a separate publication cursor exactly
once for each lease. All four lanes skip that range only after submitting
their preceding direct ranges. For a stripe of at least 256 reads the new
direct groups use a smaller per-lane budget. Ticket 3 restores the
original budget. This is a submission target. It does not account for
already outstanding groups or measure instantaneous link occupancy.

Screen the two policies and historical AIV in rotating order. Rank by P50
then mean and actual CCU share. Confirm the winner and AIV in reverse
relative order with fresh processes. There are 45 processes, each with four
warmups and 20 timed samples. Only the independent confirmation counts
toward `mean_and_p50_wins`. Rates use logical GET bytes divided by mean
whole-graph latency, including compute. The old `--hybrid-ccu` mode still
supports the three whole-ticket splits and their original selection rule.

After timing and correctness checks, the confirmation records two separate
diagnostics for the hybrid arm. The Perfetto tracks and `HYBRID_BOUNDS`
use the first replay. Worker and join stamps are observation upper bounds.
The second replay clears the free output slots. During CQ processing the
owner samples the first eight bytes at 16 positions on each path up to
eight times per group. Recheck all destination slots against the final KV
prefixes and inverse map. `HYBRID_DELIVERY` counts evidence only if both
paths have visible data at one observation and both still have unseen
positions at a later disjoint observation. A missing or inconclusive group
cannot establish serialization. The lower bound measures overlapping
sampled delivery windows in this instrumented replay. It does not measure
simultaneous wire activity. The two diagnostics have independent origins.

### Concurrent AIV and CCU Fetch on server 16

Run the following in a clean checkout on physical card 1.

```bash
env -u KVAF_CPU_SERVICE_ADDR bash tests/operators/lifetch/b16_ccu.sh --hybrid-ccu 1
```

The first LI round uses 64 AIVs. Later rounds use 44 for scoring, 16 for
Post and 4 for Fetch. The four Fetch lanes consume the original Post FIFO
in reservation order. Each ticket is a whole row's set of unique misses.
Within each set of four tickets, t1, t2 and t3 send the first one, two or
three tickets through seven CCU workers. The other tickets use four direct
AIV queues. The measured request fractions depend on the actual row sizes.

One Fetch lane per group (group index modulo four) prepares the CCU list
from all four descriptor columns and releases the gate as soon as the
prefix is visible. The other lanes may continue posting their AIV work.
An AIV lane can release a new CCU list with outstanding SQ and CQ work.
It advances past that list only after issuing its own previous range.
Each lane owns one AIV SQ and CQ, and each CCU list has private descriptors,
status and gate storage. The fused task drains the AIV queues and the graph
joins all CCU missions before the output can be consumed or replayed.

The benchmark screens the three policies against historical AIV on the
nine synthetic cases. It minimizes the worse of the mean and P50 latency
ratios to that case's AIV baseline. The selected policy and baseline run
again in reverse order in fresh processes. Only this confirmation counts
towards wins. Each process uses four warmups, twenty measured samples,
a final output and live-cache check, and an all-hit replay. Both arms
clear unused slots before the final measured graph outside its event pair.
For the hybrid arm the runner reconciles AIV SQ advances and cumulative
CCU published reads with the total expected requests, checks each final
FIFO prefix against its lease and validates the retained replay issues zero
reads. Correctness and matching both latency goals are reported separately.

The output bundle printed as `RESULT_ARCHIVE` includes `screening.csv`,
`selection.json`, `results.csv`, raw per-process records and logs, and
`trace.json` for Perfetto. Each confirmation process adds one untimed
diagnostic replay after the correctness checks. The Fetch tracks identify
FIFO waits, direct AIV submission, AIV CQ polling and CCU packing through
publication. The CCU pack intervals do not measure payload DMA duration.
Use the full-graph bytes per second for effective throughput. The winning
policy is specific to the tested batch, input and device.
