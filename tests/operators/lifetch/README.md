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
  --batches 16,32 --batch-per-round 8 --post-aiv-count 16 \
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

The four lanes may update mapping state before the leader checks CQ. Use
output slots and retained mappings only after successful status. A transport
failure requires discarding affected cache state and rebuilding the transport
before replay.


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



## LIFetchV2 AIC/AIV ScoreRange profiling (P1-C)

P1-C adds optional per-core timing to the existing V2 diagnostic replay:

- The original 16-word Ready record is preserved. Words 1/2 and 3/4 hold AIV ScoreRange begin/end ticks and its assigned S2 tile range.
- AIC ScoreRange begin/end ticks and assigned tile range use an optional `scoreTrace` sidecar with one isolated 128-byte cache line per AIC.
- The sidecar is allocated only for a diagnostic replay. The normal graph measurement keeps `postTrace=0` and passes a null scoreTrace pointer.
- Both intervals include their respective QLI cross-core synchronization and pipeline waits. They are not isolated MMAD/vector instruction times and remain in device ticks.

For synthetic profiling, **--active-q** selects the active query count (1..4). One value is broadcast to every request; a comma-separated vector must contain exactly one value per request. Active Q rows form a contiguous prefix of the four query slots.

For Q1/Q2/Q3, use **--skip-serial-reference** to skip the existing full native LIDU/Fetch comparison fixture, which is currently Q4-only. The diagnostic replay still runs a native QLI TopK reference and compares its selected-score multiset with both V2 TopK output and the V2 score tensor. Q4 should be run without this flag so the full native serial comparison remains enabled.

On an A5 container where physical NPU 7 is exposed as visible device 0, run:

~~~bash
set +e
set +u

for Q in 1 2 3
do
  echo "===== ACTIVE_Q=$Q ====="
  python tests/operators/lifetch/test_lifetch.py diagnose \
    --operator lifetchv2 --transport urma --input synthetic \
    --kvaf-server 127.0.0.1:28999 --device 0 \
    --batches 16 --batch-per-round 16 --post-aiv-count 16 \
    --queries 4 --index-heads 32 --history 131072 --resident 16384 \
    --miss-percent 100 --active-q "$Q" --skip-serial-reference \
    --level 2 --warmup 2 --iterations 5
  echo "ACTIVE_Q=$Q RC=$?"
done

echo "===== ACTIVE_Q=4 (full native serial reference) ====="
python tests/operators/lifetch/test_lifetch.py diagnose \
  --operator lifetchv2 --transport urma --input synthetic \
  --kvaf-server 127.0.0.1:28999 --device 0 \
  --batches 16 --batch-per-round 16 --post-aiv-count 16 \
  --queries 4 --index-heads 32 --history 131072 --resident 16384 \
  --miss-percent 100 --active-q 4 \
  --level 2 --warmup 2 --iterations 5
~~~

Each completed case writes **v2_timeline.json** and **v2_core_timeline.html**. The JSON includes:

- **score_aic_intervals**: per-request/per-AIC ScoreRange intervals with assigned S2 tile ranges;
- **score_producers**: per-request/per-AIV intervals with assigned S2 tile ranges;
- **score_profile_summary**: P50/P90/P99/max ticks and ticks-per-tile, grouped by active Q and S2 tile count; AIV lane 0 and lane 1 are reported separately;
- **native_qli_topk_parity**: diagnostic native QLI TopK score-multiset parity result;
- **clock_alignment_verified**: currently false; cross-engine absolute offsets in the HTML timeline are provisional until GetSystemCycle alignment is verified;
- **aic_mmad_m** and **aiv_query_rows**: source-derived QLI geometry for each request.

Run the CPU-only profile contract before using the NPU:

~~~bash
python3 -m py_compile \
  tests/operators/lifetch/support/v2_bench.py \
  tests/operators/lifetch/support/workloads.py \
  tests/operators/lifetch/experiments/lifetchv2_score_profile_contract_test.py

python3 tests/operators/lifetch/experiments/lifetchv2_score_profile_contract_test.py
~~~

The measured P50/P90/P99 values must be compared separately for AIC, AIV lane 0, and AIV lane 1. Do not convert ticks to microseconds without a verified device-counter frequency. Until the AIC/AIV GetSystemCycle epoch and frequency alignment is verified, use per-engine durations and do not infer cross-engine overlap from absolute timeline offsets. Neither interval is pure arithmetic time.

`check --suite real --snapshot PATH` runs the same captured-input check.
V2 diagnose keeps the paired graph benchmark uninstrumented. An extra V2
invocation records per-request LI, queueing, TopK, LIDU, WQE publication,
and CQ/commit tail in device ticks. Level 3 also splits TopK using a separate
invocation. A warmed serial profiling replay reports LI, LIDU and Fetch in
microseconds when available. See `diagnostic_summary.log` and the raw
`v2_timeline.json` in each case.
