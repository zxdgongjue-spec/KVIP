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

## A5 32 请求基线对照

主仓融合入口支持 BS1–16。用本入口在同一张卡上运行单次 BS32 串行、同图顺序执行的主仓 BS16＋BS16，以及单次原生 BS32 宽批融合。宽批两个对照使用固定提交 `8b0468a` 的现有入口。主仓和宽批的生产源码和 Python 绑定按提交固定。

在 A5 容器加载 CANN 后，从本分支根目录执行。`KVIP_A5_DEVICE` 是容器可见编号。`KVIP_KVAF_ROOT`、`KVIP_LIDU_ROOT` 分别指向已构建的依赖，`KVIP_WIDE_ROOT` 指向固定宽批检出。`KVAF_SERVER` 可指定已有 URMA 服务，否则脚本启动临时服务。

```bash
runner="$PWD/tests/operators/lifetch/run_bs32_main_baseline_a5.sh"
bash "$runner" --dry-run
bash "$runner"
bash "$runner" --trace
```

固定 Q4、H128K、resident 16K、W4、miss 10%、seed 43。预取预算和起始 rank 均为 1024。计时正反序，每图四组 32 请求，主仓每组在同一流顺序提交两个 BS16。开始和结束事件覆盖两次调用及其交接。主仓两半使用相互独立的输出和 Index、同一个 16 行合成输入 DDR 表。宽批为一批 32 行 DDR 表，两条路线的队列拓扑也不同。报告校验同一合成 Q/K、权重和分数夹具文件哈希。每条路线按实际场景核对 TopK、KV、Index 和 Get。

计时模式的 `AB_ROOT/summary.csv` 区分串行 LI/LIDU/Get，主仓两次 Hot/Threshold/Cold＋Service/Terminal 及批间空档，宽批 Hot/LI23/Terminal。Get 按整组 32 请求统计。`--trace` 单独抓原始 msprof，主仓定位 `LIFETCH_MAIN_BS16_PLUS_BS16_REPLAY`，宽批和串行定位 `LIFETCH_BS32_*_REPLAY`。只有宽批原生融合导出业务 trace。`summary.json` 记录每臂原始时间线、PMU CSV 和业务 trace 路径。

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

## BS32 分组预取实验

`run_bs32_group16_a5.sh` 固定 BS32、Q4、H128K、resident 16K、miss 10% 和 seed 43。
每个计时样本覆盖 32 个请求直至 KV ready。两组绑定 B0–15 和 B16–31，使用同一全批 DDR 页表的互斥切片和独立的 Index、输出及工作区。

### W0 与双流对照

两组对照在固定 32 AIC／64 AIV 的同一张 A5 卡上运行，复用分组的 40 worker × 2 Jetty。设置 `KVIP_A5_DEVICE`、`KVIP_KVAF_ROOT`、`KVIP_A5_RESULTS`，并加载 KVAF 构建使用的 CANN 环境。未设置 `KVAF_SERVER` 时，脚本启动单独的本地服务。

```bash
runner=tests/operators/lifetch/run_bs32_group16_a5.sh
bash "$runner" --w0-ab
bash "$runner" --w0-ab --trace
bash "$runner" --overlap-ab
bash "$runner" --overlap-ab --trace
```

- `--w0-ab` 对照四窗分组的 resident 就绪发布。两臂保持原窗口顺序、rank 起点和预取预算，逐窗记录 Get 提交数。
- `--overlap-ab` 对照关闭窗口预取的 Exact 串行和双流，测量第二组 LI 与第一组 Terminal 的时间交集。
- `summary.json` 保存正反序比值和 msprof 路径。Trace 臂的 `group16_diagnostics.json` 保存独立诊断回放的逐组、逐窗门铃和 Terminal CQ 时间戳。

### 原三臂对照

用固定提交 `6c538a9b2997eb01cc26373b98f83665d769cee6` 运行原三臂及可选双流实验。

| 路线 | 执行顺序 |
| --- | --- |
| `native` | 现有宽批 BS32；resident 窗及三个 Cold 窗允许按预算预取 |
| `group_window` | 两次 BS16，均显式启用 W4、预算 1,024、rank start 1,024 |
| `group_exact` | 两次 BS16，各自完成 Hot、Threshold 和完整 Cold 扫描，Terminal 求精确 Top2048 并按需取 KV |
| `group_exact_overlap` | 可选。组 0 Score 就绪后并发提交组 0 Terminal 和组 1 Score；两组 Terminal 均在同一 KVAF lease stream 上完成 |

宽批原生队列为 32 worker × 5 jetty。分组使用主仓 BS16 的 40 worker × 2 jetty。
两条分组串行路线使用相同队列配置，适合判断窗口预取策略的净收益。宽批与分组的耗时差包含分核、队列布局及 kernel 边界的差异。

```bash
bash tests/operators/lifetch/run_bs32_group16_a5.sh --dry-run
bash tests/operators/lifetch/run_bs32_group16_a5.sh
bash tests/operators/lifetch/run_bs32_group16_a5.sh --trace
```

环境变量与主仓 BS32 对照一致。设置 `KVIP_WIDE_ROOT` 为 `8b0468a3ba772c1ee2b7827533449f76b15aeea3` 的宽批 checkout。
脚本为各臂检查完整输出、KV/Index 正确性和逐请求 Get 计数。计时使用正反序和 NPU Event。
`summary.csv` 汇总 KV ready、各阶段耗时、分窗预取、最终 Get 和有效 KV payload 字节数。
`--trace` 导出 msprof 和宽批业务轨迹，分组图用 `LIFETCH_BS32_GROUP_*_REPLAY` 定位。
分组各臂的 `group16_diagnostics.json` 记录另一次独立诊断回放的提交/CQ 时间戳及 W4 预取中未入最终 Top2048 并集的 token 数。
`--overlap` 增加双流实验臂。计时同时报告组 1 Score 和组 0 Terminal 内核区间的交集，硬件资源竞争由 A5 实测判定。

## MR55 LIFetchV2 BS32 业务轨迹对照

`run_mr55_bs32_trace_a5.sh` 对比 `fcfd921` 与 `4cf47e9`。两臂使用同一 V2 夹具。前者早于 MR55 的 TopK 双缓冲、评分调度和 URMA Post/CQ 优化，后者固定为本轮核验的 MR55 提交。每臂的 `native_chain` 另行给出同数据的原生串行参考。固定 BS32、Q4、H128K、R16K、32 heads、miss 10%、seed 43、每轮 4 请求和 16 个 Post AIV。

在宿主机准备并共享两个干净 checkout。`KVIP_MR55_ROOT` 指向 `4cf47e9`；`KVIP_MR55_BEFORE_ROOT` 指向 `fcfd921`，默认取 `${KVIP_MR55_ROOT}-before`。在 A5 容器加载 CANN，设置 `KVIP_A5_DEVICE`、`KVIP_KVAF_ROOT` 和 `KVIP_LIDU_ROOT`，后两项指向已构建的 KVAF 根目录和 LIDU 算子目录。设置 `KVAF_SERVER` 会复用指定服务，省略则启动临时服务。

```bash
bash tests/operators/lifetch/run_mr55_bs32_trace_a5.sh --dry-run
bash tests/operators/lifetch/run_mr55_bs32_trace_a5.sh
```

每臂只跑一个场景，两次 Event 采样，一次诊断和一次 TopK 细分回放。共用的测试侧采集适配器保留两棵算子源码。它在诊断发射处写入 MSTX，读取已有的 AIV 分片时间戳，并核对 Q/K、权重、scale、页表及初始 cache 映射的指纹。两臂均完成 KV/Index 校验且输入指纹一致后才导出对照。

- `AB_ROOT/lifetch_business_comparison.json` 可在 Perfetto 对齐到各臂首个 Score。`before/`、`after/` 下另有独立 `lifetch_business_trace.json`，覆盖 AIV 评分发布、逐 Q TopK/LIDU/Post/CQ 和状态提交。
- `before/msprof/`、`after/msprof/` 保留原始设备轨迹和 PMU。搜索 `LIFETCH_MR55_V2_DIAGNOSTIC` 识别业务诊断对应的回放，`LIFETCH_MR55_V2_TOPK_DETAIL` 属于第二次回放。逐核业务轨迹对 AIC 只标出与 AIV 的逻辑配对。Cube/FixPipe 硬件活动以各臂实际导出的 msprof 为准。
- `summary.json` 包含 Get、阶段诊断耗时和外层 profiler 下采得的 NPU Event p50。业务图横轴按 `KVIP_A5_TRACE_TICKS_PER_US` 换算，默认使用 A5 的 1,000 ticks/µs 名义值。原始 `v2_timeline.json` 保留设备 ticks。最终性能收益用独立的无打点计时确认。
