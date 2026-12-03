# BS32 主仓串行与宽批融合对照

## A5-20 执行

先在 A5 宿主机将本目录所在的 KVIP checkout 同步到 MR 标注的提交，放在现有共享根目录下。以下命令假设 checkout 路径为 `/home/w00568585/li-aligned-a5/KVIP-bs32-main-wide-profile`。`host` 阶段在宿主机拉取实验依赖的两个固定 KVIP 提交，并验证容器可以读取脚本。

```bash
export KVIP_A5_ROOT=/home/w00568585/li-aligned-a5
export KVIP_A5_CONTAINER=lifetch-aligned-a5
runner="$KVIP_A5_ROOT/KVIP-bs32-main-wide-profile/tests/operators/lifetch/bs32_main_wide_profile/run_a5.sh"
bash "$runner" host
docker exec -it "$KVIP_A5_CONTAINER" bash
```

在容器内选择可见卡号。本例使用 ordinal 0。`container` 阶段直接使用宿主机同步的源码与已构建的 KVAF，不需要在容器内联网拉取依赖。

```bash
export KVIP_A5_ROOT=/home/w00568585/li-aligned-a5
export KVIP_A5_DEVICE=0
export KVIP_KVAF_ROOT="$KVIP_A5_ROOT/KVAF-unified-813f1750"
export KVIP_PYTHON=/usr/local/python3.12.13/bin/python3
runner="$KVIP_A5_ROOT/KVIP-bs32-main-wide-profile/tests/operators/lifetch/bs32_main_wide_profile/run_a5.sh"
bash "$runner" container
```

结果位置由 `AB_ROOT` 打印。用 Perfetto 打开融合的 `lifetch_business_trace.json` 和串行的 `serial_business_trace.json`。原始 msprof 时间线、逐核 PMU 和脚本校验结果可从 `trace-summary.json` 找到。

### 恢复或重采串行

如果已有完整 A/B 与串行采集目录，可在容器内直接重导，无需运行 NPU。将 `ab` 指向原有 `AB_ROOT`。

```bash
ab=/path/to/prior/AB_ROOT
python3 -B "$(dirname "$runner")/report.py" serial "$ab"
```

导出优先使用设备 MSTX 窗口与 msprof 设备任务。若 msprof 仍无法唯一归属，导出时使用同轮已通过校验的 `timing-1` 独立 `torch_npu` 设备 profiler 回放。JSON 的 metadata 保留来源标记，`serial-trace-summary.json` 保留原始 msprof 路径与归属诊断。

需要重抓原始串行 msprof 时，保留上方环境变量，执行以下命令。会复用原运行的 LIDU、Python 和回放目录，在 `AB_ROOT/serial-recapture.*` 生成独立产物。

```bash
bash "$runner" serial-recapture "$ab"
```

### 串行 SDK LI 逐核和指令采集

以下入口读取原 A/B 的已验 fixture 和 `main@d7be921` 的 `native_li`，每次 profiler 应用回放仅调用一次 `torch_npu.npu_quant_lightning_indexer`。用 BS32、Q4、128K、32 heads 和原始 FP8/BF16/FP32 输入做逐 Q Top2048 校验。ABI、tiling 和内核由已安装的 CANN SDK 决定。

```bash
bash "$runner" serial-li "$ab" blocks
bash "$runner" serial-li "$ab" pipes
bash "$runner" serial-li "$ab" instructions
```

| 模式 | 采集结果 |
| --- | --- |
| `blocks` | 原生 msprof、task/block 和 PMU。若同次导出包含可校验的 Block Detail 锚点和 `V6BlockPmu`，输出 `qli_core_trace.json` 和 `qli_core_blocks.csv`，按实际 AIC/AIV 物理核 ID 显示每段起止时间。 |
| `pipes` | msOpProf `PipeTimeline` 与 `PipeUtilization.csv`。用 MindStudio Insight 查看 `visualize_data.bin`。逐逻辑块的 AIC/AIV 执行时长和 pipe 指标汇总至 `qli_core_metrics.csv`。 |
| `instructions` | msOpProf `InstrTimeline`，请求 Cube、FIXP、Vector、MTE1、MTE2、MTE3。公开工具将真机指令轨迹限制为采样核，且不展开 VF 内部指令。 |

`qli_profile_summary.json` 列出实际文件、覆盖核数和采集证据。支持这些参数的 standalone msopprof 可通过 `KVIP_MSOPPROF` 指定。三个模式各自启动独立诊断回放，其时钟和端到端图计时分开分析。

已有带块级采集的串行结果也可离线展开。要求采集目录保留同次的设备 MSTX、原始 timeline 和 SQLite。

```bash
serial_dir=$(cat "$ab/trace-serial.path")
"$KVIP_PYTHON" -B "$(dirname "$runner")/qli_profile.py" extract "$serial_dir" "$ab"
```

#### SDK 源码业务标注

公开 `ops-transformer@v9.2.0` 的 arch35 可作为源码核对基线。以下为诊断边界，实际 A5 OPP 构建和 tiling 尚需用采集的运行时身份及 kernel 元数据核对。

| 所在核 | 建议打点 | 业务归属字段 |
| --- | --- | --- |
| AIC/AIV | `SplitCore` 与 `ProcessMain` 的工作域分配 | 逻辑 block、物理核、请求、Q 组、K 区间 |
| AIC | `ComputeMm1` 的 credit 等待、Q/K MTE2、MTE1、MMAD、FIXP、结果发布 | 请求、Q 组、S2 tile、实际 K 起止 |
| AIV | `ProcessVec1` 的 scale 搬运、等 Cube、加权规约、Score MTE3 和 credit 归还 | 请求、Q 范围、S2 tile、Score GM 区间 |
| AIV | `ProcessTopK` 的 Score 可见性等待、分块回读、局部筛选、累计合并和索引写回 | 请求、单 Q、TopK chunk、选取数 |

源码参考的 S2 tile 和 TopK chunk 是各自的循环单元。对公开 v1 arch35，`isLDOpen=false`，TopK chunk 的累积合并在同一 AIV 内完成。真实 SDK 运行的 history 分片应由实际 tiling 和设备源码打点确认。逐核生命周期、pipe 活动、带请求和 K 区间的业务阶段必须保留各自的来源。

## 实验口径

- 主仓串行采用 `d7be921` 的 `NativeReplayState.forward`、原生 LI、LIDU prepare、KVAF Get。现有宽批回放工具承载串行执行，并在启动前逐方法验证与主仓 AST 一致。LIDU 直接用主仓源码构建，串行为 40 个 Get worker、每 worker 2 个 jetty，与主仓常规 bench 资源一致。
- 宽批融合使用 `8b0468a` 的 native 臂，关闭 Q 留驻和异步 K2 实验开关。保留 32 个 Get worker、每 worker 5 个 jetty。两臂复用相同 CANN、KVAF 构建、同一容器可见卡和相同的 BS32 fixture 生成及 KV payload 路径。
- 输入为 BS32、Q4、H131072、resident 16384、32 index heads、miss 10%、seed 43。融合显式 W4、预取上限 1024、起始 rank 1024。每臂校验 KV 和 Index，并对输入文件、初始 resident 映射和有效位做 SHA256 对照。保留原有 LRU 构造，串行按 SDK Top2048 顺序构造，融合沿用 fixture 顺序。汇总另列实际 LRU 哈希及 `initial_lru_equal`，以便解读 Resolve 和搬运量。
- 端到端按串行、融合、融合、串行依次跑。Event 计时每图含四次独立 BS32 调用，先计算每图调用均值，再取五次图回放的中位数。阶段均值来自独立 profiler 回放。msprof 和设备源码打点各臂只采一次，不用于填充上述端到端计时。

## 预取流程和同步点

```mermaid
flowchart LR
    H[Hot Score] --> T[Resident TopK 和阈值发布]
    T --> W0[W0 提交已有候选]
    T --> C[Cold AIC QK 与 AIV Score 分类]
    C --> P[本窗 Score ready 发布]
    W0 --> F[前窗 complete]
    F --> K[两条 AIV 各做两个 Q 的窗口 TopK]
    P --> K
    K --> J[提交 lane 等同组候选就绪]
    J --> S[跨 Q 去重和预算筛选]
    S --> D[写预取 WQE 和门铃]
    D --> F
    D --> R[窗口结束后 Terminal Resolve]
    R --> G[最终 Get WQE 和首门铃]
    G --> I[Index 更新]
    I --> Q[等最终 Get CQ 并续发后续前缀]
    D -. 预取传输 .-> A[汇合预取 CQ]
    Q --> A
    A --> X[请求收尾]
```

W0 使用 Resident Threshold 阶段留下的状态。W1–W3 的两个 AIV 各自维护两个 Q 的排名。两条 lane 都要等前一窗提交状态 `complete` 后再改本窗累计 TopK。当前窗通过同组发布标志把两组候选交给提交 lane。Service 依预取预算合并跨 Q 候选，排除已命中和已覆盖项，写 WQE、推进队列并敲门铃。窗口 `complete` 表示提交结果已发布，实际预取完成由 Terminal 汇合 CQ。

Terminal 由四个 AIV 为一组处理请求的四个 Q。Resolve 合并预取覆盖状态，处理仍缺失的 token、容量及 slot。最终 Get 首批提交后可与 Index 更新重叠。处理链在后续前缀提交与 CQ 轮询后汇合预取 CQ。

| 诊断范围 | 业务事件 ID | 产物 |
| --- | --- | --- |
| Cold 就绪和窗口依赖 | 251 后缀等待、253 Score ready、151 前窗等待、252 同组等待 | `window_service.csv` |
| 窗口选择和预取提交 | 25 Window advance、155 per-Q TopK、150 Service Post、152 去重、153 描述符、154 WQE、223 门铃 | `window_service.csv` |
| Resolve 和输出 | 160 Top2048、233 准备、161 Resolve 去重、162 容量、163 发布 | `terminal_queries.csv` |
| 最终 Get 和完成 | 164 WQE、165 门铃、166 Index、167 最终 CQ、168 预取 CQ、169 收尾 | `terminal_queries.csv` |
| 搬运与计算的覆盖 | 每个 request、Q、WQE 前缀的配对门铃至 CQ | `final_get_doorbell_to_cq.csv` |

`lifetch_business_trace.json` 为宽批逐核设备源码范围，`serial_business_trace.json` 从 msprof 回放提取串行的 LI、LIDU 和 Get 设备时间。原始 msprof 路径在每臂的 `timelines.txt`。源范围可能包含父子嵌套和跨 lane 重叠。逐窗与逐 Q 的 `union_us` 是同一阶段事件并集，门铃到 CQ 包含重叠计算和软件观察延迟，均不可直接相加来推导链路延迟。

## 读数与验证

先看 `timing-summary.json` 两个 block 的 `fused_over_serial` 及阶段差值，确认端到端差异落在 LI 侧还是尾部。再用 `trace-summary.json` 的最后完成请求和 `terminal_queries.csv` 区分发最终 Get 前的 Resolve/容量/等队友、提交后 CQ、预取 CQ 汇合。用逐请求计数和每窗预取量检查额外搬运和覆盖情况。CQ 短时需沿出队目的地等就绪条件核实，单次带打点样本用于归因，不作为 Event 性能结论。

本地验收检查 shell 语法、主仓串行方法与 LIDU 树等价、生成回放工作树、窗口阶段并集、最后请求、门铃/CQ 前缀配对及 msprof 串行导出。A5 用例完成后才能给出同口径性能结论。
