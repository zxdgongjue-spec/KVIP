# MR55 BS32 逐波分核实验

## 库上标准 BS32 与物理核采集

`--standard-ab` 采用主仓 `4f2624d` 的 LIFetchV2 文档用例中的 BS32 档。固定 Q4、H128K、R16K、32 heads、seed 43 和 URMA synthetic。全请求统一 miss 默认 5%，可用 `KVIP_WAVE_MISS_PERCENT` 指定。三臂沿用生成顺序以及同一缓存播种规则。计时沿用预热 4 次、20 次独立图内样本。

| 路线 | 一波请求数 | Post AIV | 验证目的 |
| --- | ---: | ---: | --- |
| `main` | 8 | 16 | 库上文档的基线 |
| `standard_p4` | 4 | 16 | 同一库上内核，单独量化波大小 |
| `standard_w8` | 4 | 28（末波） | 同一 P4 下对照逐波核表和七组 Post 归属 |

报告核验各臂指定的波大小、核表，以及输入指纹、Score、Top2048 和逐请求实际 Get 的一致性。库上内核使用原始实现，P8 的指纹记录由测试侧补齐。

```bash
bash run_a5.sh --standard-ab --dry-run
bash run_a5.sh --standard-ab
```

默认三臂都采集物理 AIC/AIV。可用 `--profile-arm main --profile-arm standard_w8` 只抓库上与优化两路的硬件轨，三臂计时仍完整输出。用 `KVIP_WAVE_ITERATIONS=4` 可缩短冒烟。

```bash
KVIP_WAVE_MISS_PERCENT=10 KVIP_WAVE_ITERATIONS=4 bash run_a5.sh \
    --standard-ab --profile-arm standard_w8
```

- `BUSINESS_REPORT` 表示业务计时、校验和逻辑 AIV 轨可读。msprof 在独立回放中采集。
- 每臂原始采集在 `AB_ROOT/<arm>/msprof/`，采集和导出状态在 `msprof.log` 和 `msprof_export.json`。
- 每臂完成后立即打印 `HARDWARE_TRACE`，指向含物理 AIC/AIV ID 的 `v2_hardware_trace.json`。脚本核验 32 AIC／64 AIV 覆盖。

## W8 独立排 CQ、异质重排和 WQE 组包

```bash
bash run_a5.sh --terminal-ab --trace
```

六臂共用 W8 七组核表 `32,28,28,24,24,24,24,18`，BS32、Q4、H128K、R16K、seed 43。每臂默认预热 4 次、计时 20 次。每个对比只使用对应的同工作量臂。

| 对比 | 固定负载 | 变量 |
| --- | --- | --- |
| `global_posted` / `independent_cq` | 全请求名义 miss 10% | 终止 CQ 排空顺序 |
| `late_heavy` / `heavy_first` | 28 个请求 miss 5%，4 个请求 miss 85% | 重请求从 W8 移到 W4 |
| `late_heavy` / `packet_1024` / `packet_2048` | 同一异质请求顺序，重请求留 W8 | W8 去重后 WQE 门铃批量和 AIV 分发 |

独立 CQ 臂在一个 Post 组完成本组最后一次 `Posted` 汇合后排空本组 Jetty，并保留全组 `Posted` 汇合和组内全部 CQ 状态校验后才发布最终结果。各组沿用自己的队列信用和传输错误传播。

包实验每个发送 AIV 继续使用一个独占 Jetty。W1–W7 沿用 q0 单发送。W8 先得到相同的跨 Q 去重列表，从剩余 Get 中按不超过 1024 或 2048 的最大 2 的幂取块，按 Q0–Q3 轮分。每一块的全部 WQE 写齐后敲一次门铃。每条发送队列仍按请求完成回收 CQ。每臂输出实际包长和 WQE 数，可核验是否达到配置档位。

`summary.json` 含 KV-ready、整批最终 CQ、末波字节和 CQ 窗口；`transport_payload.csv` 含逐 Post 组、逐波和末波发送 AIV 的 WQE 数、最大包长、包数和 KV 字节。Perfetto 用 `v2_business_trace.json`，搜索 `All Score ready` 对齐后，查看 `First WQE` 和收尾 CQ。CQ 使用软件观察时标，有效吞吐包含提交和等待。

## 业务与 msprof 物理核轨迹

`v2_business_trace.json` 中每个逻辑 AIV 有一条轨道，跨波复用。展开同一 AIV 可查看 Score、Top2048、LIDU、WQE 和最后 CQ 观察。事件参数保留波次、原请求 ID、Post 组和 Q；`Top2048 active AIVs` 一条计数轨显示整个调用的并行度。

在已配置 KVAF、LIDU 和固定可见卡的 A5 容器中运行以下命令。终止 A/B 仍照常计时，额外的 msprof 回放默认只采 `independent_cq`。可重复指定 `--profile-arm`。

```bash
KVIP_WAVE_ITERATIONS=4 bash run_a5.sh --terminal-ab --msprof \
    --profile-arm global_posted --profile-arm independent_cq
```

- `AB_ROOT/v2_business_trace.json` 保存原计时用例的独立业务回放。
- `AB_ROOT/<arm>/v2_profiled_business_trace.json` 保存同一次 MSTX 诊断回放的业务轨迹。
- `AB_ROOT/<arm>/v2_hardware_trace.json` 和 `v2_hardware_blocks.csv` 使用 CANN Block Detail 和 `V6BlockPmu` 的物理核 ID 与 block 执行时间。硬件轨以首个 block 开始为零，业务轨以首个 Score 打点为零。
- `AB_ROOT/<arm>/msprof/` 保留原生 `msprof_*.json` 和 PipeUtilization 汇总。`summary.json` 记录每臂实测 AIC/AIV 覆盖。采集入口要求 AIC 32／AIV 64 完整覆盖，覆盖不足时保留部分轨迹并返回失败。

物理核轨显示 MIX block 生命周期。窗口级 MMAD、VF、MTE 指令区间依赖单独的指令采集。

已有业务结果可以原地读取并输出到独立目录。

```bash
python3 -B report.py "$AB_ROOT" --require-trace --output-dir "$AB_ROOT/trace-v2"
```

## W8 Post 尾部优化实验

保持 BS32、每波 4 请求、Score 核表 `32,28,28,24,24,24,24,18`、七个 Post 组、每 Jetty 两个在途请求信用。用此前 A5 的重请求前置场景做同口径消融，28 个轻请求名义 miss 5%，4 个重请求名义 miss 85%，重请求均位于 W4。

| 路线 | Post 归属 | 描述符准备 |
| --- | --- | --- |
| `heavy_first` | 原归属表 | 原路径 |
| `heavy_balanced` | 预测最后 CQ 的归属表 | 原路径 |
| `heavy_combined` | 与 `heavy_balanced` 一致 | Q0 提前加载首块描述符 |

规划器复用两条信用、每组 FIFO 和共享链路的模拟器。历史日志中的每请求 Get 数用于本实验的先验，运行时仍使用实际 Top2048 和去重结果。每个组按物理请求顺序处理，完成门槛和最终状态发布保持一致。观察最后 CQ、Score 结束积压和最长排队，分别核算归属和预加载的收益。

原路径在信用已满时本来就会先构建 WQE，再等旧 CQ。预加载路线将首块描述符从 GM 读入 Q0 的私有 UB，利用等待其他 Q 完成本地校验的机会。全组校验成功后才复用这块 UB 数据构建 WQE，CQ 信用回收和门铃仍走原路径。业务轨中 `WQE preparation envelope` 可能包含同组校验等待，`Wait in-flight CQ credit` 单列；首个门铃继续用 `First WQE` 标记。

```bash
python3 -B post_tail_plan.py
KVIP_WAVE_ITERATIONS=4 bash run_a5.sh --post-tail-ab --trace
KVIP_WAVE_ITERATIONS=4 bash run_a5.sh --post-tail-ab --msprof \
    --profile-arm heavy_first --profile-arm heavy_balanced --profile-arm heavy_combined
```

同卡稳定性验证可用默认 20 次迭代，再以 `--reverse` 反序执行。归属预测时长在 `summary.json` 的 `post_tail_model`，实测时长在各实验臂对应的 `kv_ready_p50_us`、`kv_ready_p95_us`。两类阶段时标及最后提交 sender 的明细在 `post_phase_diagnostics`。

## 固定 24／W4 五组／W8 七组

```bash
bash run_a5.sh --post-groups-ab --trace
```

该入口固定 BS32、Q4、H128K、R16K、miss 10%、seed 43，三路沿用相同请求顺序。每路默认预热 4 次、计时 20 次。可加 `--reverse` 反序执行。

| 路线 | Score AIC 核表 | 最终 Post AIV |
| --- | --- | ---: |
| `main` | `32,24,24,24,24,24,24,24` | 16 |
| `g5_w4` | `32,28,28,22,22,22,22,22` | 20 |
| `g7_w8` | `32,28,28,24,24,24,24,18` | 28 |

`AB_ROOT/summary.json` 包含 KV-ready、Score 结束时的 Post 积压和 CQ 尾部。逐组及逐波 KV 字节统计在 `AB_ROOT/transport_payload.csv`。`AB_ROOT/v2_business_trace.json` 可以用 Perfetto 打开，搜索 `All Score ready` 对齐三路。每个唯一 Get 为 656 B。逐组有效吞吐使用首个 q0 门铃到该组 CQ 观察的窗口。该区间包含等待与链路空档。每个 Score 波次展示搬运字节和 WQE 提交窗口。

可直接用同一脚本重导已有三路结果，原目录中的报告会保留。

```bash
python3 -B report.py "$AB_ROOT" --require-trace --output-dir "$AB_ROOT/post_transport"
```

有 CANN 的 `ub_*.csv` 时可加 `--ub-csv <文件>`。它生成一条独立时基的端口 RX/TX 时间轴。UB 采样最高 100 Hz，适合观察持续回放的链路吞吐。逐组的短时间区间由设备 WQE/CQ 打点计算。

复现 4–8 组离线扫描和两个中段扩组区间。

```bash
python3 -B sweep_post_groups.py --calibration post_curve_a5_snapshot.json
```

## Score 与 Post 联合规划

用 `--late-release --trace` 运行三路验证。基线、原 staged、联合候选分别编译，使用相同的 BS32／Q4／H128K／miss 10% 输入和校验。

| 路线 | Score AIC 配额 | Post 归属 |
| --- | --- | --- |
| `main` | `32,24,24,24,24,24,24,24` | 原 MR55 |
| `staged` | `32,28,28,24,24,24,24,24` | 原逐波取模归属 |
| `joint` | 内置标定数据当前选 `32,28,28,24,24,24,24,18` | 调用前按预计 CQ 完成时间分派 |

联合规划枚举 1,716 张核表，按 Score 发布时刻、每组启用时刻、Post 排队、两条 Jetty 信用及共享链路服务量估计整批完成时间。一个请求始终由同一组的四个 AIV 处理。后启用组可以处理已经就绪并预先分给它的请求。已提交的 Get 继续由原 Jetty 收尾。最低 Score 档为 16 AIC／32 AIV，对应 32 Post AIV。

使用你在 A5 提供的 BS32 诊断数据做拟合回放。24 和 28 AIC 档来自原两臂，26 用插值，16～22 用外推。共享链路速率基于拟合。结果为设备 tick 模型预测。

| 指标 | `main` | `staged` | `joint` 晚让核 |
| --- | ---: | ---: | ---: |
| 最后 Score | 330,395 | 322,399 | 336,065 |
| Score 结束时尚未 Post 的请求 | 8 | 12 | 7 |
| Score 结束 → 最后 Post | 62,670 | 159,088 | 44,688 |
| 最后 Post → CQ | 16,300 | 16,250 | 16,300 |
| 最终状态 | 424,722 | 513,094 | 412,410 |

三路使用 8,499 个唯一 Get。联合候选预测约比固定基线少 2.90%。18 AIC 档、28 Post AIV 以及约 2.90% 的收益待 A5 实测。只使用已标定区间时，模型的最佳收益只有 18 ticks，小于 6,000 ticks 的选择门槛，`--joint` 保留固定 24 AIC。

```bash
python3 -B joint_plan.py --experimental-late > joint-decision.json
bash run_a5.sh --late-release --dry-run --trace
KVIP_WAVE_ITERATIONS=4 bash run_a5.sh --late-release --trace
bash run_a5.sh --late-release --trace --reverse
```

可用 `KVIP_WAVE_JOINT_PLAN=/path/to/decision.json` 指定调用前生成的核表和归属。为重新标定，给 `joint_plan.py --calibration` 传入新版 JSON。可选的 `score_scale_by_aics` 接收各 AIC 档相对 24 AIC 的 `span`、`period` 实测比率，`path_get_per_ktick_by_active` 接收 1～8 个活跃组的聚合搬运速率。末轮调整既看 Score 时长，也看所有 Post 组的预计 CQ。

`AB_ROOT/joint_plan.json` 保存决策和模型结果，`summary.json` 保存 A5 实际计时、Score 结束时总积压、各组未开工数及最终 CQ。打开 `v2_business_trace.json`，用 `All Score ready` 对齐三路。联合候选的逐核标号来自设备实际 AIV 打点，Score 侧同时标出逻辑配对的 AIC。

## 原逐波分核对照

基线是 main 中 MR55 合入提交 `4f2624d87b174312e00cb8306eb0a09da1f9ddeb`。实验固定 BS32、Q4、H128K、32 heads、每波 4 请求、32 AIC／64 AIV。设备以一张不可变的八波计划执行，Score 核从高号向低号单向退出。每释放两组 MIX，启用一组 4 AIV Post。该组获得固定的逻辑 lane 和独占 Jetty。请求按确定规则绑定到下一波可用的 Post 组，最后一波使用最终组数。

首版通过外部曲线和上一步请求先验**在调用前**选择计划。调用内按表单向切换。首轮全量 Score，后续保留原有跨 Q 去重、WQE 信用、精确 Get 和完成语义。

## 配对用例

| 路线 | 配置 | 对照目的 |
| --- | --- | --- |
| main | 固定主仓原始算子二进制，首波 32，后七波 24 | 库上对照 |
| fixed | 计划入口，首波 32，后七波 24 | 拆开新组映射与计划入口的差异 |
| staged | 计划入口，默认 `32,28,28,24,24,24,24,24` | 同请求顺序下对照逐波让核 |
| bucket | 与 staged 使用相同核表，按先验调换请求 | 与 staged 配对，单独核算重排 |

报告按原始请求 ID 比较 Score、每 Q Top2048 选集、每请求精确 Get 集合和实际 Get 数。各臂还要通过已有 KV 内容、slot、映射及参考校验。工作量不一致时保留原始报告，自动拒绝计算该配对加速比。

## A5 容器

在宿主机拉取 MR56 源分支 `codex/lifetch-bs32-group16-exact-get` 和 `main`，将 MR56 checkout 放在共享目录。runner 从固定主仓对象生成独立的基线和候选构建，自动接入候选代码，两臂共用输入及校验适配。容器内使用已构建的 KVAF 与 LIDU。若未设置 `KVAF_SERVER`，脚本启动同容器临时 KVAF CPU 服务，退出时回收。

```bash
export KVIP_KVAF_ROOT=/path/to/built/KVAF
export KVIP_LIDU_ROOT=/path/to/built/KVIP/csrc/operators/lidu
export KVIP_A5_RESULTS=/path/to/shared/results
export KVIP_A5_DEVICE=0
cd tests/operators/lifetch/bs32_wave_plan
bash run_a5.sh --dry-run --trace
bash run_a5.sh --trace
```

先跑通时可以用 `KVIP_WAVE_ITERATIONS=4 bash run_a5.sh --trace` 缩短图内重复次数。

默认 miss10%、seed 43、每臂 warmup 4、iterations 20。可用 `KVIP_WAVE_MISS_PERCENT=20` 覆盖。加 `--reverse` 可反向执行。每次打印 `AB_ROOT`。其中 `summary.json` 给出同工作量下的 KV-ready p50/p95 和 Score ready、Post/commit 尾部。

`--trace` 另外生成 `AB_ROOT/v2_business_trace.json`，可用 Perfetto 打开。各臂下的 `*/cases/diagnose/miss10/case-b32/` 保留 `v2_timeline.json` 和 `v2_core_timeline.html`。Score 轨道使用 AIV 的分片开工与写回时标，并标明对应 AIC 逻辑配对。Post 使用逐 Q 的设备打点，组尾 CQ 和 commit 单独显示。`KVIP_A5_TRACE_TICKS_PER_US` 默认 1000，原始 tick 保留。Event 计时来自独立的无打点图回放。

`--late-heavy` 固定有偏负载，原始请求中前 24 行按 5% 播种，末 8 行按 25% 播种，名义总体 miss10%。执行顺序和输入身份分离，实际唯一 Get 以输出为准。

## 按实测曲线选档

将 `example-curves.json` 换成 A5 标定的实际曲线。每个 Score 档对应一组 4×128K 的波耗时。Post 用每行常数、每 tile 与每唯一 Get 的增量。路径和 Jetty 速率单位为唯一 Get token/µs，同一 payload 为 656 B/token。用混跑曲线配置速率，单独记录低负载 CQ 回收延迟、切换代价和最小收益门槛。用同一请求、同一层和缓存代次的 Get 历史生成 `unique_get_upper`。先验置信度较低时保留原序。

可用 `KVIP_WAVE_STAGE_PLAN=32,26,26,26,26,26,26,26` 测 26 AIC 档，将 26 改为 28 测 28 AIC。其余两档可从原生臂和固定臂读取。先用 0% 和 10% miss 扫描，再加 20% 对照。用 `rounds` 的 `start_at`、`ready_at` 观察各波 Score 时间，同时对照 `rows` 的 TopK、LIDU、WQE 和最终 CQ。波起止时间包含隔壁 Post 的竞争。拿到曲线后再用新一轮请求评估选档。

```bash
python3 -B select_plan.py --curves a5-curves.json --priors request-priors.csv \
  --permit-reorder > decision.json
KVIP_WAVE_DECISION="$PWD/decision.json" bash run_a5.sh --trace
```

选择器枚举 36 张合法单向表。若启用分桶，同时比较原序、重任务前置和分散前七波。所有请求和预测 Get 量守恒。模型按每 Jetty 两条信用、共享路径限速模拟排空。示例曲线和示例先验均为合成输入。

如需验证排序机制，可直接复用同目录的合成计划。

```bash
KVIP_WAVE_DECISION="$PWD/example-decision.json" bash run_a5.sh --trace --late-heavy
```

## 验证状态

本地 C++ 检查覆盖 36 张合法计划、分片边界和最终 Post 归属。CANN 9.1 完整算子已编译。独立 4 AIC／8 AIV 短仿真覆盖三波角色交接，通过 33 条设备标记。BS32 完整链、实际 URMA 和性能收益待 A5 验证。
