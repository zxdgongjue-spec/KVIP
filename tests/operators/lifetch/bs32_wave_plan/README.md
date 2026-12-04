# MR55 BS32 逐波分核实验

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
