# BS32 QK bank credit 与跨窗等待

源码基线为 MR50 `f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad` 中的 MR49 原生融合路径。定位对象为 BS32、Q4、H128K、R16K、W4、miss 10%、32 AIC／64 AIV，预取预算和 rank 起点均为 1024。

## 已保存的 CANN 短测

候选将 BS32 Cold `ProcessVec1` 的 credit 发射点从 Score 写回指令之后移到 VF 最后一次读取 QK bank 之后。Score 和分类位图使用独立的输出 UB，继续沿用原 MTE3 fence、GM 进度和 Post 顺序。实验使用原生宽批参数，实际启动一个 MIX 组，Q4、H5632、R4096、W4，阈值预置。

| 短探针指标 | 原版 | 提前归还 | 变化 |
| --- | ---: | ---: | ---: |
| AIC 范围 | 13,636 tick | 13,102 tick | −3.92% |
| STARS 任务跨度 | 13,648 tick | 13,437 tick | −1.55% |
| 6,144 个 Cold Score、分类位图和窗口进度 | PASS | PASS | Score 和位图逐字节相同 |

复跑的两路均正常退出。首轮候选的 AIC 为 13,636 tick，STARS 为 13,682 tick，内核和读回完成后发生模拟器清理异常。复跑修正了两路共同的 host 清理顺序。当前只有一组完整配对。探针范围截止于 Cold Score、分类和进度发布，32 组并行、Service、预取和 KV ready 收益待 A5 验证。

## 现有跨窗流水

原生 BS32 每个请求占用一个 AIC，AIV0 处理 Q0/Q1，AIV1 处理 Q2/Q3。W0 使用 Resident Threshold 阶段已经算出的四份 TopK。阈值就绪后，两条 AIV 提前发送 W1 的两个 bank credit，AIV0 执行 W0 Post，AIV1 可以先消费 W1 的 QK。W1 和 W2 结束后，AIC 收回两条 AIV 的旧 credit 并分别确认，两条 AIV 再 prime 下一窗的 bank。这个过程发生在当前窗 TopK 和 Post 之前。 [ColdOwner、prime 与 drain](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer_large.cpp#L26)

```mermaid
sequenceDiagram
    participant C as AIC
    participant V0 as AIV0 Q0/Q1
    participant V1 as AIV1 Q2/Q3
    Note over C,V1: W1→W2 与 W2→W3 单请求
    C-->>V0: 确认当窗 bank 已收回
    C-->>V1: 确认当窗 bank 已收回
    V0-->>C: prime 下一窗 bank 0 和 1
    V1-->>C: prime 下一窗 bank 0 和 1
    par 下一窗首两 tile 与当窗 TopK
        C->>C: 可以填下一窗 tile 0 和 tile 1
    and lane0
        V0->>V0: Q0/Q1 TopK 与发布
    and lane1
        V1->>V1: Q2/Q3 TopK 与发布
    end
    V1-->>V0: 发布 slot5
    par lane0 继续提交当窗 Post
        V0->>V0: 收四份候选，去重，写 SQ，提交门铃
        V0-->>C: Post 后消费下一窗 tile 0，归还 bank 0
    and lane1 进入下一窗
        V1-->>C: 消费下一窗 tile 0，归还 bank 0
    and AIC 等待复用
        C->>C: tile 2 的 FIXP 需要两条 lane 的 bank 0 credit
    end
    C->>C: 复用 bank 0，发布 tile 2
```

两条 AIV 每窗先各自发布 TopK 元数据与候选。AIV0 在 `FinishPair` 等待 AIV1 的 slot5，随后单独执行 Post。AIV1 发布 slot5 后即可进入下一窗 Score。下一窗第 3 个 tile 首次复用 bank 0，两条 lane 中较晚归还的 credit 决定最早可用时间。credit wait 提交到 FIXP，实际反压还可能延伸到 L0C 复用。 [FinishPair 和 ColdOwner](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer_large.cpp#L395) · [ComputeMm1](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_cube.h#L158)

`ServicePredecessor` 发生在下一窗 Score 之后，保护候选筛选读取的上一窗覆盖位图与行状态，也保护共享 `locations` 的读写顺序。`Event.complete` 在状态、SQ 和门铃提交之后发布。传输完成由后续 CQ 确认。标准 BS32 长窗中，两条 AIV 在进入下一窗 TopK 前已经参与该窗 Score 的 credit drain，AIV0 此前已经结束前窗 Post。应把 predecessor 检查的可见性成本和下一窗起步的 credit 反压分开统计。 [前窗检查和元数据读取](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/large_window_pair.h#L5) · [覆盖位图读取](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/incremental_methods.h#L70) · [门铃与 complete](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h#L830)

## 按证据选择下一步

每个请求分别对齐 W0→W1、W1→W2、W2→W3。记录前窗两条 lane 的 TopK 完成、`WidePairWait`、Service Select／Build／SQ／门铃、下一窗 lane0/1 的首 tile Score 及第 3 个 tile 的 AIC credit 采样。第 3 个 tile 的源码采样用于对齐先后，配合 FIXP 指令轨迹或 PMU 判断真实硬件停顿。尾窗 credit drain 单列。

| 观测信号 | 首个单变量实验 | 数据和顺序约束 |
| --- | --- | --- |
| `WidePairWait` 可观，且 AIV0 结束自己的 TopK 后仍在等 lane1 | 把已有的 1 KiB Row 状态 MTE2 读提前到 lane0 的等待间隙，随后消费同一份快照，省去 Post 中重复读取 | 仅提前读取 Row。仍在 slot5 后读取四份 TopK 元数据和共享候选。Row 快照归单一 Post owner，先确认上一窗 Post 已完成。理论覆盖上限是等待与 DMA 耗时的较小值 |
| Pair wait 短，Post 长，且对应下一窗第 3 个 tile 的反压 | 分开比较 Select、WQE Build、SQ 写回和门铃，先缩短最长子阶段。若独立拆分 Post，再验证单一队列 owner 和实际跨窗净收益 | 保持候选顺序、预取预算、覆盖位图、映射、队列 credit、SQ 可见性及门铃顺序。上一窗的 `complete` 仍在提交后发布 |
| 上一窗 Post 已结束，下一窗 AIV 首次归还 bank 仍晚，且 `AivQueryMte2` 明显 | 在同一请求 AIV 的现有 UB 中复用 W1 的 Q 权重和 qScale，优先测 W2/W3 首 tile | 保持 W1 首次装载和就绪 fence。验证同一 AIV private UB 在 Score、TopK 和 Post 之间的生命周期，KScale 按原窗口装载 |

W0→W1 若主要等待 Resident Threshold，可独立测 W1 Q/K L1 提前装载，保留 MMAD、分类和预取的原阈值依赖。整链对照使用同卡正反序，校验 KV／Index、逐请求逐窗预取 WQE 与最终 Get，同时报告 LI23、MAC 周期占比和 KV ready。以上为下一步实验方案。 [Post 入口 Row 读取](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h#L621) · [首 tile Q 权重和 qScale](https://gitcode.com/CacheOS/KVIP/blob/f06808ce18d3c542ff8cf1c129dd8d9bb4ecafad/csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_vector.h#L808)

## A5 同卡验证

从已加载 CANN、配置好 `KVIP_KVAF_ROOT` 的 A5 容器执行。为 `KVIP_A5_DEVICE` 指定容器内可见卡号。脚本没有固定物理卡号。设置 `KVIP_A5_RESULTS` 可将结果保存在宿主机与容器共享目录。已有 `KVAF_SERVER` 时复用服务。未设置时各臂启动临时服务。

```bash
runner=tests/operators/lifetch/run_bs32_credit_ab_a5.sh
bash "$runner" --dry-run
bash "$runner" --short
bash "$runner"
bash "$runner" --pmu
bash "$runner" --trace
```

默认长用例为 BS32、Q4、H128K、R16K、W4、miss 10%、seed 43、预取预算 1024、rank 起点 1024。 `--short` 用 H16K、R4K，其他参数相同。

- 普通运行按原版、候选、候选、原版执行。每张图 4 个独立输入，预热 2 图，计时 5 图。报告中的终点为融合调用完成，包括 Terminal、KV 与 Index。
- `--pmu` 独立采集两臂的硬件时间线和 `PipeUtilization`。在 `LIFETCH_BS32_FUSED_REPLAY` 内对齐 Hot、LI23、Terminal，并从 `op_summary_*.csv` 取 LI23 的 AIC MAC、MTE 与 FIXP 数据。
- `--trace` 独立采集两臂的整链 msprof、逐核业务打点和 `bs32_cross_window.csv`。Perfetto 分别打开各臂 `timelines.txt` 所列的 `msprof_*.json` 和同目录的 `lifetch_business_trace.json`。业务轨迹包含源代码范围，MTE、VF 与 FIXP 的硬件周期使用 PMU 或设备指令轨迹确认。
- 各次运行打印 `AB_ROOT` 和 `SUMMARY`。KV／Index 校验必须通过。逐请求逐窗预取 WQE 与最终 Get 计数全部相同时才输出计时比值。

优化由 `KVIP_BS32_EARLY_CREDIT` 控制，CMake 默认关闭。A/B 入口为两臂使用独立构建缓存。跨窗部分提交了诊断，表中的跨窗改动是后续对照设计。

## W2 Post 换核与窗口扫描

长用例的早还 credit 真机正反序 p50 从 655.31／658.07 µs 到 658.09／660.65 µs。LI23 业务范围从 560.15 到 562.12 µs。两臂逐窗 WQE 和最终 Get 一致，这一轮未观察到加速。

新增默认关闭的 `KVIP_BS32_ROTATE_W2_POST`。BS32、W4 且启用双 bank 重叠的原生宽批路径，Post owner 从 W0–W3 的 `0/0/0/0` 变为 `0/0/1/0`。它与早还 credit 互斥。两路的 Q 分工、TopK、预取队列和上一窗 `Event.complete` 依赖一致。W2 由 lane0 发布自己的 TopK 就绪，lane1 等齐四份候选，再通过原 SQ 提交。Terminal 继续按请求汇合 CQ。

```bash
bash "$runner" --rotate-w2 --short
bash "$runner" --rotate-w2
bash "$runner" --rotate-w2 --trace
bash "$runner" --rotate-w2 --pmu
bash "$runner" --window-sweep --pmu
bash "$runner" --window-sweep
```

- `--rotate-w2` 的计时按原版、换核、换核、原版执行，保留逐请求逐窗 WQE 与最终 Get 对账。
- 换核 trace 校验 32 个请求每窗的实际 Post lane，并给出 W3 首次 VF 的 lane0−lane1 与双 lane 最晚时间。若 VF 滞后随 Post 换到 lane1，同时最晚首次 VF、LI23 和 KV ready 持平，可据此定位固定发单占核的影响。
- `--pmu` 读取同一设备和流上可唯一识别的 Hot→LI23→Terminal 图任务。保留任务 ID、各段耗时、MAC、MTE、FIXP 与原 `cube_utilization(%)`。按整个任务周期预算折算的 MAC 占比是该任务的 `aic_mac_ratio × cube_utilization(%)`。数据缺失或有多组候选时保留原始 CSV、报告状态。
- `--window-sweep` 固定原生分核和预取策略，两种实验开关均关闭。使用原规则按窗数计算单窗上限。扫窗数会改变预取时机和实际请求量，报告逐窗 WQE、最终 Get、任务时长及 MAC 占比。无打点模式补充各窗数的完整 KV ready p50。

BS32、H128K／R16K 的原生尺寸如下。W0 为 resident 窗，也计入总窗数。

| 总窗数 | Cold 窗数 | Cold token 数／窗 | 单窗预取上限 |
| --- | ---: | --- | ---: |
| W3 | 2 | 57,344／57,344 | 341 |
| W4 | 3 | 38,144／38,272／38,272 | 256 |
| W8 | 7 | 16,384 × 7 | 128 |

W3 使用总预算 1024 和每窗上限 341，三个窗口合计最多 1023 个候选。宽批 URMA 合成入口允许这个余数。

W2 总窗数按原预算会计算出单窗上限 512，超过当前校验上限 480。扫窗使用 W3 起步，以沿用现有预算计算。
