# NextGen LIFetchV2 功能集成与端到端 Planner 审计

日期：2026-12-07  
功能集成目标分支：`main-nextgen`  
功能集成 PR：[#9](https://github.com/zxdgongjue-spec/KVIP/pull/9)  
功能集成提交：`a6fd12667ba7b5694ed0d2407388be1b08c7b796`  
后续审计分支：`work/nextgen-e2e-planner-audit-20261207`

## 1. 阶段决策

本阶段正式调整研发顺序：

1. 先把 NextGen Prefetch 的功能实现、状态机、Reservation 融合和必要测试工具合入 `main-nextgen`。
2. Prefetch 保持 opt-in；功能合入不等于性能验收，也不代表默认开启或生产性能达标。
3. 在集成后的统一代码基线上，重新做 Score、动态分核、TopK、Post/LIDU、Prefetch、URMA/KVAF 的端到端分析。
4. 重新设计动态分核与 Post Group 分配策略，不能只优化 Prefetch 局部阶段。

本次 PR #9 已 squash merge。合入前的功能分支 HEAD 为 `1402079c8afc6c77b015f79a92fa3d5865c61b4b`；`main-nextgen` 当前合入提交为 `a6fd12667ba7b5694ed0d2407388be1b08c7b796`。

## 2. 已合入的功能范围

- Post-ScoreChunk Prefetch Runtime 及独立的 Prefetch Bindings Extension。
- Candidate Union、bounded admission、Slot Reservation、WQE Submit、CQ Completion 和 Mapping Commit。
- Remote Address 与 Slot Validation 融合为一次 Reservation 遍历。
- Reservation 失败类型和状态码映射。
- Prefetch Host/Source Contract、A5 runtime gate、设备侧诊断和计时工具。
- 保留原有 LIFetchV2 Prefetch-OFF 入口与路径。

### 2.1 兼容边界

- PR #9 的 18 个变更文件不包含 KVAF 主仓源码；不修改 KVAF 主仓。
- `ScoreBindings` 仍为独立的原有 ABI；Prefetch 通过单独的 `PrefetchBindingsExt` 传入。
- `PrefetchSlotRecord` 固定 64B，`PrefetchBindingsExt` 固定 128B。
- 不改变 KVAF URMA Entity / QueueState、WQE/CQ 传输协议。
- Prefetch-OFF 仍可走原有 `lifetch_v2_launch` 路径；Prefetch-ON 走 `lifetch_v2_prefetch_launch`。

## 3. 功能验证证据与剩余边界

### 3.1 已有 PASS 证据

- R6 Source Contract、Host Contract、Python Syntax、Shell Syntax：PASS。
- A5 pinned environment 下 KVIP / Bridge / OPP build：PASS。
- 三轮设备诊断，每轮 128 Candidates、128 Admitted、128 CQ Completed，Correctness PASS。
- pinned KVAF source snapshot 与 Patch 状态保持不变；R6 build guard 检查 `scripts/build.py` 的 dependency prepare 不会改写 pinned KVAF checkout。

### 3.2 尚不能宣称完成的项目

- 诊断结果包含 `scan_limited=true`。现有证据证明受预算约束的 128 候选前缀可正确处理，不证明整个候选空间已被穷尽扫描。
- 完整 Boundary / Stateful 回归仍需在合入后的 `main-nextgen` 基线上复跑。
- 非法地址、Slot 不足、队列错误/超时等异常路径仍需设备侧故障注入覆盖。
- R6 的 3 次测量迭代只用于筛查，不能作为最终性能验收；R5/R6 的完整统计、更多 Batch 和变长工作负载尚未完成。
- Prefetch 仍保持 opt-in；不得把当前功能 PASS 表述为性能 PASS 或生产默认开启。

## 4. 当前代码调用链（main-nextgen）

主要代码位置：

- `csrc/operators/lifetchv2/include/round_schedule.h`
- `csrc/operators/lifetchv2/op_kernel/score.cpp`
- `csrc/operators/lifetchv2/op_kernel/post_group.h`
- `csrc/operators/lifetchv2/op_kernel/prefetch_runtime.h`
- `csrc/operators/lifetchv2/op_host/launch.cpp`

### 4.1 Score AIC 动态分片

当前 `OrderWeightedScoreRows` 对每个请求计算：

\[
T_i = \left\lceil \frac{L_i}{128} \right\rceil, \qquad
W_i = Q_i \cdot T_i
\]

其中：

- \(L_i\)：请求的 key length，按 history 上限截断。
- \(Q_i\)：有效 Query 数，最多为 4。
- 128 tokens：Score S2 tile 粒度。

请求按 `W_i` 稳定升序排列，再按累计工作量把全局区间切给 Score AIC。每个 AIC 根据 `WeightedScoreBoundary` 映射到请求内部的 tile 边界，并按 16 个 tile 对齐。当前 `ScoreAlignmentBias(round)` 按 round 在 8、0、15 三个 phase 间轮转。

Score Producer 与 Post Consumer 使用同一套排序、Bias 和边界函数。Producer 在完成对应 ScoreRange 后发布 Ready；Consumer 根据相同边界判断哪些 Producer 必须等待，避免 Ready mask 与实际分片不一致。

### 4.2 Post Group / TopK

- 一个 Post Group 对应 4 个 AIV lane，分别处理 Q0–Q3。
- Q0 是 Group Leader，负责该请求组的 Prefetch Admission / 传输提交以及 FinalMiss 传输提交。
- 每个 Q lane 独立完成自己的 TopK。
- 四个 Q lane 通过 `TopKReady` 和 `PrefetchComplete` 状态进行组内同步。
- 当前 `groups = postAivs / 4`；Group 按 `local = group; local < n; local += groups` 的静态轮转方式分配请求。

### 4.3 Prefetch 与 FinalMiss

对每个请求，当前顺序为：

1. 等待该请求所需 Score Producer Ready。
2. Q0–Q3 并行完成 TopK，并发布 TopKReady。
3. Q0 Leader 调用 `RunPrefetchPostScoreChunk`。
4. Prefetch 根据 rank-major 顺序构造 cold candidate union，并按预算上限进行 bounded scan。
5. Reservation 遍历同时校验 Token、Remote Address、Slot 范围、当前映射、Pending 映射和 Victim 一致性。
6. 全部验证成功后才写入 pending reservation、unique token、destination、slot record 和 cursor。
7. Q0 提交 Prefetch WQE；组内发布 PrefetchComplete。
8. 四个 Q lane 识别已由 Prefetch 预留的 Token，再构造剩余 FinalMiss。
9. Q0 Leader 提交 FinalMiss WQE。
10. Group 完成 CQ Drain；四个 Q lane 汇总状态。
11. 只有传输成功的请求才执行 Victim Clear / Slot Install；随后 Finalize Prefetch Row 并发布最终状态。

Prefetch Reservation 不提前提交权威 `tokenToSlot / slotToToken` 映射；权威映射提交延迟到 CQ 成功之后。

## 5. 当前动态分核策略的局限

当前分核主要优化 Score 侧工作量，而不是全链路 makespan。

### 5.1 Score 模型仍是局部模型

`W_i = Q_i \cdot \lceil L_i/128 \rceil` 是 Score 工作量近似，不包含：

- 每个请求的 TopK 实际代价；
- Post Group 的请求队列长度和服务时间；
- Prefetch Candidate Scan、Reservation、WQE 和 CQ 成本；
- FinalMiss 数量、KV 传输量和 Mapping Commit 成本；
- Group 间同步、Ready 等待和 Queue Drain 长尾。

因此 Score 负载均衡更好，不一定代表端到端更快。

### 5.2 Alignment Bias 是固定轮转，不是 workload-aware 选择

当前 Bias 只按 Round 轮转 8 / 0 / 15，并没有根据当前请求集合模拟各候选 Bias 的实际分片结果，再选择最优者。对短长混合、稀疏 Query 和边界 Tile 组合，固定 phase 可能产生空分片或较大的最大核负载。

### 5.3 Post Group 数量和请求分配仍偏静态

当前 `MakeRoundSchedule` 使用调用方提供的 `postAivs` 计算 Score AIC 预算，没有按实际 Round 宽度将 Post Group 数量裁剪到有效请求数。

例如一个 Round 只有 1 个请求，但仍配置 4 个 Post Group 时，只有一个 Group 能获得请求，其余 Group 对该 Round 没有实际工作，却可能仍影响 Score AIC 预算。

当前 Group 以请求下标取模分配，不根据 TopK、Prefetch、FinalMiss 和传输成本预测 Group 工作量。长短请求组合可能造成 Post Group 长尾。

### 5.4 Prefetch 是 Post 流水线中的新增服务阶段

Prefetch 位于 TopKReady 之后、FinalMiss 之前。它可以与其他 Group 的 Score / Post 工作并行，但同一请求的四个 Q lane 会等待 PrefetchComplete；Prefetch 与 FinalMiss 还共享 Group Leader 的队列和资源预算。

因此 Prefetch 的收益必须看它是否减少后续关键路径上的 FinalMiss / KV miss 等待，以及是否引入 Queue Drain、CQ 等待或 Post Group 长尾，不能只看候选扫描或 Reservation 的局部耗时。

## 6. 端到端分析目标与测量口径

### 6.1 端到端目标

以实际 Graph Replay 为最终口径，联合评估：

- Full forward / operator graph latency：mean、P50、P90、P99。
- TPOT 与请求级长尾。
- Batch throughput / completed requests per second。
- Score AIC 最大负载、空分片数、Ready tail。
- 每个 Post Group 的请求服务时间、排队时间和 CQ tail。
- TopK、Prefetch、LIDU、WQE Submit、CQ Drain、Mapping Commit 的阶段耗时。
- Prefetch admission/completion、候选截断、scan_limited、FinalMiss 数量和 KV bytes。
- HBM / Slot 预算、SQ/CQ 水位和 Queue Poison / Error。

时间线中的 device ticks 必须结合实际 counter clock 转换，不能直接与微秒数据混用。

### 6.2 必须采用的对照

1. 同一代码、同一输入、同一 KV Residency、同一 miss rate：Prefetch OFF vs ON。
2. 同一输入：当前 Score-only Dynamic Split vs 新 Planner。
3. 同一 Score 分片：不同 Post Group 数量与分配策略。
4. 同一配置：不同 Batch、变长分布、Round 边界和 MTP Query 形态。
5. 所有对照保持设备、CANN、torch_npu、KVAF 服务、Graph Capture、Warmup、Iteration 和计时区间一致。

### 6.3 建议的验证顺序

**阶段 A：合入后功能回归**

- Prefetch OFF 原功能回归。
- Prefetch ON：All-hit、All-miss、Regular、Boundary、Stateful。
- Candidate scan 完整覆盖与受限前缀两种情形。
- Invalid Address、Insufficient Slots、CQ Error / Timeout、Queue Poison 故障注入。
- 重复 Graph Replay 与跨请求状态清理。

**阶段 B：建立端到端基线**

先关闭 Prefetch，使用统一输入建立 Score / TopK / LIDU / KVAF 的全链路基线。覆盖 BS 1、2、4、8、16、24、28、32 和长短混合请求。

**阶段 C：Prefetch ON/OFF 对照**

保持输入与 Residency 完全一致，逐步扫描 rank start、candidate/token budget、miss rate 和 Batch；评估节省的 FinalMiss 是否超过新增 Prefetch 与 Queue Drain 成本。

**阶段 D：Planner / 分核策略优化**

在 Prefetch OFF 基线上先优化 Score + Post 资源分配，再加入 Prefetch / KVAF 成本，避免多个变量同时变化。

**阶段 E：端到端验收**

以 P50/P95/P99、TPOT、吞吐和长尾为准；局部阶段变快但 Full Graph 变慢，不接受为优化成功。

## 7. 下一代联合 Planner 的候选方向

不再仅用单一 `W_i` 作为全链路目标。建议先建立分阶段成本向量：

\[
\mathbf{C}_i =
(C_{score,i}, C_{topk,i}, C_{prefetch,i}, C_{lidu,i}, C_{transport,i})
\]

其中各项通过设备计时数据拟合或校准，不先假设它们都与 Token 数线性相关。

Planner 对有限候选配置执行轻量模拟：

1. 选择 Round 宽度与有效 Post Group 数。
2. 按实际 Query / Sequence 元数据构造 Score 工作量。
3. 对合法 Alignment Phase 模拟每个 AIC 的分片边界和最大负载。
4. 按预测 Post 工作量模拟请求到 Group 的分配。
5. 估计 Prefetch 候选量、可用 Slot、SQ/CQ 预算和 FinalMiss 余量。
6. 计算 Score / Post / Transport 的并行关键路径和最大 Group 长尾。
7. 在资源与正确性约束内选择预计 makespan 最小的方案。

第一版不做无界搜索；先保留少量可解释候选（例如合法 Bias、Post Group 数、Round 宽度），并与真实设备计时回归校准。最终目标是减少端到端 makespan，而不是单独最小化 Score 总工作量或 Prefetch 时间。

## 8. PR #8 的处理

原动态 Score 优化 PR #8 仍然打开，但 PR #9 squash merge 后，PR #8 与更新后的 `main-nextgen` 已发生分叉，GitHub 当前报告 `mergeable=false`。

因此：

- 不直接合并 PR #8。
- 将其 Weighted Score Bias 候选评估、Post AIV Group cap、Oracle 和审计文档作为候选设计参考。
- 在本分支基于最新 `main-nextgen` 重新审计、移植或重写。
- 不把 PR #8 的局部 Score 优化直接等同于最终联合 Planner。

## 9. 本阶段结论

功能集成已经完成，Prefetch 可作为 opt-in 路径进入统一代码基线。下一阶段的核心不是继续局部压缩 Prefetch ticks，而是建立可靠的端到端基线，识别 Score / Post Group / Prefetch / FinalMiss / CQ 的真实关键路径，再设计联合动态分核 Planner。

在 Boundary / Stateful / 故障注入和大候选覆盖补齐之前，不宣称功能覆盖全面；在全图 P50/P95/P99、TPOT 和吞吐验证之前，不宣称性能优化完成。
