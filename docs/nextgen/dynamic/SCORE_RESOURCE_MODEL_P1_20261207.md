# LIFetchV2 Dynamic Score：AIC/AIV 三维资源模型与 Phase 1 实施记录

**日期：** 2026-12-07  
**基线：** `main-nextgen@03fde9ee263356cd270e5cb0a081bbedf569d508`  
**研发分支：** `experiment/main-nextgen-score-resource-model-p1-20261207`  
**范围：** 第一阶段动态分核；不修改 Prefetch Runtime、URMA、KVAF、TopK 语义或既有 ABI。

## 1. 当前实现事实

当前生产路径已经具备：

- `RoundSchedule`：BatchPerRound、Score AIC 和 Post AIV 资源划分；
- `OrderWeightedScoreRows`：按 `tiles × activeQ` 稳定排序；
- `WeightedScoreBoundaryAtTarget`：按 128-token Tile 和 16-Tile Alignment 生成 ScoreRange 边界；
- `SelectWeightedScoreBias`：在 Bias={0,8,15} 中选择最大标量工作量较小的候选；
- `score.cpp::RunLifetchV2Core`：Score Producer 执行 ScoreRange 并发布 AIV Ready；
- `post_group.h::RunPost`：重建同一 Planner 结果，构造 Producer Ready Mask 并等待后执行 TopK/Post。

Producer 与 Consumer 必须继续使用同一排序、边界、Bias 和 Ready 规则。任何候选算法都必须在 Host Oracle 中验证两侧掩码完全一致。

## 2. 关键架构事实：分配单元是 AIC + 配套 AIV0/AIV1

在当前 Kernel 中，AIV block 通过 `block / 2` 映射到对应 AIC。每个 AIC 配套两个 AIV：

- AIC 执行 `ComputeMm1`；
- AIV0/AIV1 执行 `ProcessVec1`；
- 三者对同一个 `ScoreRange(row, begin, end)` 协作；
- AIC 与两个 AIV 通过 CV/VC CrossCore Event 同步。

因此当前架构不能把 AIC、AIV0、AIV1 当作三个可以独立分配不同 ScoreRange 的资源池。**正确的调度粒度是一个 AIC + 两个配套 AIV 的执行三元组**；Planner 为该三元组分配 Range，同时估算三条执行路径的资源需求。

## 3. Arch35 几何工作量

当前配置：

- `gSize=32`；
- `S1_BASE_SIZE=4`；
- `M_BASE_SIZE=128`；
- `S2_BASE_SIZE=128`；
- Score 输出类型为 `uint16_t`。

实际 S1 行数为 Q 时：

\[
M_{actual}=32Q
\]

AIC 的 M 维按 64 对齐，因此：

\[
W_{AIC}=M/64=\lceil Q/2\rceil
\]

AIV 将 Query 行拆成两半：

\[
W_{AIV0}=\lceil Q/2\rceil,\quad
W_{AIV1}=\lfloor Q/2\rfloor
\]

每个完整 S2 Tile 的 Score 输出字节：

\[
W_{out}=Q\times128\times2
\]

| activeQ | AIC M | AIC M/64 | AIV0 行 | AIV1 行 | 输出字节/Tile |
|---:|---:|---:|---:|---:|---:|
| Q1 | 64 | 1 | 1 | 0 | 256 |
| Q2 | 64 | 1 | 1 | 1 | 512 |
| Q3 | 128 | 2 | 2 | 1 | 768 |
| Q4 | 128 | 2 | 2 | 2 | 1024 |

对一个包含 N 个 Tile 的请求，几何特征向量为：

\[
\vec W(N,Q)=(
N\lceil Q/2\rceil,\;
N\lceil Q/2\rceil,\;
N\lfloor Q/2\rfloor,\;
NQ\cdot128\cdot2)
\]

其中前三项分别是 AIC M/64 单位、AIV0 行工作量、AIV1 行工作量；第四项是 Score 输出字节。

**注意：** AIC 与 AIV0 的几何计数在当前配置下共线，不能仅凭这组计数回归出独立的 AIC/AIV0 时间系数。必须结合 A5 逐核 Trace、硬件利用率或受控微基准校准。AIV1、输出写回、Key Scale 加载和同步成本也不能被忽略。

## 4. 当前 Q×Tile 模型的准确定位

当前：

\[
W_{old}=NQ
\]

它表示所有 Query 的总 Vector 行工作量，是有价值的 Baseline；但它不是单个 AIC+AIV0+AIV1 三元组的关键路径工作量。

在当前几何下，单 Tile 的计算瓶颈候选更接近：

\[
W_{pair}=N\lceil Q/2\rceil
\]

但不能据此直接替换当前 Planner，因为 Q×Tile 与 Pair Geometry 会改变 AIV1 和输出字节在各核之间的分布。哪一个更快取决于 AIC/AIV 服务速度、AIV1 实际负载、HBM 写回带宽、ScoreRange 固定开销和同步成本。

本分支新增 CPU Oracle 会明确输出这些资源向量，验证不同候选之间的总 AIC/AIV/输出工作量守恒，并保留一个可复现混合 Q/K 案例展示每核峰值资源和 Range 数量的权衡。该 Oracle 不是 NPU 延迟证明。

## 5. Score 可见长度的建模边界

当前 `score.cpp` 从 `queryLengths[row]` 获取 Row 级 activeQ，从 `keyLengths[row]` 获取 Row 级 Score 历史长度，并把这两个值传入 `ScoreRange`。

`queryEnds[row*4+q]` 当前用于 Post 阶段限制对应 Query 的 TopK 可见范围；它不会让 Score Producer 对每个 Query 使用不同的 S2 Range。因此本阶段的 Score 工作量应以 **Row 级 activeQ + Row 级 keyLength** 建模，不得把 Post 的 per-Q Visible 截断误认为 Score 已按每个 Query 缩短计算。

## 6. 本次实现内容

1. 在 `round_schedule.h` 增加无状态 `ScoreResourceWorkForTiles` 几何特征计算；不接入生产调度，不改变任何分片结果。
2. 扩展 Weighted Score Host Oracle：
   - 验证 Q1/Q2/Q3/Q4 的 AIC/AIV0/AIV1 几何；
   - 验证输出字节数；
   - 对同一混合 Q/K Fixture 比较现有 Q×Tile 与 Pair Geometry 候选的每核资源向量；
   - 明确输出候选的 AIC/AIV1/输出写回权衡。
3. 扩展 V2 synthetic benchmark 的 `--active-q-per-row`，让 A5 可以在固定 Q4 张量形状下构造每 Row Q1/Q2/Q3/Q4 组合，并继续执行 TopK、LIDU、URMA 和映射正确性检查。
4. Native MTP 参考 Fixture 改用 Row 级 active Q 的累计边界，并只验证有效 Query 的输出；Q4 默认行为保持不变。

## 7. 本阶段不做的事

- 不把 Pair Geometry 设置成默认 Planner；
- 不修改 `SelectWeightedScoreBias` 当前生产行为；
- 不改变 128-token S2 Tile；
- 不改变 16-Tile Alignment；
- 不跨 Round 重排请求；
- 不将 AIC/AIV0/AIV1 当作可独立分配的三个资源池；
- 不修改 `ScoreBindings` 224-byte ABI；
- 不修改 `PrefetchBindingsExt` 128-byte ABI；
- 不修改 Prefetch、URMA、QueueLedger、KVAF；
- 不引入联合 Score+Prefetch Planner。

## 8. A5 验证矩阵

先固定：

- CANN 9.2.1；
- Ascend 950DT；
- 相同 NPU、KVAF、OPP/Bridge、Batch、Key Length、Mapping、Payload；
- Prefetch OFF；
- S2 Tile=128；
- Alignment=16。

最小 activeQ 矩阵：

| Fixture | activeQ |
|---|---|
| Q1 | [1,1,1,1,...] |
| Q2 | [2,2,2,2,...] |
| Q3 | [3,3,3,3,...] |
| Q4 | [4,4,4,4,...] |
| Mixed | [4,1,2,3,1,4,2,3,...] |

Key Length 至少覆盖短/中/长混合，例如 4K、16K、32K、64K、128K；长度必须满足当前 TopK 和 128-token 对齐契约。再构造长短请求在不同 Row 位置的排列。

新增合成输入参数示例（BS8，Q/K 同时变长）：

```bash
python3 tests/operators/lifetch/test_lifetch.py diagnose \\
  --operator lifetchv2 --batches 8 \\
  --key-lengths 131072,65536,32768,16384,8192,4096,65536,131072 \\
  --active-q-per-row 4,1,2,3,1,4,2,3 \\
  --prefetch-tokens 0 --miss-percent 100 \\
  --level 3 --warmup 4 --iterations 20 \\
  --output /tmp/lifetchv2-score-resource-mixed-q
```

每个样本记录：

- 每个 AIV Producer 的 Score start/end/Ready；
- Row Score Ready；
- AIC/AIV 逐核 Trace（若 msprof 可用）；
- AIC M/64、AIV0、AIV1 资源几何；
- Score 输出字节；
- ScoreRange 数；
- Score P50/P90/P95/P99；
- 完整 Fused P50/P90/P95/P99。

诊断 Trace 与正式计时分开；初筛 warmup=4、iterations=20，入围候选至少 3 个独立 Run、每个 Run measured iterations≥50，OFF/候选交替 AB/BA。

## 9. 决策门

只有在 A5 数据证明 Pair Geometry 或 Hybrid 候选能稳定改善 Score 完成时间，且没有不可接受的输出写回、AIV1、Range 启动和尾延迟回退后，才允许把新候选接入生产 Planner。

如果不同 workload 的瓶颈不同，则保留多候选和实测/校准代价裁决；不能凭一个合成 Fixture 宣称全局最优。

**本阶段交付目标：先让 AIC/AIV 资源需求可计算、可观测、可比较；生产调度策略的切换必须由 A5 数据决定。