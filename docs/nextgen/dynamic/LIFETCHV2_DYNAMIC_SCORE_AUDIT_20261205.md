# LIFetchV2 非等长动态分核：代码审计与优化记录

**日期：** 2026-12-05  
**审计输入分支：** `work/lifetchv2-prefetch-runtime-20261205`  
**修复分支：** `work/lifetchv2-dynamic-opt-audit-20261205`  
**目标分支：** `main-nextgen`  
**审计范围：** Score 动态分片、Post AIV 资源预留、Producer/Consumer Ready 一致性、CPU Oracle 与 Benchmark 评估闭环。  
**不在本轮修改范围：** KVAF WQE/CQ 协议、URMA ABI、Prefetch Slot 生命周期、Resolver 和 TopK 语义。

## 1. 基线和分支关系

审计时输入分支相对 `main-nextgen` 领先 24 个提交，目标分支没有领先提交，合并基础一致。输入分支的 Prefetch P3 实现已经包含在修复分支中。

注意：此前 P3 文档记录的 A5 Device/Bridge 编译 PASS 对应早期提交 `76461b53dde871582e990de73511400aaf755a27`。本轮修改了 Score 调度头文件、AIC/AIV 调度调用点和 Host Oracle，因此旧编译记录不能作为本轮修改的编译证明。必须对修复分支最新 HEAD 重新运行 Host Contract 和 A5 Device/Bridge Gate。

## 2. 当前生产调用逻辑

### 2.1 Score Producer

`score.cpp::RunLifetchV2Core` 对每个 round 执行：

1. 从 `keyLengths` 读取每个请求的 S2 长度，并截断到 `history`。
2. 从 `queryLengths` 读取实际有效 Q 数量，并截断到4。
3. 调用 `OrderWeightedScoreRows`，以请求工作量稳定升序排列。
4. 根据当前 round 的 Score AIC 数量计算每个请求在每个 AIC 上的 S2 tile 区间。
5. 调用 `ScoreRange(row, begin, end)`。
6. AIV 完成自己的非空 ScoreRange 后发布 Ready Flag。

### 2.2 Post Consumer

`post_group.h::RunPost` 对每个请求：

1. 使用同一组 `keyLengths/queryLengths` 重建 WeightedScoreRow。
2. 计算本请求需要等待的 Producer Ready Mask。
3. 等待所有实际负责该请求的 AIV Producer 完成。
4. 执行 TopK、LIDU、WQE/CQ 和最终映射提交。
5. Prefetch 扩展路径继续沿用已有的 PostScoreChunk、QueueLedger 和 CQ 完成协议。

Producer 与 Consumer 必须使用完全相同的 row order、work model、alignment bias 和边界函数。否则 Ready Mask 可能与真实 Score Producer 不一致，导致等待错误或同步死锁。

## 3. 原有工作量模型

每个请求的估算工作量：

```text
tiles_i = ceil(min(keyLength_i, history) / 128)
activeQ_i = min(queryLength_i, 4)
work_i = tiles_i * activeQ_i
totalWork = sum(work_i)
```

当前分片粒度：

- 一个 Score Tile：128 tokens
- 分片对齐粒度：16 tiles，即 2048 tokens
- 每轮独立排序和切分
- 每个 AIC 在排序后的全局工作序列上取得一个连续工作区间
- 同一请求的边界由相邻 AIC 共同计算，避免间隙或重叠

该模型对当前 Q4 结构是合理的一阶计算量近似：ScoreRange 对一个请求的 S2 tile 执行其有效 Q 行计算。它没有把 Host/Device 固定开销、每个 ScoreRange 的初始化/事件同步成本以及 Prefetch 队列压力纳入主目标函数，因此不能仅凭模型宣称端到端最优。

## 4. 发现一：固定 Bias=15 可造成明显分片失衡

原实现按 round 选择 Bias：

| Round phase | Bias |
|---|---:|
| 0 | 8 |
| 1 | 0 |
| 2 | 15 |

原边界公式：

```cpp
snapped = (tileOffset + bias) / 16 * 16;
```

当 Bias=15 时，只要 tileOffset 非零且不足16的倍数，就可能向上跳到下一个16-tile边界。对于某些不等长请求组合，这会把较多工作集中到一个 AIC。

### 可复现模型反例

```text
batch = 12
batchPerRound = 4
round = 2
cubeCores = 32
postAivs = 8
scoreCores(round=2) = 28
history = 131072

本轮四个请求：
keyLengths = [8576, 38400, 80384, 82816]
activeQ    = [4, 1, 1, 1]
```

| Bias | 最大单核模型工作量 |
|---:|---:|
| 0 | 80 |
| 8 | 80 |
| 15 | 128 |

Bias=15 的最大单核工作量比最佳候选高60%。这是按当前 C++ 边界公式计算的 CPU 模型结果，不是 NPU 延迟数据。

### 修复

新增 `SelectWeightedScoreBias`，评估三个合法候选：

```text
candidateBias = {0, 8, 15}
```

候选排序规则：

1. 最小化最大单核模型工作量；
2. 最大值相同时，最小化各核工作量平方和；
3. 前两项相同时，最小化非空 ScoreRange 数量；
4. 完全相同时，优先保留原 round phase Bias。

该策略只在三个合法 Bias 中选择最优候选，不声称完成所有可能切分边界的全局最优化。它不改变 tile 对齐规则、ScoreRange ABI 或 Score 输出语义。

Score Producer 与 Post Consumer 均调用同一个选择函数，保证 Ready Mask 和真实分片一致。

选择函数同时预计算并返回每个 Core 的全局 cut target。Producer 复用当前 Core 的 begin/end target；Consumer 复用同一组 target 构造 Ready Mask，避免在每个请求、每个 Core 上重复执行 `totalWork * cut / cores` 除法，也进一步减少 Producer/Consumer 目标值不一致的风险。边界映射还针对 `activeQ=1/2/4` 使用直接或移位运算，只有 `activeQ=3` 保留除法，降低 Score Producer、Post Consumer 和 Bias 候选评估的整数除法开销。

## 5. 发现二：Post AIV 超过 round 可服务请求数时浪费 AIC

原逻辑：

```text
groups = postAivs / 4
reservedAIC = postAivs / 2
```

一个 Post group 对应一个请求的四个 Q lane。若 `groups > min(batch, batchPerRound)`，多余 group 在任何 round 都无法获得请求，但它们对应的 AIC 仍会从后续 Score round 中被预留。

例如：

```text
batch = 1
batchPerRound = 8
cubeCores = 32
requestedPostAivs = 60
```

原实现只有一个 Post group 能处理请求，却按30个 AIC 预留资源，后续 Score 只剩2个 AIC。

### 修复

```text
rows = min(batch, batchPerRound)
effectivePostAivs = min(requestedPostAivs, 4 * rows)
reservedAIC = effectivePostAivs / 2
```

`RoundSchedule::postAivs` 保存有效数量。Host Benchmark 也按有效数量创建 KVAF Worker/Jetty，并在报告中同时保留 requested/effective 数量。

这属于资源预算纠正：不改变请求数据、TopK、Prefetch 或传输协议，只避免永远不会被调度的 Post group 占用 Score 资源。

## 6. 代码改动清单

| 文件 | 修改 |
|---|---|
| `csrc/operators/lifetchv2/include/round_schedule.h` | 新增三候选 Bias 代价选择与共享 cut target；按 round width 限制有效 Post AIV；限制 Score AIC 数量不超过支持上限 |
| `csrc/operators/lifetchv2/op_kernel/score.cpp` | Score Producer 使用代价选择的 Bias |
| `csrc/operators/lifetchv2/op_kernel/post_group.h` | Post Consumer 使用同一 Bias 选择函数，确保 Ready Mask 一致 |
| `tests/operators/lifetch/experiments/lifetchv2_weighted_score_planner_oracle.cpp` | 增加 Bias 失衡反例和 Post group 预留测试；保留随机 Uniform/Mixed 与 Ready Mask 检查 |
| `tests/operators/lifetch/experiments/run_prefetch_host_contract.sh` | 将 Weighted Score Planner Oracle 纳入 Host Contract |
| `tests/operators/lifetch/support/v2_bench.py` | KVAF Worker/Jetty 数量按有效 Post AIV 数分配；记录请求数量和有效数量 |

## 7. 原有功能保护

本轮没有修改：

- `ScoreBindings` 224-byte ABI；
- `PrefetchBindingsExt` 128-byte ABI；
- URMA Entity / QueueState ABI；
- WQE 构造、SQ Producer、CQ Consumer 和 QueueLedger 协议；
- TopK 输入输出和 token 映射语义；
- Prefetch Slot 状态机及 CQ/Mapping Commit 门控；
- 原 `lifetch_v2_launch` Prefetch-OFF 入口。

动态分片仍通过同一 `ScoreRange` 执行；只改变合法边界候选的选择，以及不必要 Post group 的资源预留数量。

## 8. 新增验证

### CPU Oracle

- 原有 Uniform：2048 cases；
- 原有 Mixed：2000 cases；
- 新增 Alignment Bias 反例：round-2 Bias=15 的最大核工作量从128降至80；
- 新增 Post AIV cap：验证 B1/BPR8/请求60时有效数量为4，后续 Score AIC 从2恢复到30；
- Producer/Consumer Ready Mask 必须完全一致；
- Weighted 工作量必须守恒，不允许分片遗漏或重叠。

### CI

`run_prefetch_host_contract.sh` 现在会编译并运行 Weighted Score Planner Oracle。该脚本由 LIFetchV2 Prefetch Host Contract workflow 在 PR 到 `main-nextgen` 时触发。

**2026-12-05 最新 CI 结果：PASS**

- 最新代码验证 HEAD：`024bbda8bb87b0db6d86a7d6b5677448c59e0751`（包含共享 cut target 与小 Q 整数除法优化；随后文档更新再次触发并通过 CI）
- Prefetch ABI Contract：PASS
- Queue Ledger Model / Namespace：PASS
- Prefetch Policy Model：PASS
- Weighted Score Planner Oracle：PASS
- Alignment 反例：legacy max=128，selected bias=0，selected max=80
- 原有随机测试：Uniform 2048 cases、Mixed 2000 cases
- Benchmark Python Syntax：PASS
- A5 Gate Shell Syntax：PASS
- KVAF Direct AIV SQ-CQ Host Model workflow：PASS

### A5 Gate

本轮最新代码必须重新执行：

```bash
bash tests/operators/lifetch/experiments/run_lifetchv2_prefetch_runtime_a5_gate.sh
```

此前 Prefetch P3 分支在提交 `76461b53dde871582e990de73511400aaf755a27` 上有过 A5 Device/Bridge 编译通过记录，但该提交早于本轮 Score 调度改动，不能替代本轮最新代码的 CANN 9.2.1 Device AIC/AIV build、Bridge link 和 Prefetch launch symbol 检查。

### A5 首轮 BS1 Prefetch 运行结果（来自更新后的输入分支）

另一会话在输入分支 `work/lifetchv2-prefetch-runtime-20261205` 补充了 BS1 首轮实测。该数据来自本轮动态调度修改之前的 Prefetch P3 代码：

- Geometry：BS1 / Q4 / history=131072 / resident=16384 / 100% miss
- Seed=43，Prefetch rank start=1024，Prefetch budget=128
- Warmup=1，测量3次

| 指标 | Prefetch OFF | Prefetch ON |
|---|---:|---:|
| Fused Mean | 239.40 μs | 2799.89 μs |
| Fused P50 | 239.52 μs | 2798.35 μs |
| Fused P90 | 240.12 μs | 2814.15 μs |
| Fused P99 | 240.25 μs | 2817.70 μs |

Prefetch ON/OFF Fused Mean 比值约为 **11.70x**，增加约 **2560.49 μs**。这不是稳定的普遍结论（三次 replay 且有环境初始化警告），但已经构成明确的性能阻塞。

功能检查虽然通过，但控制台没有打印 admitted/completed 的具体计数；必须检查 `report.json` 和 `completed_timings.json`，确认 Prefetch 确实发生了正数 admission。原始记录还出现 `KVIP_ENV_FAILED` 环境提示，因此需要先建立干净环境再复测。

**决策：Prefetch 继续保持 opt-in，不允许作为生产默认路径；必须先定位约2.56ms额外延迟，并确认 admitted>0。** 该 BS1 结果不是本轮动态调度修复分支的验证结果；本轮修改后必须在同一 fixture 上重跑 OFF/ON。

完成 Host Contract、CANN 9.2.1 Device AIC/AIV build、Bridge link 和 Prefetch launch symbol 检查后，再运行相同 fixture 的 Prefetch-OFF/ON 与动态分片性能矩阵。

## 9. 尚未解决的最优性问题

本轮修复的是已证实的边界选择和资源预留缺陷，不等于完成全局最优 Planner。

仍需后续研究：

1. **跨 Round 全局分配：** 当前请求按输入顺序切分到 Round，各 Round 独立排序。若长请求集中在同一 Round，当前 Planner 不能把它们移动到其他 Round。
2. **固定开销模型：** 当前主工作量为 `tiles * activeQ`。需要用 A5 逐核时间线标定 ScoreRange 固定开销、AIC/AIV 同步和尾块成本。
3. **BatchPerRound 与 Post AIV 联合规划：** 当前由调用方提供 BPR/Post AIV。未来应以完整 Forward 的预计时间联合评估，而不是只优化单 Round Score。
4. **实际 NPU 收益：** 必须比较修改前后逐核 P50/P95、最大核完成时间、Score Ready 长尾、Post/CQ 尾部和完整 Forward 时间。
5. **Prefetch 重叠：** 当前 P3 是 PostScoreChunk 路径。需要独立确认 Prefetch 与后续 Round Score 的真实重叠比例，不能把提交 WQE 误认为已经完成数据预取。

## 10. 当前验收状态

| 项目 | 状态 |
|---|---|
| 输入分支和目标分支关系 | 已确认；另会话新增的 BS1 运行记录已纳入审计 |
| 源码逻辑审计 | 第一轮完成，跨 Round 全局优化仍待研究 |
| Bias 选择修复 | 已提交到修复分支 |
| Post AIV 预留修复 | 已提交到修复分支 |
| Producer/Consumer 同步逻辑 | 已同步修改并复用 cut targets |
| CPU Oracle 扩展 | GitHub Host CI PASS |
| Benchmark 有效 Worker 数量 | Python Syntax / Host Contract PASS |
| KVAF Direct AIV SQ-CQ Host Model | GitHub CI PASS |
| Prefetch P3 早期 A5 Device/Bridge 编译 | 早期提交 PASS；不代表本轮动态修改 PASS |
| Prefetch P3 首轮 BS1 运行 | 功能初步 PASS；性能严重回退，且 admitted 计数待核实 |
| 本轮最新 A5 Device/Bridge 编译 | 待重新执行 |
| 本轮最新 A5 Prefetch OFF/ON Runtime | 待同条件复测 |
| NPU 逐核负载与端到端动态分核收益 | 待执行 |
| Prefetch 生产默认启用 | 禁止，保持 opt-in |
| 合入 main-nextgen | 待性能阻塞定位和最新 A5 验收 |

**结论：** 当前修复是兼容性优先的调度优化。它消除了一个可复现的 Bias=15 负载失衡案例，并减少了无效 Post group 对 Score AIC 的资源占用。只有最新代码通过 Host/Device 正确性验证，并在 A5 上完成同条件性能对比后，才能批准正式合入。


## 11. 2026-12-07：迁移到 Prefetch R6 合入后的 main-nextgen

本次迁移不直接合并原 PR #8。原 PR #8 分支以旧基线 `e2451b6a` 为 merge-base，包含了旧版 Prefetch 运行时代码；最新 `main-nextgen` 已通过 PR #9 合入 Prefetch R6（`a6fd1266`）。因此本次只移植顶层动态调度审计提交 `6e7f7f32` 的必要变更，不覆盖 PR #9 的 Prefetch Runtime、Reservation Fusion、ABI 和 Queue/CQ 代码。

移植文件：
- `round_schedule.h`：三候选 Bias 评估、共享 cut targets、有效 Post AIV cap。
- `score.cpp`：Score Producer 使用统一 Bias 和预计算边界。
- `post_group.h`：Post Consumer 使用相同 Bias/cut targets 构造 Ready mask。
- `lifetchv2_weighted_score_planner_oracle.cpp`：Bias 反例、工作量守恒、Ready mask 与 Post AIV cap Oracle。
- `run_prefetch_host_contract.sh`：将 Weighted Score Planner Oracle 纳入 Host Contract。
- `v2_bench.py`：按有效 Post AIV 数配置 Jetty/Worker，并报告 requested/effective 数量。
- `.github/workflows/lifetchv2-prefetch-host-contract.yml`：监听动态调度头文件与审计文档变化。

未移植旧 PR #8 的 Prefetch Contract、Policy、Runtime、Host Launch、KVAF 及 URMA 文件，避免回退 PR #9 已合入的 R6 功能。

本次移植仍需在最新分支上重新运行 Host Contract、CANN 9.2.1 A5 Device AIC/AIV 编译与 Bridge link。原 PR #8 顶层提交的 GitHub Host Contract 与 KVAF SQ/CQ Host Model 均为 PASS，但 A5 最新代码编译尚无证据。Prefetch ON 曾记录到约 11.70x 的 BS1 初步回退且 admitted 计数待核实；这属于 Prefetch 性能验收阻塞，不应与本次动态 Score 正确性混为一谈。Prefetch 保持 opt-in。
