# LIFetchV2 NextGen Migration Guide

> 本文档是 KVIP `main-nextgen` 的阶段性研发指导与审计记录。它用于指导动态分核迁移、Prefetch 双会话协作、验证和后续上游同步；不是生产发布批准，也不表示所有功能已经合入。

- 更新日期：2026-12-05
- 集成分支：`main-nextgen`
- 上游同步分支：`main`
- 动态分核迁移工作分支：`experiment/lifetchv2-main-nextgen-migration`
- 已知迁移工作树基线：`4f2624d87b174312e00cb8306eb0a09da1f9ddeb`

## 1. 分支职责与集成原则

| 分支 | 职责 |
|---|---|
| `main` | 上游同步基线；不直接承载 NextGen 专属开发 |
| `main-nextgen` | NextGen 动态分核、Prefetch 与后续优化的唯一集成分支 |
| `experiment/lifetchv2-main-nextgen-migration` | 动态分核迁移开发工作分支 |
| Prefetch 开发分支 | 由另一会话独立开发，验证后合入 `main-nextgen` |

约定：

1. NextGen 专属功能先集成到 `main-nextgen`，不直接合入上游 `main`。
2. 上游 `main` 更新后，先将其同步到 `main-nextgen`，解决冲突并完成回归。
3. 动态分核与 Prefetch 两条工作流可以并行，但不能同时操作同一个工作树；集成时按提交顺序逐项合入。
4. 保留 LIFetchV2 原生路径作为基线/回退路径；NextGen 路径通过验证后再评估默认路径切换。
5. 不以 CPU Oracle 结果替代 NPU 正确性和性能证据。
6. 禁止在包含未提交研发修改的工作树上执行破坏性清理或重置。

## 2. 当前仓库状态与重要澄清

当前动态分核迁移工作树：

```text
/home/z00945955/kvip_dynamic_validation/worktrees/KVIP-lifetchv2-main-nextgen-migration-20261204
```

上次确认的本地分支和 HEAD：

```text
branch: experiment/lifetchv2-main-nextgen-migration
HEAD:   4f2624d87b174312e00cb8306eb0a09da1f9ddeb
```

该 HEAD 是当时的 LIFetchV2 `main` 基线；动态分核修改尚未形成提交。上次 `git status` 记录的修改为：

```text
M csrc/operators/lifetchv2/include/round_schedule.h
M csrc/operators/lifetchv2/op_kernel/post_group.h
M csrc/operators/lifetchv2/op_kernel/score.cpp
M tests/operators/lifetch/support/v2_bench.py
M tests/operators/lifetch/support/workloads.py
?? tests/operators/lifetch/experiments/lifetchv2_weighted_score_planner_oracle.cpp
```

因此，不能仅 Clone 远端的 `experiment/lifetchv2-main-nextgen-migration` 来获取上述修改：截至本文件编写时，该迁移分支尚未出现在远端分支列表，修改仍保存在上述本地工作树。必须先审计、提交并推送，或将该工作树中的提交合并/Cherry-pick 到 `main-nextgen`。

`main-nextgen` 已从 LIFetchV2 基线 `4f2624d87b174312e00cb8306eb0a09da1f9ddeb` 创建。创建分支不等于动态分核代码已合入；当前分支上的本指导文件也不改变这一事实。

## 3. 动态分核迁移内容

当前迁移的目标是在 LIFetchV2 原生算子框架内增加 NextGen 动态非等长 Score 分配与 Post 调度适配，并保留原生路径用于 A/B 对照。

主要修改点：

- `round_schedule.h`：Q-weighted Score Row 排序、累计工作量和合法 Tile 边界映射。
- `score.cpp`：Score Producer 侧动态分配接入。
- `post_group.h`：Post Group 调度/消费适配。
- `v2_bench.py`、`workloads.py`：测试工作负载和 benchmark 参数适配。
- `lifetchv2_weighted_score_planner_oracle.cpp`：CPU Oracle，用于验证算法模型。

当前 Weighted Score 模型按请求有效 Key 长度和实际 activeQ 估算工作量：

```text
tiles_i = ceil(min(K_i, history) / SCORE_TILE_TOKENS)
work_i  = tiles_i * min(activeQ_i, 4)
```

算法对请求工作量稳定排序，计算累计工作量，再把全局切点映射回合法 S2 Tile 边界并执行对齐。该模型仍需通过真实 NPU Timeline 和端到端测量确认收益。

## 4. 已有验证证据与状态

### M2-A：真实 NPU

已报告通过：

| 项目 | 结果 |
|---|---:|
| 场景 | BS16，1×128K + 15×4K |
| 正确性 | PASS |
| 采样次数 | 20 |
| NextGen 融合路径平均延迟 | 232.78 μs |
| Serial 平均延迟 | 352.20 μs |
| 平均延迟降低 | 33.91% |

此结果只覆盖 M2-A 指定场景，不代表完整 M2-B/M2-C 或生产负载验收通过。

### M2-B / M2-C：已执行，待证据复核

已生成目录：

```text
/tmp/lifetchv2-m2bc-20261204-193646/
```

证据归档：

```text
/tmp/lifetchv2-m2bc-evidence-20261204.tgz
SHA256 3d7e9022570b0fdd2c32b6b55bfcb541a66973b43cca3030ce47b3b5dc0698d9
```

归档含 bench/diagnose 的 `results.csv`、`summary.json`、`report.json`、Timeline JSON/HTML、`worker.log` 和配置文件。必须复核各 case 的进程退出码、正确性、采样数、延迟分布和 Timeline 后，才能分别给 M2-B/M2-C 标记 PASS/FAIL。仅有产物文件不等于测试通过。

### Weighted Score CPU Oracle

已记录输出：

```text
MODEL max_core_work baseline=1728 weighted=1152
LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS uniform_cases=2048 mixed_cases=2000
NOTE: CPU model only; not NPU latency.
```

CPU 模型覆盖 2048 组 uniform 和 2000 组 mixed case。该结果支持算法模型检查，不构成 NPU 性能结论。

### M2-D 源码审计材料

已采集完整源码审计文本：

```text
/tmp/lifetchv2-m2d1-6-full-audit.txt
1364 lines
SHA256 8609c08f033c6e9ee536db8b686fa4a6c8f3f97434e670020490fa42f5954758
```

审计范围包括生产 Diff、Score bindings、Host launch、Ready Reset Kernel 引用、Post state/trace/Ready allocation。审计记录需结合当前实际工作树再次核对，重点确认 Tensor shape/dtype/numel、state words 定义、Reset 写入边界、P16 Graph Lease 和 P16 NPU correctness。

## 5. P8 / P16 参数审计要点

源码参数化路径已审计到以下关系：

```text
lanes  = post_aiv_count
groups = lanes / QUERIES
```

资源按 lane 数配置，包括 KVAF Get/Put Worker、JettyBinding、WQE Template 和 Device lane 索引。每个 Worker 对应一个 Jetty。

当 `cubeCores=32` 时，已记录的调度预算关系：

```text
reserved = postAivs / 2
schedule.scoreCores = cubeCores - reserved
ScoreCores(0) = schedule.scoreCores + postAivs / 2
```

| 项目 | P8 | P16 |
|---|---:|---:|
| `schedule.scoreCores` | 28 | 24 |
| 首轮 `ScoreCores(0)` | 32 | 32 |
| 首轮 Score AIV Producer | 64 | 64 |
| 后续轮 Score AIV Producer | 56 | 48 |
| `FirstPostVector()` | 56 | 48 |
| Post Groups | 2 | 4 |

单轮 BPR=16 时，P8/P16 首轮都使用 64 个 Score AIV Producer；多轮时后续轮预算不同，需单独评估。P16 源码参数化不等于 P16 Graph Lease 和 NPU 正确性已经通过。

## 6. 双会话职责边界

**动态分核会话负责：**

- Weighted Score / ScoreRange 算法与调度；
- Score Producer 和 Post Group 适配；
- Host Planner/launch 相关审计；
- M2-B/M2-C/M2-D 验证与分析；
- P8/P16、Q-weighted mixed Query 验证；
- 动态分核代码提交到 `main-nextgen`。

**Prefetch 会话负责：**

- Generic LI Prefetch 传输协议复用；
- WQE/CQ/Resolver/Service 生命周期适配；
- Prefetch 独立 Host/Device 合同与 NPU 验证；
- Prefetch 代码和审计记录提交到同一个 `main-nextgen`。

动态分核会话不新增第二套 Prefetch Service、CQ Consumer 或 Prefetch 协议。双方集成前必须核对共同基线、文件重叠和提交依赖。

## 7. 下一阶段执行顺序

1. **复核 M2-B/M2-C**：解析归档内所有 summary、report、CSV 和 Timeline；明确 PASS/FAIL，不根据文件存在推断通过。
2. **完成 M2-D 源码审计**：核对 Ready Mask/Reset 生命周期、Producer 发布顺序、Consumer acquire/wait、Post Group 调度和内存边界。
3. **P8/P16 参数对照**：先做资源/Graph Lease 预检，再在独占或空闲设备上做 correctness 与性能对照。
4. **Q-weighted 混合 Query 验证**：覆盖不同 activeQ 组合及长短请求混合，检查正确性、Score 分布和 Post 长尾。
5. **Post 调度方案评估**：若仍有明显队头阻塞，再设计 Ready-aware、短请求优先或 Work Stealing；先 CPU 模型和独立实验，不直接叠加生产改动。
6. **动态分核提交**：确认 Diff、测试、日志和审计文档后提交迁移代码，并合入 `main-nextgen`。
7. **Prefetch 集成**：另一会话完成独立审计和验证后，将其提交合入 `main-nextgen`，处理接口冲突并执行联合回归。
8. **M5 正式验收**：原生 V2 与 NextGen Weighted V2 在相同输入、独占设备、至少三个独立运行块上直接 A/B；报告 correctness、p50/p95、端到端耗时和 Timeline。
9. **生产路径切换评估**：仅在 M5 达标、回退路径明确、Prefetch 联合验证通过后进行。

## 8. 提交与审计要求

每个实质里程碑至少保留：

- Git branch、HEAD、工作树状态和完整 Diff；
- 编译命令、编译日志、测试命令及退出码；
- NPU 型号、设备号、CANN、torch_npu、KVAF 版本；
- 输入 workload/config、warmup/iteration、正确性结果；
- 原始 CSV/JSON/Timeline/worker log；
- 性能统计方法和对照基线；
- 已知问题、未覆盖范围、回滚方式。

更新本文件时保留历史状态和日期，避免把“已执行”“源码已具备”“CPU Oracle PASS”和“NPU PASS”混为一谈。
