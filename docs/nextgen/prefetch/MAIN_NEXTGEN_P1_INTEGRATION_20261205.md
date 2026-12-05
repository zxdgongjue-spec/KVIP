# LIFetchV2 Prefetch on main-nextgen：P1 集成记录

- 日期：2026-12-05
- 目标集成分支：`main-nextgen`
- 当前研发分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 集成基线：`main-nextgen @ e04e0e322b9f27af110ddbb590acca60ed2b7e30`
- Prefetch 源分支：`experiment/lifetchv2-prefetch-dualpath-p0`
- 源分支快照：`ac4e494b5e30bf83ddda3d6bd7a0b51c30161189`
- 本文档性质：集成分支 P1 记录；不代表 Prefetch 生产功能已经完成或获准合入。

## 1. 本轮执行结论

已从 Prefetch 独立分支把 P0 ABI Contract、P1 Queue Cursor 和对应 Host Tests 移植到以 `main-nextgen` 为基线的新集成分支。

**移植时没有直接复制 Prefetch 源分支的整个 `post_group.h`。** 源分支与 `main-nextgen` 的该文件存在关键功能差异：源分支仍使用旧的 `ScoreRow / OrderScoreRows / ScoreBoundary`，而 `main-nextgen` 已经使用 `WeightedScoreRow / OrderWeightedScoreRows / WeightedScoreBoundary`。整文件覆盖会意外回退 NextGen Weighted Score 调度。

本轮只将 Queue Cursor 变量和状态转移替换移植到 `main-nextgen` 版本，并保留 Weighted Score 调度逻辑。

## 2. 分支关系与集成风险

- `main` 是上游同步基线，不是 NextGen / Prefetch 的最终集成目标。
- `main-nextgen` 当前包含 NextGen Weighted Score 调度迁移，合并基线为 `e04e0e322b9f27af110ddbb590acca60ed2b7e30`。
- Prefetch 源分支从 main 基线分叉；相对 main-nextgen 已发生分叉，不能直接把该分支整支合并。
- 当前集成分支从 main-nextgen 创建，按文件/逻辑选择性移植 P0/P1 变更。

### 2.1 必须保留的 NextGen 代码

`post_group.h` 必须保留：

- `WeightedScoreRow ordered[kMaxBatch]`
- `OrderWeightedScoreRows(...)`
- `WeightedScoreBoundary(...)`
- `activeQ` 与实际 Query 数量参与的工作量计算
- NextGen Post 端按同一 Weighted Score 排序和边界消费 Score Ready 的逻辑

本轮移植后已对文件内容做静态检查，要求上述符号存在，且不允许出现旧的 `OrderScoreRows` 调度调用。

## 3. 本轮移植的代码

### 3.1 新增 ABI Contract

`csrc/operators/lifetchv2/include/prefetch_contract.h`

定义独立的：

- `PrefetchWorkItem`
- `PrefetchProgressRecord`
- `PrefetchSlotRecord`
- `PrefetchQueueLedgerRecord`
- `PrefetchBindingsExt`

该 ABI 仍然独立于 Legacy `ScoreBindings`，不在本轮追加或重排旧结构字段。

### 3.2 新增 Queue Cursor

`csrc/operators/lifetchv2/op_kernel/urma/queue_ledger.h`

`lifetchv2_queue_detail::QueueLedgerCursor` 负责：

- 单调 SQ Producer Cursor：`nextSq`
- 已 Retire SQ Cursor：`retiredSq`
- 两批在途完成边界：`completionSqEnd[2]`
- 在途批次数和最老批次索引
- `OutstandingSq()`
- `ShouldStage()`
- `RetireOldest()`
- `CommitBatch()`

Cursor 仅在 Post Group 的 Q0 提交者上使用。Cursor 类型和 `kQueueRequestWindow` 常量均通过 `lifetchv2_queue_detail::` 显式限定，避免 `post_group.h` 在 `score.cpp` 匿名命名空间中 include 时发生命名空间查找错误。KVAF `UrmaQueueState` 仍然是跨 Invocation / Graph Replay 的权威队列状态。

### 3.3 Post Group 适配

`csrc/operators/lifetchv2/op_kernel/post_group.h`

保留原来的：

- `SubmitTerminalWqes()`
- `PublishStagedWqes()`
- `DrainQueue()`
- Q0 单一 WQE 提交者
- requestWindow=2 的两批 CQ 在途语义
- 原有 Final Miss 提交、完成和错误路径

只将原有局部变量替换为 Queue Cursor：

| 原局部状态 | Cursor |
|---|---|
| `nextHead` | `queueLedger.nextSq` |
| `retiredHead` | `queueLedger.retiredSq` |
| `completionHeads[2]` | `queueLedger.completionSqEnd[2]` |
| `pendingCompletions` | `queueLedger.pendingCount` |
| `oldestRequest` | `queueLedger.oldestPending` |
| pending 达到 2 | `queueLedger.ShouldStage()` |
| 计算在途 SQ 数 | `queueLedger.OutstandingSq()` |
| 回收最老 CQE | `queueLedger.RetireOldest()` |
| 发布批次后提交状态 | `queueLedger.CommitBatch()` |

**当前仍没有发送 Prefetch WQE。** 本轮是为后续 Prefetch / Final Miss 共用 Cursor 做结构准备，不改变原 Final Miss 业务行为。

### 3.4 新增 Host Tests

- `tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp`
- `tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp`
- `tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp`

分别验证 ABI 布局、Queue Ledger 状态模型和匿名命名空间 include 下的类型/窗口常量查找。

### 4.5 P2：Host Policy Oracle（候选、预算、Slot 状态）

新增：

- `tests/operators/lifetch/support/prefetch_policy_model.h`
- `tests/operators/lifetch/lifetchv2_prefetch_policy_model_test.cpp`

这是 Host-only Oracle，不包含 Device WQE、CANN Runtime 或 Host Launch 接入。它先把 Generic LI 策略语义和 V2 Queue Reserve 约束变成可测试的纯 C++ 契约。

**Candidate Union：**

- 按 Q0→Q3、每个 Query 内 TopK rank 顺序稳定扫描。
- 只把 `tokenToSlot[token] == UINT32_MAX` 的 token 视为未映射冷候选。
- 已映射到 resident slot 的 token 和已映射到 resident 之外 hot slot 的 token 都必须跳过；不能仅以 `slot < resident` 判断是否已缓存。
- 跳过 Prefetch / FinalMiss reservation bitmap 中已有预留的 token。
- 用 seen bitmap 做跨 Q 去重；超出 Candidate Capacity 时稳定截断。
- 候选 ID 越界或已有 Mapping Slot 越过 `slotCapacity` 时，整批 Candidate 输出作废，不向 Transport 暴露部分列表。

**Budget：**

`ComputeBudget()` 将 Generic LI `PrefetchAllowance` 的四类限额扩展到 V2：

`min(candidateCount, candidateCapacity, slotCapacity - slotsReserved, requestLimit - requestIssued, transportLimit - transportIssued, windowLimit, SQ free - finalFetchSqReserve)`

同时要求：

`additionalPrefetchBatches = max(0, requestWindow - finalFetchCqReserve - pendingPrefetchBatches - pendingFinalMissBatches)`

因此，已在途 FinalMiss 批次、已在途 Prefetch 批次和保留给后续 FinalMiss 的 CQ 容量都不能重复使用。Queue Poison 时准入量为 0；非法 SQ/CQ geometry 或超出窗口的 pending 状态直接判 invalid。

**Slot 状态闭环：**

`Empty → Reserved → Submitted → CqCompleted → MappingCommitted → Consumable`

- 不允许跳过 CQ 或 Mapping Commit 直接变成 Consumable。
- 每次状态推进都校验 Generation + Epoch + Expected State。
- CQ Error / Timeout / Queue Poison 将当前 Generation 中尚未 Consumable 的 Reserved / Submitted / CqCompleted / MappingCommitted Slot 标为 Failed。
- 已经 Consumable 的 Slot 和其他 Generation 的记录不被 Poison 清理误伤。

**验证：**

已在隔离 Linux C++17 Harness 对预算、候选过滤/去重、SQ/CQ Reserve、Generation/Epoch 状态门控和 Queue Poison 做 source-matched Host Smoke，结果 `PREFETCH_P2_POLICY_MODEL_SMOKE_PASS`。这不是 CANN Device 或 A5 验证；集成工作树中的仓库原生 P2 测试仍需重新编译执行。

统一执行四项 P0-P2 Host Contract：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_host_contract.sh
```

脚本会单独编译并运行 ABI、Queue Ledger Model、匿名命名空间和 Policy Model 四项测试；使用唯一临时输出目录，遇到非空自定义输出目录会拒绝覆盖。

## 4. 当前验证状态

本次远端源码移植后尚未在 A5 / CANN 环境执行编译。此前源分支曾有独立 Host Model 测试通过记录，但该历史结果不能代替当前集成分支复测。

| 验证项 | 状态 |
|---|---|
| 从 main-nextgen 创建独立集成分支 | 已完成 |
| P0 ABI Contract 移植 | 已完成 |
| P1 Queue Cursor 移植 | 已完成 |
| 保留 Weighted Score 调度 | 已做源码静态检查 |
| 三项 Host Contract 在集成分支重编译 | 待执行 |
| KVAF Direct AIV Runtime 定向构建 | 待执行 |
| KVAF 全量测试目标构建 | 之前因两个测试目标 namespace 错误失败，待隔离修复 |
| P2 Host Policy Oracle | 已新增 | Budget / Candidate Union / Slot Generation / Poison 模型；C++17 source-matched smoke PASS，仓库原生测试待在集成工作树复跑 |
| CANN Device 编译 | 待执行 |
| A5 Native + Prefetch Disabled 回归 | 待执行 |
| Graph Replay / SQ-CQ Error / Timeout 回归 | 待执行 |
| Prefetch Device WQE 接入 | 未实现 |
| Candidate / Resolver / Slot 状态闭环 | 未实现 |
| Tile Progress / 增量 TopK | 未实现 |
| Extended Host Launch ABI | 未实现 |
| NextGen + Prefetch 联合回归 | 未执行 |

## 5. Host Contract 复测命令

在集成工作树根目录运行：

```bash
set +e
set +u
set +o pipefail

ROOT="$(git rev-parse --show-toplevel)"
ROOT_RC=$?
if [ "$ROOT_RC" -ne 0 ]; then
  echo "STOP: ROOT_RESOLUTION_FAILED rc=$ROOT_RC" >&2
  exit 2
fi
OUT="$(mktemp -d /tmp/lifetchv2-prefetch-p1.XXXXXX)"
CXX="${CXX:-c++}"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp" \
  -o "$OUT/prefetch_contract"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp" \
  -o "$OUT/prefetch_queue_model"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp" \
  -o "$OUT/queue_ledger_namespace"

"$OUT/prefetch_contract"
"$OUT/prefetch_queue_model"
"$OUT/queue_ledger_namespace"

echo "PREFETCH_P1_HOST_CONTRACT_ALL_PASS"
echo "OUTPUT_DIR=$OUT"
```

这组测试通过后，仍然必须执行 CANN Device 编译和 A5 Native OFF 回归，才能证明 Cursor 重构未改变设备侧原生 Final Miss 行为。

## 6. Prefetch 最终功能尚需完成的部分

当前 P0/P1/P2 Host Oracle 不能视为完整 Prefetch。真正闭环还需要：

1. **WorkPlan / Progress Producer**：Native 和 NextGen 两种调度输出统一 Work Contract；Tile Progress 必须在真实 Score Tile 完成并完成内存可见性后发布。
2. **Candidate Engine**：从 ScoreTopK / `topk::LITopk` 的真实内部状态设计安全的增量 Snapshot / Export；不能把当前内部 16K Chunk 直接视作稳定 Candidate ABI。
3. **Prefetch Policy**：Candidate 去重、预算、Epoch / Generation、Prefetch 与 Final Miss 优先级，以及 Final Fetch SQ/CQ Reserve。
4. **Batch Ledger**：每批记录 Operation、Epoch / Generation、SQ/CQ 区间、Token / Slot 范围和状态，确保 CQE 可以准确完成或失效对应 Slot。
5. **Transport Adapter**：Prefetch 只调用现有 `SubmitTerminalWqes()` / `DrainQueue()`，不得新建独立 SQ Head 或 CQ Consumer。
6. **Resolver / Mapping Commit**：CQ 成功、Mapping 更新和可见性同步完成后，Prefetch Slot 才能变成 Consumable；Queue Poison 后所有相关 In-flight Slot 必须失效。
7. **Host Launch / Memory ABI**：扩展入口、Workspace 分配、Graph Replay Reset 与 KVAF Lease 生命周期一起冻结。
8. **NextGen 联合验收**：分别测试 Native/NextGen × Prefetch OFF/ON，验证正确性、Graph Replay、SQ/CQ 生命周期和端到端收益。

## 7. 合入策略

当前分支适合以 Draft PR 方式承载 P1 集成工作，供持续审查和后续追加提交；不应把它描述为完整 Prefetch 功能 PR。

最终合入 `main-nextgen` 的准入条件：

- 当前集成分支三项 Host Contract PASS；
- KVAF Direct AIV 生产 Runtime 定向构建通过；
- CANN Device 编译通过；
- Native + Prefetch Disabled 的正确性、Graph Replay、SQ/CQ 回归通过；
- Prefetch ON 路径的 WQE→CQ→Resolver→Mapping Commit 闭环通过；
- Native / NextGen 两种调度均有 Prefetch OFF/ON 联合回归；
- 性能报告同时给出 Prefetch 提前覆盖收益、额外 WQE/CQ/Host 开销、Final Miss 尾延迟及整体端到端指标；
- 更新最终交接文档并保留可回退的 Native OFF 路径。

**当前阶段结论：P0/P1 已选择性移植到 main-nextgen，且保留 NextGen Weighted Score；尚未实现或验证生产 Prefetch。禁止直接将源分支整支合并，也不应在上述 Gate 未通过前把 Draft PR 合入 main-nextgen。**


## 8. 当前远端集成状态（2026-12-05 最新）

- 集成分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 目标分支：`main-nextgen`
- 基线：`main-nextgen @ e04e0e322b9f27af110ddbb590acca60ed2b7e30`
- 相对目标分支：Ahead 29 / Behind 0
- 当前 Draft PR：[#4](https://github.com/zxdgongjue-spec/KVIP/pull/4)
- 当前功能边界：P0 ABI、P1 Queue Cursor、P2 Host Policy Oracle 已进入集成分支；尚未提交 Prefetch Device WQE。

PR #4 保持 Draft，不允许当作最终 Prefetch 合入。PR 的目标是 `main-nextgen`，不得改成 `main`。

### 下一步唯一优先级

先在目标 A5 工作树同步集成分支，然后执行：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_host_contract.sh
```

四项仓库 Host Contract 通过后，继续 KVAF Direct AIV Runtime 定向构建、CANN Device 编译和 A5 Native + Prefetch Disabled / Graph Replay 回归。此 Gate 通过前不接入 Prefetch Doorbell。
