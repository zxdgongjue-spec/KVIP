# LIFetchV2 SQ/CQ 故障恢复与 Mapping Commit 审计

> 日期：2026-12-05  
> 基线：KVIP main-nextgen，PR #4 / #5 已合入  
> KVAF：54b5fd0b4703ed849467f357cfaca9f499236798  
> 状态：静态代码审计完成；生产代码尚未修改；等待最小 diff 审核与 A5 验证。

## 1. 执行摘要

KVAF Direct AIV SQ/CQ CPU Host Model 已在 GitHub Actions #47508822768 与 PR #5 Check #47508990376 通过，覆盖 CQ Error、CQ Timeout、Queue Poison 和 Multi-FE Transport Mapping。

继续审计 KVIP main-nextgen 的 Native FinalMiss 路径时，发现一个比 Host Model 编译更重要的状态一致性风险：

**当前 post_group.h 在最终 CQ Drain 成功之前，已经调用 ClearLiduVictims() / InstallLiduSlots() 更新权威 tokenToSlot 与 slotToToken 映射。** 但 lidu.h 对这两个 helper 的注释明确要求：只能在队列完成写入该行所有 KV destination 后调用。

如果 CQ Error / Timeout 发生，当前代码会 Poison Queue 并报告 TransportFailure，但在该 kernel 路径内没有回滚已经写入的映射。若调用方复用同一组映射 buffer，失败 token 可能被下一次 PrepareV2Misses() 识别为已驻留，从而绕过 Miss / Fetch；尤其是全命中路径不会进入 unique > 0 分支中的 Queue Poison 检查。

这是当前 main-nextgen 已存在的 FinalMiss 错误恢复风险，**不是 PR #4 Queue Cursor refactor 引入的回归**。PR #4 前的 e04e0e3 基线在相同位置也有提前映射更新。它必须在启用 Prefetch Doorbell 前解决或明确证明调用方会丢弃失败映射。

## 2. 源码证据

### 2.1 Mapping helper 的明确契约

文件：csrc/operators/lifetchv2/op_kernel/lidu.h

ClearLiduVictims() 与 InstallLiduSlots() 直接写入：
- tokenToSlot
- slotToToken

该文件注释说明：

> The caller runs them only after the queue has finished writing all of this row's KV destinations.

因此它们是 Mapping Commit 操作，不应在 WQE 仅提交、CQ 尚未完成时执行。

### 2.2 当前 Post Group 的实际顺序

文件：csrc/operators/lifetchv2/op_kernel/post_group.h

当前代码顺序：

1. 四个 Q lane 完成 Validate 同步。
2. Q1/Q2/Q3 在约第 340–346 行先调用 ClearLiduVictims() 和 InstallLiduSlots()。
3. Q0 在约第 347–382 行执行 SubmitTerminalWqes()，并可能提交或暂存 WQE。
4. Q0 在约第 392–397 行再次执行 Mapping 更新。
5. 所有 Row 完成 Posted 同步。
6. 最后才在约第 414–415 行调用终端 DrainQueue()。
7. CQ Error / Timeout 发生时，在约第 417–420 行设置 queue->poisoned 与 queue->last_error。
8. 最终 RowStatus 在约第 425–448 行汇总错误。

所以 Mapping 写入发生在最终 CQ Drain 之前。

### 2.3 Doorbell 提交不等于 CQ 完成

文件：csrc/operators/lifetchv2/op_kernel/urma/post.h

- RingPost() 更新 sq_producer_index 并写 SQ Doorbell。
- SubmitTerminalWqes() 通过 RingPost() 发布 WQE。
- 该路径本身没有等待对应 CQE。

文件：csrc/operators/lifetchv2/op_kernel/urma/completion.h

- DrainQueue() 才负责读取 CQE、推进 cq_consumer_index 和更新 CQ Doorbell。
- CQ Error / Timeout 通过 CqDrainResult.error 返回。

因此，SubmitTerminalWqes() 返回不能作为 Mapping Commit 的成功条件。

### 2.4 Graph Replay / 映射生命周期

文件：csrc/operators/lifetchv2/op_kernel/score.cpp

lifetch_v2_reset_ready() 重置：
- Ready flags
- Post state
- pendingSlots

它没有重置：
- tokenToSlot
- slotToToken

文件：tests/operators/lifetch/support/v2_bench.py

测试的 reset() 显式将 mapping 和 inverse 拷贝回初始状态；Stateful retained-cache replay 则刻意不执行该 reset，以验证 Mapping 跨 Replay 保留。

这说明 Mapping 生命周期独立于 Queue Ready / Pending reset，不能假设 Graph Replay 会自动回滚失败 Mapping。

## 3. 故障影响路径

假设 token T 原本未驻留，当前调用为它分配 slot S：

1. PrepareV2Misses() 将 T 识别为 Miss。
2. PackUniqueLocal() 在 pendingSlots 中构建候选与 slot 分配。
3. EmitV2Slots() 生成输出 slot。
4. 当前代码提前执行 InstallLiduSlots()，写入 tokenToSlot[T] = S 和 slotToToken[S] = T。
5. WQE 已 Doorbell，但 CQ 最终 Timeout 或 Error。
6. Queue 被 Poison，RowStatus 返回 TransportFailure；Mapping 没有在本 kernel 内回滚。
7. 如果调用方继续复用相同 Mapping buffer，下一次 PrepareV2Misses() 可能把 T 识别为 Hit，不再产生 Miss。
8. 因为 unique == 0，当前 Q0 的 queue->poisoned 检查不会触发；后续可能从尚未成功写入的 slot 读取 KV。

**风险等级：High / 阻塞 Prefetch Doorbell。** 当前证据证明代码顺序不符合 helper 注释契约；是否已经影响具体生产调用，还需要核对上层在 RowStatus 失败后是否保证丢弃或重置 Mapping buffer。

## 4. 与 PR #4 的关系

通过对比 PR #4 合入前基线 e04e0e322b9f27af110ddbb590acca60ed2b7e30 与当前 main-nextgen：

- 提前 Mapping 更新的两个代码块在 PR #4 前后均存在。
- PR #4 只将局部 SQ/CQ 游标变量替换为 QueueLedgerCursor。
- PR #4 没有引入上述 Mapping Commit 顺序。

因此：
- 不回滚 PR #4。
- 将此项作为既有 Native FinalMiss 故障恢复问题，在后续 Prefetch Runtime 分支单独修复。
- 在修复与验证完成前，不启用 Prefetch Doorbell。

## 5. 建议的最小修复方向（尚未应用）

目标：Mapping Commit 必须由“该行所有 WQE 已成功 CQ Drain”门控。

建议 diff 方向：

1. 在 RunPost() 的每个 lane 局部数组中增加 rowBegin[kMaxBatch] 与 rowCount[kMaxBatch]，记录该 Q lane 对每一行负责的 token/slot slice。
2. 删除当前 Validate 后、CQ Drain 前的两个 Mapping 更新位置：
   - Q1/Q2/Q3 的提前 Commit block。
   - Q0 在 SubmitTerminalWqes() 后的提前 Commit block。
3. 在最终 Completed 阶段，先通过现有 PublishPost(... Completed ...) / WaitPost(... Completed ...) 汇总所有 Q lane 的 rowErrors 与 leader CQ error。
4. 仅当该行聚合 status == 0 时，各 Q lane 才对自己的 rowBegin[row] / rowCount[row] slice 执行：
   - ClearLiduVictims(map, inverse, destinations + begin, count, history)
   - InstallLiduSlots(map, inverse, tokens + begin, destinations + begin, count)
5. 任意 CQ Error / Timeout 或此前 Row TransportFailure 时，不更新该行 Mapping。
6. 保持 rowMisses 的当前对外语义，避免无意改变 miss count ABI；rowBegin/rowCount 仅用于延迟 Commit。
7. Mapping Commit 完成后再发布该行最终 status/count，并确保 Graph Replay 可见性。

该方案先采用整行/整批保守 Commit：终端 Drain 失败时不提交未确认的 Mapping。若后续要在 request window 内逐批提前 Commit，需要扩展 Queue Ledger，记录每个 SQ/CQ batch 对应的 row/token/slot metadata，不能仅凭当前两个 SQ end cursor 推断 Mapping 所属。

## 6. 必须新增的回归测试

### 6.1 CPU Model / Host Contract

新增独立 Mapping Commit 状态模型，至少验证：

| 场景 | 预期 |
|---|---|
| CQ Success | Mapping 仅在 CQ Success 后更新 |
| CQ Error | tokenToSlot / slotToToken 保持原值 |
| CQ Timeout | tokenToSlot / slotToToken 保持原值 |
| StageOnly Drain Error | 本轮所有未完成 Mapping 不提交 |
| Poison 后重试 Miss | 仍能识别为 Miss，并被 Poison 拒绝，不得误判 Hit |
| All-Hit after failed Miss | 不得读取失败 token 的未完成 slot |
| Graph Replay Reset | Ready/Pending reset 不得掩盖或错误复用 Poison / Mapping 状态 |

### 6.2 A5 正常路径回归

- Native FinalMiss BS1 / BS4 / BS16。
- All-Hit / All-Miss / Boundary / Stateful。
- Eager。
- NPUGraph Capture/Replay。
- Retained-cache Replay。
- Mapping 双向一致性：tokenToSlot[T] == S iff slotToToken[S] == T。

### 6.3 A5 故障路径

- 独立 Queue / 独立测试进程。
- 分别覆盖 CQ Error 与 CQ Timeout。
- 检查 Queue Poison、SQ/CQ 游标、last_error、RowStatus。
- 检查失败 Mapping 未提交。
- 检查相同 token 重试不会绕过 Miss / Poison。
- 检查 Transport Rebuild 后可重新初始化并成功完成正常请求。

CPU Model PASS 不替代真实 A5 故障注入。

## 7. 当前决策

- P0/P1/P2 基础集成已通过 PR #4 合入 main-nextgen。
- KVAF SQ/CQ CPU Host Model 已通过 PR #5 自动化门禁。
- 当前 Mapping Commit 提前于 CQ Completion 是新增确认的静态审计风险。
- 暂不修改 KVAF 主仓。
- 暂不启用 Prefetch Doorbell。
- 下一步先评审本文件第 5 节最小 diff，再实现 Mapping Commit 延迟提交，并补齐 CPU/A5 回归。

---

## 8. PR #6 实施复审（2026-12-05）

> 本节是对 PR #6 分支 `work/lifetchv2-mapping-commit-20261205` 的复审补充。第 1–7 节描述的是 PR #6 修改前的 `main-nextgen` 基线问题与原修复建议，不再代表 PR 分支的当前代码状态。

### 8.1 已实施的代码变更

PR #6 已按第 5 节的核心方向完成延迟 Mapping Commit：

1. `RunPost()` 为每个 Q lane 增加 `rowBegins[kMaxBatch]` 和 `rowCounts[kMaxBatch]`，记录该 lane 在每一行的唯一 token / destination slice。
2. 删除 Validate / Submit 之后、终端 CQ Drain 之前的两处 `ClearLiduVictims()` / `InstallLiduSlots()` 调用。
3. 所有 Q lane 完成 Posted 同步后，执行各自 Jetty 的最终 `DrainQueue()`。
4. 各 lane 发布 `Completed`，并通过 `WaitPost(... Completed ...)` 汇总四个 lane 的状态、miss count 与 CQ error。
5. 仅当聚合 `status == 0` 时，每个 Q lane 才对自己的 slice 执行 `ClearLiduVictims()` 和 `InstallLiduSlots()`。
6. 各 lane 发布新增的 `MappingCommitted` stage，并等待四个 lane 全部完成。
7. 只有经过 MappingCommitted 屏障后，Q0 才写最终 `rowStatus` 和 `missCounts`。

### 8.2 静态复审结论

- **CQ 成功路径：** Mapping Commit 位于最终 CQ Drain 成功及四 lane 状态汇总之后，符合 `lidu.h` 对两个 mapping helper 的调用契约。
- **CQ Error / Timeout 路径：** CQ error 被纳入每行聚合状态；有本轮 miss 的行不会执行 Mapping Commit。已经完成的物理 KV 写入即使残留，也不会因本次失败而被发布为 resident mapping。
- **并行 slice：** 四个 Q lane 使用 `unique * q / 4` 划分互不重叠的连续 slice；每个 lane 只清理和安装自己对应的 destination/token 区间。唯一 token 与唯一 destination 的前提来自既有 PackUniqueLocal 去重及 slot 分配逻辑。
- **最终状态发布：** `MappingCommitted` 屏障在最终 RowStatus 写入之前，避免调用方观察到成功状态时仍有 lane 尚未完成映射更新。
- **ABI：** 仅增加内部 `PostStage` 枚举值；`ScoreBindings` 结构体字段和大小未改变，`PostTrace` 与绑定布局未改变。

**静态审计结论：通过。** 未发现本次 diff 引入新的 mapping 顺序、slice 越界或最终状态提前发布问题。

### 8.3 验证证据与边界

PR #6 描述的验证结果：

- KVIP Device Build：PASS（CANN 9.2.1 / Ascend950DT_9582，研发环境执行）。
- Prefetch Host Contract：PASS。
- LIFetchV2 Device Correctness：10/10 PASS，覆盖 BS1/2/4/8/16（Miss10）、BS32（Miss5）、All-Hit、All-Miss、Boundary-Regular、Stateful。
- GitHub Actions：KVAF Direct AIV SQ-CQ Host Model 对应 PR workflow run #4，结论 success。
- 性能：该次 correctness regression 没有可用 invocation timing samples（N=0），不形成性能结论。

尚未覆盖、不得由上述 PASS 推断为已验证的事项：

- 真实 A5 CQ Error / CQ Timeout 故障注入。
- CQ 部分完成后 Queue Poison、Transport Rebuild 与同一 mapping buffer 的恢复行为。
- 使用已占用 resident slot 的 victim replacement 故障矩阵。
- Prefetch Doorbell 的完整生产接入与端到端性能。

这些项目是后续 Prefetch Runtime 故障注入/集成验收，不构成本次正常路径 Mapping Commit 修复本身的静态合入阻塞；在故障注入完成前，仍不得宣称 Prefetch Device integration 已完成。

### 8.4 本 PR 合入范围

PR #6 解决的是 **Mapping Commit 必须晚于 CQ 成功完成** 的一致性问题。它不负责实现完整 Prefetch Service、Resolver 或 Prefetch Doorbell 生产接入，也不修改 KVAF 主仓。

合入后应以 `main-nextgen` 上的合入提交为新基线，后续 Prefetch Device integration 在该基线上继续，并保留上述故障注入项作为独立验收任务。

