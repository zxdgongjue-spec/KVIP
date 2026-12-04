# LIFetchV2 Prefetch P0：ABI 与 Work Contract 冻结

- 状态：P0 contract draft committed；尚未进入 Kernel / Host Launch 接入
- 日期：2026-12-04
- Repository：`zxdgongjue-spec/KVIP`
- Branch：`experiment/lifetchv2-prefetch-dualpath-p0`
- Base：`main @ 4f2624d87b174312e00cb8306eb0a09da1f9ddeb`

## 1. 本轮实际完成

本轮只新增两个文件，不修改任何既有 V2 / V1 执行路径：

1. `csrc/operators/lifetchv2/include/prefetch_contract.h`
2. `tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp`

目标是先把 Prefetch 的新 ABI 与现有 ABI 隔离，避免 Prefetch 会话和 NextGen 会话同时扩展旧的 `ScoreBindings`。

## 2. 从 main 源码核实的事实

基线提交为 `4f2624d87b174312e00cb8306eb0a09da1f9ddeb`（LIFetchV2 !55 merge）。

### 2.1 Legacy ScoreBindings 不可变

文件：`csrc/operators/lifetchv2/include/score_bindings.h`

- `ScoreBindings` 当前大小为 224 bytes（28 × uint64_t）。
- 前 26 个字段为 64-bit device addresses，尾部为 `tokenBytes / outputStride / resident / lruCount` 四个 uint32。
- 新增 Prefetch ABI 不得追加字段或重排该结构。
- 新 ABI 通过独立 `PrefetchBindingsExt*` 传递；后续再增加 extended Kernel / Host Launch entry。当前 P0 不改 Kernel entry。

### 2.2 当前 V2 只有整段 ScoreRange Ready，不是 Tile Progress

文件：`csrc/operators/lifetchv2/op_kernel/score.cpp`

当前 Score Producer 对一个 row shard 调用：

```cpp
score.ScoreRange(row, begin, end);
ready.SetValue(word, 1);
```

Ready 只在整个 `ScoreRange()` 返回后发布。现有 `ready` 不能直接解释为每个 128-token Tile 的增量进度。

文件：`csrc/operators/lifetchv2/op_kernel/post_group.h`

Post 端根据 `RoundSchedule / ScoreBoundary` 重建 active producer mask，等待对应 Score Ready 后才调用 TopK。因此，Score-Progress Prefetch 必须在 QLI 内部真实 Tile 完成边界发布进度；不能在 `ScoreRange()` 返回处伪造多次 progress。

### 2.3 当前 ScoreTopK 没有增量候选导出接口

文件：`csrc/operators/lifetchv2/op_kernel/score_topk.h`

- `ScoreTopK::kCount = 2048`
- `ScoreTopK::kChunk = 16384`
- `Select()` 内部按 16K Chunk 扫描并维护 TopK，但对外只在整个 `Select()` 结束后返回最终 ID Tensor。
- `MissBitmap()` 返回复用的 `merge_` Buffer；不能假定它是持久化的增量 Candidate Buffer。

因此，P3 前还要审计 `topk::LITopk` 的内部状态和 UB 生命周期，再决定增量 TopK 是增加 Snapshot/Export 接口，还是实现独立的增量状态机。

### 2.4 V2 requestWindow 不是 V1 Prefetch Window

文件：`csrc/operators/lifetchv2/op_kernel/post_group.h`

当前 V2 使用：

- `requestWindow = 2`
- `nextHead / retiredHead`
- `completionHeads[2]`
- `pendingCompletions / oldestRequest`

这是最终 Miss Fetch 的 SQ/CQ 在途窗口。不能将其等同于 V1 `AdvanceWindow / FastService` 的 Score 增量预取 Epoch。

### 2.5 V2 已有的 URMA 传输协议应作为唯一实现

文件：

- `csrc/operators/lifetchv2/op_kernel/urma/post.h`
- `csrc/operators/lifetchv2/op_kernel/urma/completion.h`
- `csrc/operators/lifetchv2/include/urma_abi.h`

核实结果：

- `UrmaQueueState` = 64 bytes；`sq_producer_index` offset 8；`cq_consumer_index` offset 16；`poisoned` offset 40。
- `UrmaEntity` = 192 bytes；`sq_va` offset 56；`cq_va` offset 104。
- `FinalBuild()` / `SubmitTerminalWqes()` 已负责终端 WQE 构造、SQ 写入和 Doorbell。
- `DrainQueue()` 已负责 CQE 检查、CQ consumer 更新和完成计数。
- 每个实际 Jetty 的 SQ Head 与 CQ Consumer 必须保持单一所有者。Prefetch 不得另起一套 SQ Head / CQ Reader。

### 2.6 V2 Mapping 的当前提交时序必须尊重

文件：`csrc/operators/lifetchv2/op_kernel/terminal_pack.h`、`post_group.h`

当前 `PackUniqueLocal()` 使用 `pendingSlots` 做跨 Q claim / 去重，再由 Post 阶段更新 `tokenToSlot / slotToToken`。现有路径允许 Mapping 在 CQ 检查前发布；最终状态由 CQ 结果门控，失败时调用方必须丢弃受影响缓存状态并重建传输。

因此：

- `pendingSlots` 不能直接兼作多 Epoch Prefetch 状态表。
- Prefetch 的 Slot Reservation / In-flight / CQ Completed 状态必须有独立记录。
- Prefetch 新路径在 CQ 成功、Mapping 提交和可见性同步完成前，不得把预取 Slot 当作可消费 Hit。
- 不能在本轮贸然重写 V2 原有 Mapping 提交时序。

## 3. P0 新增 ABI

新增 `prefetch_contract.h`，定义：

| 结构 / 类型 | 作用 |
|---|---|
| `PrefetchWorkItem` | 一条 row / producer 的连续 Score Tile 工作区间 |
| `PrefetchProgressRecord` | 每条 WorkItem 的已完成 Tile 高水位 |
| `PrefetchSlotRecord` | 独立的 Slot / Victim / Generation / Epoch 状态 |
| `PrefetchQueueLedgerRecord` | 一批 WQE 对应的 SQ/CQ 单调区间和操作归属 |
| `PrefetchBindingsExt` | 独立的扩展 ABI，承载模式、WorkPlan、Progress、Candidate、Slot 和 Queue Ledger 指针 |

调度模式：

- `Native`：沿用当前 `RoundSchedule / OrderScoreRows / ScoreBoundary`，适配为统一 Work Contract。
- `NextGen`：使用 NextGen Planner 生成的 WorkPlan。
- 两种模式必须共享同一 Prefetch Engine，不允许各自维护 Candidate / Budget / Transport 实现。

Prefetch 模式：

- `Disabled`：关闭增量预取；V2 最终 Miss Fetch 仍然工作。
- `PostScoreChunk`：整段 Score Ready 后，在 TopK Chunk 边界尝试导出候选；属于先行适配层，不等同于同请求 Score 重叠。
- `ScoreProgress`：依据真实 Tile Progress 增量更新候选；这是目标模式。

## 4. ABI 不变量

P0 的 C++ contract test 锁定：

- `sizeof(ScoreBindings) == 224`
- `offsetof(ScoreBindings, tokenBytes) == 208`
- `sizeof(UrmaQueueState) == 64`
- `sizeof(UrmaEntity) == 192)
- 新增 WorkItem / Progress / Slot / Queue Ledger / Extension 的尺寸与对齐

建议在具备普通 C++ 编译器的仓库环境执行：

```bash
c++ -std=c++17 \
  -I csrc/operators/lifetchv2/include \
  tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp \
  -o /tmp/lifetchv2_prefetch_contract_test

/tmp/lifetchv2_prefetch_contract_test
```

注意：本轮通过 GitHub 提交源码，尚未在 A5 / CANN 环境执行上述编译；不能把静态断言写入等同于已通过编译。

## 5. 明确不在 P0 修改的内容

- 不修改 `score_bindings.h`。
- 不修改 `score.cpp`、`round_schedule.h`、`score_topk.h`、`post_group.h`。
- 不修改 `terminal_pack.h`、`urma/post.h`、`urma/completion.h`。
- 不增加新 Kernel Entry 或 Host Launch ABI。
- 不改变 Native / Final Miss Fetch 路径。
- 不接入 NextGen Planner，不碰另一会话的 Planner 文件。
- 不复制 V1 WQE / CQ / Doorbell 实现。

## 6. 下一阶段 P1 前置核查

P1 开始前必须完成：

1. 从 V2 Host 侧确认 KVAF Jetty / Queue 的实际所有权、初始化和 reset 生命周期。
2. 确认 `SubmitTerminalWqes()` 的 `complete` 参数与 CQE 数量、WQE 最终标志的精确对应关系。
3. 确认一个 Post Group 的实际提交者是 Q0 Lane，以及多个 Request Round 的 SQ Head / CQ Consumer 是否始终由同一 AIV 独占。
4. 审计 Queue poison 后的 Host 重建与缓存失效路径。
5. 设计 Prefetch 与 Final Miss 混合提交的单一 Queue Ledger；不能让 Prefetch 和 Final Fetch 分别更新 `sq_producer_index`。
6. 在 Host mock 中验证 SQ/CQ index wrap、CQ Error、Timeout 和队列 Poison。

P1 通过前，不接入生产 Prefetch Doorbell。

## 7. 本轮结论

P0 已把新 Prefetch ABI 与旧 V2 ABI 分离，并锁定当前 V2 的真实传输和状态边界。下一步不是直接搬 V1 `FastService()`，而是先完成 P1 Transport Adapter 的 Host Contract / Queue Ledger 验证；然后再迁移旧版 Candidate / Budget / Epoch 逻辑。

**当前状态：P0 源码和文档已提交；未编译、未上板、未改变生产运行路径。**
