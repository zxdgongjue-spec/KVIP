# LIFetchV2 Prefetch P1：URMA Queue / Completion 审计与 Host Model

- 状态：P1 transport contract audit committed；尚未接入 Device Prefetch
- 日期：2026-12-04
- Branch：`experiment/lifetchv2-prefetch-dualpath-p0`
- P0 HEAD：`cd08156a6a225895a532a977b28b716df62549ec`
- 当前基线：`main @ 4f2624d87b174312e00cb8306eb0a09da1f9ddeb`

## 1. 本轮新增

新增：

- `tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp`
- 本文档

没有修改：

- `score.cpp`
- `post_group.h`
- `terminal_pack.h`
- `urma/post.h`
- `urma/completion.h`
- KVAF Host / Runtime / Queue ABI

Host Model 是 P1 的协议行为模型，不是 Device Transport Adapter，也不代表 NPU 真机验证完成。

## 2. 从 V2 Host / Device 源码确认的队列所有权

### 2.1 KVAF lease 提供真实 URMA Entity / Queue

文件：

- `tests/operators/lifetch/support/v2_bench.py`
- `python/kvip/adapters/kvaf.py`

V2 测试流程：

1. 创建 KVAF `NpuRuntime`，Get 配置为 URMA / AIV / Direct。
2. `runtime.begin_get_graph()` 获取 Graph Lease。
3. `runtime.get_graph_urma_resources()` 获取 `device_channel_entity` 和 `device_queue_state`。
4. 将 Entity / Queue 地址组合成每个 Post AIV 的 `JettyBinding`。
5. 从 Entity 构造每个 lane 的 WQE template。
6. 调用 `lifetch_v2_launch()`。

V2 bench 明确要求：

- `worker_count == post_aiv_count`
- `jettys_per_core == 1`

因此 V2 当前使用的是每个 Post AIV 一条独占 Jetty 的资源视图。

### 2.2 一个 Post Group 的 Q0 是当前 WQE 提交者

文件：`csrc/operators/lifetchv2/op_kernel/post_group.h`

- 四个 Q Lane 并行完成各自 TopK、候选 Miss 识别和 Mapping 分片。
- 跨 Q 合并后形成 row-wide dense unique token list。
- 只有 `!q`（Q0）执行 `SubmitTerminalWqes()`。
- Q1～Q3 参与 Mapping 分片和 Post Stage 同步，不提交该 row-wide WQE list。
- Q0 的 `nextHead / retiredHead / completionHeads / pendingCompletions / oldestRequest` 是当前 Post Group 的 SQ/CQ 在途账本。

P1 第一版必须继续由 Q0 作为该 Group 的唯一 Prefetch + Final Miss 提交者。不要让 Prefetch Worker 和 Final Miss Worker 分别维护自己的 SQ Head，也不要让两个 AIV 并发推进同一个 Queue。

### 2.3 Graph Replay 不得清零 KVAF Queue Cursor

文件：

- `python/kvip/adapters/kvaf.py::KvafGetLease`
- `csrc/operators/lifetchv2/op_kernel/score.cpp::lifetch_v2_reset_ready`
- `csrc/operators/lifetchv2/op_host/launch.cpp::lifetch_v2_launch`

Host Lease 注释明确指出 Queue Cursor 属于 KVAF，不能在 replay 之间清零。

V2 reset kernel 清理：

- Score Ready；
- Post State；
- pendingSlots。

它不清理 KVAF Queue 的 SQ Producer / CQ Consumer。每次 RunPost 从当前 `queue->sq_producer_index` 读取初始 Head，并以此初始化本次调用的局部 Cursor。

因此 Prefetch Reset 只能清理 Prefetch 自己的 Generation / Epoch / Candidate / Slot 状态；**不能清零 Queue ABI 中的 SQ/CQ index，也不能重置 KVAF Queue。**

## 3. V2 WQE / CQ 的精确批次语义

### 3.1 一批 WQE 对应一个 CQE

文件：`csrc/operators/lifetchv2/op_kernel/urma/post.h`

`FinalBuild()` 仅当 WQE index 等于 `total - 1` 时为该批最后一个 WQE 设置 Completion 标记。

`SubmitTerminalWqes()`：

- 按最多 128 WQE 一个 Doorbell 批次写 SQ；
- 对一组 Token WQE 的最后一个 WQE 请求 Completion；
- `publish` 控制是否立即更新 SQ Producer / Doorbell；
- `complete` 控制该批是否包含 Completion 标记。

因此 Queue Ledger 的计数单位必须区分：

- SQ：WQE 数量；
- CQ：提交批次数量（当前每个 Terminal Batch 一个 CQE）。

不能用 WQE 数量直接作为 `DrainQueue(pending)` 的 pending 参数。

### 3.2 stageOnly 的真实行为

文件：`post_group.h`

当 `pendingCompletions == requestWindow(2)`：

1. 新批次仍然构造 WQE，并写入 SQ 内存。
2. `publish=false`，此时不敲 Doorbell，不推进可见的 SQ Producer。
3. 先 `DrainQueue(..., 1)` 回收最老的 CQE。
4. 成功后更新 `retiredHead` 和 oldest pending slot。
5. `PublishStagedWqes()` 再发布刚刚构造的批次。
6. 将该批次记录为新的 pending completion。

注意：stageOnly 的 WQE 已经带有该批次的最后一个 Completion 标记，只是延迟 Doorbell 发布。Queue Ledger 必须区分 Built/Staged 和 Published/In-flight，不能把尚未 Doorbell 的 WQE 计入已经发布的 SQ Producer。

### 3.3 CQ Error / Timeout

文件：`csrc/operators/lifetchv2/op_kernel/urma/completion.h`

- `DrainCq()` 按 CQ Consumer 顺序逐个读取 CQE。
- 成功 CQE 增加 completed。
- 已观察到的 Error CQE 也推进 consumer，并提交已消费前缀。
- Timeout 时，已观察到的成功前缀会被 Commit；尚未到达的 CQE 不会被虚构消费。
- `DrainQueue()` 更新 `completed_batch_count`。
- 调用方在错误后设置 `queue->poisoned = 1` 和 `last_error`。

Prefetch 必须沿用该错误语义：一旦 Queue Poison，所有相关 In-flight Prefetch Slot 都不能成为 Consumable；同一 Queue 不得继续接收新的 WQE，必须由 Host 侧按 KVAF Lease 生命周期恢复或重建。

## 4. P1 Queue Ledger 设计约束

### 4.1 单一 Cursor

Prefetch 与 Final Miss 必须共享同一个逻辑 Cursor：

- `nextSq`
- `retiredSq`
- `completionSqEnds[2]`
- `pendingCompletions`
- `oldestRequest`
- CQ Consumer 以 KVAF `UrmaQueueState` 为权威值

不能分别建立 Prefetch Cursor 和 Final Fetch Cursor 后再合并。

### 4.2 Queue Ledger Record

P0 已定义 `PrefetchQueueLedgerRecord`，每条记录包含：

- `sqBegin / sqEnd`：该批 WQE 的单调 SQ 区间；
- `cqBegin / cqEnd`：该批预期 CQE 的单调区间；
- `operation`：Prefetch 或 FinalMiss；
- `row / epoch / tokenBegin / tokenCount / slotBegin`：回溯该批写入对象；
- `state`：Built / Submitted / Completed / Failed 生命周期（具体枚举值在 P1 Device Adapter 实现时冻结）。

当前 V2 每个 Terminal Batch 一个 CQE，因此 `cqEnd - cqBegin == 1`。未来如果 KVAF 协议改变，必须同步更新 Contract 和测试。

### 4.3 Prefetch 预算必须为 Final Miss 留资源

P0 Extension 已预留：

- `finalFetchSqReserve`
- `finalFetchCqReserve`

Host Model 将其作为参数，不给出未经 profiling 的生产默认值。

Prefetch 准入至少同时满足：

1. SQ 深度合法且剩余空间足够；
2. 预取写入后仍保留配置的 Final Fetch SQ 余量；
3. Prefetch In-flight 数不超过 `windowLimit - finalFetchCqReserve`；
4. Queue 未 Poison；
5. 该批 WQE 不会覆盖尚未 Retire 的 SQ 区间。

最终阈值需要在 A5 上根据 SQ/CQ depth、Miss 批大小和真实 Final Miss 长尾确定。

## 5. Host Model 覆盖

新增测试文件：

`tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp`

覆盖：

| 场景 | 验证内容 |
|---|---|
| Prefetch + FinalMiss 混合 | 两类操作共享 SQ/CQ Cursor |
| 一批一个 CQE | CQ index 不按 WQE 数量增加 |
| requestWindow=2 | 第三批先 Stage，再 Drain 最老 CQ，再 Publish |
| Final SQ Reserve | Prefetch 不得占用保留给最终修复的 SQ 空间 |
| CQ Reserve | 限制 Prefetch In-flight 批数 |
| SQ Ring Wrap | 单调 index 保持连续，物理槽位按 depth mask 回绕 |
| CQ Error | 已观察错误 CQE 被消费，Queue 随后 Poison |
| 非法 Queue Geometry | 非 2 次幂 SQ depth、CQ depth 不大于 requestWindow 被拒绝 |

执行命令：

```bash
c++ -std=c++17 -Wall -Wextra -Werror \
  -I csrc/operators/lifetchv2/include \
  tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp \
  -o /tmp/lifetchv2_prefetch_queue_ledger_model_test

/tmp/lifetchv2_prefetch_queue_ledger_model_test
```

本轮在工作容器中使用同一 Contract / Model 定义执行了普通 C++ 编译和运行，结果：

`P1_QUEUE_LEDGER_MODEL_PASS`

该结果只证明 Host Model 的状态与预算逻辑可编译、测试通过；尚未证明 CANN Device 编译或 A5 URMA 运行正确。

## 6. P1 Device Adapter 下一步

P1 下一提交需要完成：

1. 新增 Device Queue Ledger Cursor，承接当前 `RunPost()` 局部变量。
2. 将现有 Final Miss 提交路径改为使用该 Cursor；先确保 Native OFF 与当前行为等价。
3. 增加 Prefetch Batch 的薄适配函数，内部只调用现有 `SubmitTerminalWqes()`。
4. 增加 Completion 适配函数，内部只调用现有 `DrainQueue()`。
5. 将 Prefetch / FinalMiss 的 Batch Record 写入同一个 Ledger。
6. 增加 Prefetch Reserve 与 Final Fetch Reserve 检查。
7. 保留 KVAF Queue Cursor，Graph Replay 只 reset Prefetch 自有状态。

**P1 Gate：**先编译、验证 Host / Device ABI 和 Native OFF 回归，再允许发送第一批 Prefetch WQE。未通过 Gate 前，不修改 Doorbell 提交行为，不启动生产 Prefetch。

## 7. 本轮结论

V2 main 的 URMA Transport 已足以作为 Prefetch 的唯一传输实现。当前最重要的集成边界已明确：

> **每个 Post Group 继续由 Q0 统一拥有 SQ/CQ Cursor；Prefetch 和 Final Miss 作为两种 Operation 共用一个 Queue Ledger；Prefetch 预算必须显式给最终修复保留 SQ/CQ 资源。**

下一步进入 P1 Device Queue Ledger Cursor 的最小重构。此重构必须先证明 Native OFF 等价，再接入任何 Prefetch WQE。
