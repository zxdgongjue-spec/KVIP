# NextGen Prefetch P0-C6：LRU Slot 来源、Submit Adapter 与 Runtime 生命周期审计

日期：2026-12-02

## 0. 审计基线与结论边界

### KVIP

- Repository: \`zxdgongjue-spec/KVIP\`
- Branch: \`experiment/nextgen-v4-prefetch-reuse-p1\`
- Audited HEAD: \`cfd177e97e19369e01394d7d143db1a4755cd6cb\`
- Target: Ascend A5 / Ascend950DT_9582
- Toolchain context: CANN 9.2.1 / torch_npu 2.10.0.post7

### KVAF

- Previously recorded A5 integration baseline: \`87e261ae4d07d4868cfdbb306d15f3f137edfc3d\`
- KVAF remote main at audit time: \`54b5fd0b4703ed849467f357cfaca9f499236798\`
- The remote main is two commits ahead of the recorded baseline. The compare result shows only \`runtime/README.md\` and \`runtime/peer/execution_protocol.cc\` changed.
- The relevant Direct-URMA BatchGet ABI and AIV kernel are unchanged between these two revisions. Their blob SHAs are respectively \`65a8e5a0cada7158a1747052ef161ca539858878\` and \`5a1c42d032400c22b37314c2860e904f3014646f\`.

### 审计范围

本报告继续 P0-C6，重点回答：

1. \`Context.lruSlots\` / \`scratch["lru_slots"]\` 的真实生产者是谁；
2. \`SlotLRU\` 是否已经接入 KVIP 的 VLLM Binding；
3. 物理 Slot 的范围、唯一性、有效数量和更新时机由谁保证；
4. NextGen Candidate 如何复用 P1 抽取的 \`SubmitBatchedJobs()\`；
5. Row、Queue、CQ 和 Residency 状态如何保持单一所有权。

**边界：本轮为源码与 ABI 静态审计及文档提交。没有修改 KVIP 生产源码，没有编译，没有执行 A5 NPU 测试。文中“已确认”仅指源码事实，不等于运行时 PASS。**

---

## 1. 执行摘要

### 1.1 最重要的修正

上一轮把“尚未找到 LRU 生产者”表述得过于绝对。本轮找到 KVIP 中确实存在的 \`SlotLRU\`：

- \`python/kvip/cache/lru.py\`
- \`python/kvip/cache/_lru_kernel.py\`
- \`tests/cache/test_lru.py\`

但进一步追踪发现：

**KVIP 当前 VLLM Binding 的生产路径并没有调用这个 \`SlotLRU\`。**

实际绑定方式是：

\`\`\`python
scratch["lru_slots"] = policy.spare_slots[group, :batch]
\`\`\`

因此需要区分：

- \`SlotLRU\`：KVIP 仓库中存在的独立 LRU 候选生成实现；
- \`policy.spare_slots\`：VLLM Binding 真正传入的外部候选缓冲区；
- \`Context.lruSlots\`：Device 侧读取的候选物理 Slot 数组。

三者之间目前没有在 KVIP 仓库内形成完整的生产调用链。

### 1.2 当前判断

| 项目 | 审计结论 | 状态 |
|---|---|---|
| KVIP 存在 SlotLRU 算法 | \`SlotLRU\` 可产生最老 Victim Slot | 源码确认 |
| SlotLRU 接入 VLLM Binding | 未发现生产调用点 | 未接通 |
| 实际 Binding 输入 | \`policy.spare_slots[group, :batch]\` | 源码确认 |
| 外部 Policy 的生产者 | 不在当前 KVIP 仓库 | 待外部源码确认 |
| LRU 数值范围校验 | Binding 未检查元素值 | 缺口 |
| LRU 唯一性校验 | Binding 未检查元素唯一性 | 缺口 |
| LRU 有效长度 | 没有随 \`spare_slots\` 一同传入的显式有效数量 | 待确认 |
| LRU 更新时机 / 代际 | KVIP Binding 未管理 | 待确认 |
| Candidate → Submit | 可复用 P1 \`SubmitBatchedJobs\`，但需独立准备 Row / cfg | 设计可行，未实现 |
| CQ 错误后的 Queue Poison | KVIP 完成路径未设置 Poison | 缺口 |

### 1.3 本轮最重要的工程结论

**不应在 NextGen 中重新实现 LRU。应继续复用外部 Policy 的物理 Slot 候选，并把它作为 NextGen Admission 的强制输入契约。**

在找到外部 Policy 的生产者之前，不应开放非零 Prefetch 的生产接入。

---

## 2. LRU 候选的真实生产路径

### 2.1 \`group_scratch()\` 是关键边界

源码：\`python/kvip/adapters/vllm/selector.py\`

\`\`\`python
def group_scratch(policy, workspace, batch, group):
    scratch = dict(workspace.scratch)
    scratch["rows"] = policy.fused_fetch_rows[group, :batch]
    scratch["lru_slots"] = policy.spare_slots[group, :batch]
    scratch["reserved_hot"] = policy.fused_reserved_hot[group, :batch]
    return scratch
\`\`\`

该文件顶部的模块说明也明确写明：

- Caller binds cache rows、LRU candidates 和 query positions；
- 该对象本身不分配 Runtime；
- 该对象本身不选择 replacement candidates。

因此，LRU 候选选择属于调用者 / Policy 的职责。

### 2.2 Binding 如何接收候选数组

源码：\`python/kvip/adapters/vllm/binding.py\`

正常 URMA 路径执行：

1. \`bind_selectors()\` 调用内部 \`_bind_selectors()\`；
2. 对每个 layer group 调用 \`group_scratch(policy, workspace, batch, group)\`；
3. 将返回值作为 \`scratch=scratch\` 传给 \`LIFetchBinding\`。

所以正常 VLLM Binding 路径中，\`LIFetchBinding\` 收到的是外部 Policy 提供的候选数组，而不是默认 Workspace 数组。

### 2.3 Workspace 默认零初始化不等于生产输入为零

源码：\`python/kvip/operators/lifetch/workspace.py\`

\`rotation_spec()\` 确实声明：

\`\`\`python
lru_slots=(batch, 2048)
\`\`\`

\`allocate_rotation()\` 默认通过 \`torch.zeros()\` 分配 scratch。

但正常 VLLM Binding 的 \`group_scratch()\` 会将 \`scratch["lru_slots"]\` 覆盖为：

\`\`\`python
policy.spare_slots[group, :batch]
\`\`\`

随后 \`LIFetchBinding\` 使用传入的 scratch Tensor，并将 \`self.lru_slots.data_ptr()\` 写入 Device Context。

此外，\`LIFetchBinding.reset()\` 清理了进度、Row、Event、Mapping、Changes、Locations 等工作区，但没有清零 \`lru_slots\`。

因此：

- **正常 VLLM Adapter 路径：** LRU 数据来自外部 Policy；
- **直接构造 \`LIFetchBinding(scratch=None)\` 的路径：** 会创建默认零值 LRU 数组；
- 两种路径不能混为一谈。

直接构造路径若启用非零 Prefetch，也必须明确提供有效 LRU 候选，不能依赖默认零值。

---

## 3. SlotLRU 的真实能力与集成缺口

### 3.1 已实现的算法

源码：\`python/kvip/cache/lru.py\`

\`SlotLRU\` 的内部状态包括：

- \`next\` / \`previous\`：LRU 双向链表；
- \`head\` / \`tail\`：最老与最新 Slot；
- \`slots\`：当前 Victim 候选列表，形状为 \`(1, 2048)\`；
- \`bitmap\`：候选去重与状态位图；
- \`active\`：当前可管理的已提交 Slot 数量；
- \`version\`：LRU 状态变化代数。

\`resize(capacity, committed)\`：

1. 扩展链表和 Bitmap；
2. 初始化或重建有效 Slot 链；
3. 将新增已提交 Slot 接入链尾；
4. 调用 \`_select()\` 更新 Victim 列表。

\`_select()\` 调用 \`_write_oldest_victims()\`，从链头开始写出最多 2048 个最老 Slot。

\`commit(destinations)\` 根据实际访问的 Destination Slot 更新 LRU 顺序，并重新生成下一轮 Victim 列表。

### 3.2 有效候选数量不是恒等于 2048

当 \`active < 2048\` 时，\`SlotLRU\` 只写出 \`active\` 个有效 Victim，剩余元素被写为 \`-1\`。

因此：

\`\`\`
valid_lru_count = min(2048, active)
\`\`\`

不能默认：

\`\`\`
valid_lru_count == 2048
\`\`\`

如果 Admission 接受的 Candidate 数量超过有效 LRU Slot 数量，后续 \`PhysicalSlot()\` 可能读取到 \`-1\`。

### 3.3 SlotLRU 尚未接入生产 Binding

本次对 KVIP 的 \`python/kvip/\` Python 源文件进行全量静态扫描，结果如下：

- \`SlotLRU\` 在 \`python/kvip/__init__.py\` 中被公开导出；
- 类实现位于 \`python/kvip/cache/lru.py\`；
- 当前直接测试位于 \`tests/cache/test_lru.py\`；
- 未发现 \`adapters/vllm/binding.py\`、\`selector.py\`、\`lifetch/binding.py\` 或 \`index_update.py\` 调用 \`SlotLRU\`；
- 未发现 KVIP 内部将 \`SlotLRU.slots\` 转换并写入 \`policy.spare_slots\` 的生产代码。

另外，\`SlotLRU.slots\` 是 NumPy int32 数组，形状为 \`(1, 2048)\`；而 \`LIFetchBinding\` 要求输入为设备上的连续 Tensor，形状为 \`(batch, 2048)\`。若外部 Policy 使用 SlotLRU，仍需要负责多 Request / 多 Group 管理和 Host→Device 数据绑定。

### 3.4 当前单测覆盖边界

\`tests/cache/test_lru.py\` 当前覆盖：

- 生成 2048 个唯一候选；
- 提交访问 Slot 后重新生成候选；
- 缩小 committed 数量后清理无效尾部。

但没有覆盖：

- \`SlotLRU\` 到 \`policy.spare_slots\` 的集成；
- 多 Request / 多 Layer Group 的候选组织；
- NPU Tensor 写入与 Graph Replay 生命周期；
- 有效候选数量与 Admission 的联动；
- LRU 更新与 Prefetch CQ 完成之间的时序；
- LRU Generation / Version 的跨 Forward 一致性。

因此，现有单测只能证明独立 LRU 算法的基本行为，不能证明 A5 生产链已经接通。

---

## 4. 物理 Slot 的 Device 消费路径

### 4.1 \`PhysicalSlot()\` 没有数值校验

源码：\`csrc/operators/common/lifetch/cache_metadata.h\`

逻辑等价于：

\`\`\`cpp
if (ctx->lruSlots &&
    uint32_t(slot - resident) < kLruSlots) {
    return lru[slot - resident];
}
return slot;
\`\`\`

当逻辑 Slot 落入 LRU 候选区时，Device 直接读取外部 LRU 数组。

该函数本身没有检查：

- 物理 Slot 是否小于 \`resident\`；
- 物理 Slot 是否为非负值；
- 同一 Request 的候选 Slot 是否唯一；
- 候选 Slot 是否仍然可驱逐；
- 候选列表是否属于当前 LRU Generation。

### 4.2 Candidate WQE 构造直接消费物理 Slot

源码：\`csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h\`

\`PrepareCandidateWqes()\`：

1. 从 Candidate ID 列表读取 Token；
2. 计算逻辑 Slot；
3. 调用 \`PhysicalSlot()\`；
4. 根据 Token Address Table 读取远端地址；
5. 将物理 Slot 写入 WQE Local Slot；
6. 更新 Mapping；
7. 调用 \`TrackMapping()\`；
8. 调用 \`RecordPrefetchSlot()\`。

\`BatchBuild()\` 也执行相同的物理 Slot 映射，并将：

\`\`\`
LocalAddress = OutputBase + PhysicalSlot * TokenBytes
\`\`\`

写入 WQE。

因此，错误的 LRU 数据不只是造成 LRU 策略退化，还可能导致：

- 多个 Token 写入同一个物理 KV Slot；
- 远端 READ 写入错误的 Local Address；
- 物理地址越界；
- Resolver 将错误 Slot 发布为有效 Residency。

这属于正确性风险，必须在 Doorbell 之前解决。

### 4.3 Resolver 也依赖同一份 LRU 数据

\`RecordPrefetchSlot()\` 将 Token 与物理 Slot 写入：

- \`ctx->changes\`
- \`ctx->changeSlots\`
- \`MappingJournal\`

\`PublishPrefetchResidency()\` 在完成条件满足后，根据 \`changes\` 和 \`lruSlots\` 更新 \`hotValid\`。

因此，候选物理 Slot 的来源必须在整个 Forward 生命周期中保持一致：

\`\`\`
Admission
  -> PhysicalSlot
  -> WQE Local Address
  -> changeSlots
  -> Resolver
  -> hotValid
\`\`\`

不能在 WQE 提交后重新生成或重排 LRU 列表，否则 Resolver 可能按新列表发布与实际写入地址不一致的 Residency。

---

## 5. NextGen Service 复用 SubmitBatchedJobs 的正确契约

### 5.1 可以复用的部分

P1 已经抽取：

\`\`\`cpp
SubmitBatchedJobs<BuildSimt, captureIo>(
    ...,
    ctx,
    jobsBase,
    jobsStride,
    ...);
\`\`\`

其中：

- \`jobsBase\`：调用者提供的 Candidate ID 缓冲区；
- \`jobsStride\`：每个 Request 的 Candidate ID 元素跨度；
- 旧 FastService 使用 \`ctx->locations\`、stride=8192；
- NextGen 可使用独立 CandidateIds、stride=2048。

这使 NextGen 不必把 Candidate IDs 复制到 \`ctx->locations\`，也不会覆盖 Finalize 的 Locations 数据。

### 5.2 BatchBuild 的输入契约

\`BatchBuild()\` 按 Request 读取：

\`\`\`
jobs = jobsBase + request * jobsStride
token = jobs[begin + i]
logical_slot = slotBase + begin + i
physical_slot = PhysicalSlot(resident, ctx, request, logical_slot)
\`\`\`

同时还依赖 Service 准备的每 Request 80-word 输入描述符，至少包括：

| 字段 | 作用 |
|---|---|
| input[64] | 本轮实际提交 Candidate 数量 |
| input[65] | 本轮逻辑 Slot 起点 |
| input[66] | 提交前 Row.pending |
| input[19] | SQ Depth |
| input64[7] | SQ 地址 |
| input64[8] | SQ Doorbell 地址 |
| input64[25] | 当前 SQ Producer |
| input64[34] | Request Address Table |
| input64[35] | Local Output 地址 |
| input64[36] | KVAF Queue State 地址 |

因此，NextGen Service 不只是调用一个 Submit 函数。它必须准备好每 Request 的 Queue、Entity、Address Table、Output、SQ Producer 和 Admission 结果。

### 5.3 Row 状态更新必须只有一个所有者

\`BatchBuild()\` 在最后一个 WQE Bank 完成时更新：

\`\`\`cpp
row->pending = pending_before_submit + 1;
\`\`\`

因此，\`Row.pending\` 表示待消费的 CQ 批次数量，不是 Candidate 数量，也不是 WQE 数量。

另一方面，\`SubmitBatchedJobs()\` 不负责更新完整的 Row 业务状态。NextGen Service 仍需负责：

- \`Row.slots\`：累计占用的逻辑 Prefetch Slot 数量；
- \`Row.requests\`：累计接受的 Prefetch Token 数量；
- \`PrefetchRequestState.accepted_count\`；
- \`submitted_wqes\`；
- \`submitted_batches\`；
- \`phase\` 和错误状态。

建议保持如下关系：

\`\`\`
accepted_count == submitted_wqes
submitted_batches == Row.pending 的本轮增量
completed_batches <= submitted_batches
\`\`\`

在当前一个 Candidate 对应一个 READ WQE 的实现中，前两个数量关系成立；若后续改变 WQE 合并方式，必须同步重新定义。

**不要让 Service 和 BatchBuild 同时增加 Row.pending。**

### 5.4 推荐的最小数据流

\`\`\`
CandidateIds[B][2048]
       |
       v
NextGen Admission
       |
       +-- validate current Generation
       +-- cap by Prefetch Budget
       +-- cap by valid LRU Slot count
       +-- reserve logical Slot range
       |
       v
Prepare per-request 80-word cfg
       |
       v
SubmitBatchedJobs
       |
       +-- BatchBuild
       +-- PhysicalSlot
       +-- MappingJournal / changeSlots
       +-- FinalBuild
       +-- SQ Ring
       +-- Queue Producer
       +-- Doorbell
       |
       v
CompletePrefetch / DrainQueue
       |
       v
Resolver / Residency Publish
\`\`\`

---

## 6. Queue Poison 与 Transport 生命周期

### 6.1 KVAF 的 Queue State 语义

KVAF Direct-URMA ABI 中的 \`KvafBatchGetQueueState\` 为 64 Bytes，包含：

- \`magic\`
- \`initialized\`
- \`sq_producer_index\`
- \`cq_consumer_index\`
- \`completed_batch_count\`
- \`last_error\`
- \`poisoned\`

KVAF 原生 BatchGet Kernel：

- 在入口检查 Queue Magic 和 \`poisoned\`；
- 如果 Queue 未初始化，初始化 Producer / Consumer / Completion 状态；
- 如果出现错误且仍有未完成任务，将 \`poisoned=1\`；
- 后续 Kernel 拒绝继续复用 Poisoned Queue。

### 6.2 KVIP 自有 WQE 路径的差异

KVIP \`CompletePrefetch()\` 当前执行：

- Drain CQ；
- 更新 \`Row.error\`；
- 成功时清零 \`Row.pending\`；
- 错误时更新 \`queue->last_error\`；
- 写回 KVAF CoreStatus。

但该路径没有设置 \`queue->poisoned=1\`。

同时，\`SubmitBatchedJobs()\` 会更新 Queue Producer 并发布 Doorbell，但没有在提交前检查 \`queue->poisoned\`。

因此，NextGen 不能仅依靠 Row.error 阻止错误 Queue 被复用。Row 可能在下一轮初始化时被重置，而 Queue 是跨 Graph Replay 持久存在的 Transport 状态。

### 6.3 必须遵守的恢复原则

1. CQ Timeout、CQE Error 或部分提交失败后，标记 Queue Poisoned；
2. 保留错误和未完成状态；
3. 禁止该 Queue 再次提交；
4. 由 KVAF Runtime 管理 Lease / Transport Recovery；
5. 恢复后重新建立 QueueView；
6. 不得通过 KVIP 对 Queue State 执行 \`memset(0)\` 代替恢复。

KVAF Queue State 的所有权属于 KVAF Runtime，不属于 KVIP Workspace。

---

## 7. P0-C6-3 的最小实现建议

本轮不建议立即将 \`SlotLRU\` 接入 KVIP。首先需要确认外部 Policy 的实际生产者。

### 7.1 必须补齐的外部 Policy 契约

对每个 \`group\`、每个 Request，至少保证：

| 检查 | 约束 |
|---|---|
| Tensor | NPU、int32、contiguous |
| Shape | \`[batch, 2048]\` |
| 物理范围 | 每个被接受的 Slot 满足 \`0 <= slot < resident\` |
| 唯一性 | 同一 Request 的被接受 Slot 不重复 |
| 有效数量 | Admission 不超过有效候选前缀 |
| 可驱逐性 | 不包含 pinned / reserved / 正在使用的 Slot |
| Generation | 候选数组与当前 Cache Policy Generation 一致 |
| 生命周期 | 本轮 Submit / CQ / Resolver 完成前不重排候选数组 |

若外部 Policy 只能提供固定 2048 项数组，必须明确约定 2048 项全部有效；若允许 \`-1\` 作为尾部无效标记，则必须同时提供有效数量，Admission 不得超过该数量。

### 7.2 避免每次 Forward 的 Host 同步

不建议为了检查 LRU 内容，在每次 Forward 前把 NPU Tensor 拷回 Host。

优先方案：

- 在外部 Policy 生成或更新候选列表时完成范围、唯一性和有效长度检查；
- 通过 Policy 自身的 Generation 管理候选列表版本；
- KVIP Binding 只接收已经满足契约的候选数组；
- 如果 Policy 无法提供可信的 Generation / 有效长度，再单独设计 Device-side Contract Gate。

### 7.3 NextGen Service 最小修改范围

建议新增独立 Service，不改旧 FastService 的候选扫描：

1. 接收 CandidateIds；
2. 校验 Candidate State 的 Generation / Phase / Error；
3. 获取本 Request 有效 LRU Slot 数量；
4. 计算实际 AcceptedCount；
5. 准备 per-request cfg；
6. 复用 \`SubmitBatchedJobs(jobsBase, jobsStride=2048)\`；
7. 更新 Row.slots / Row.requests 和 NextGen Submit 状态；
8. 让原有唯一 CQ Consumer 完成传输；
9. CQ 成功后再发布 Residency；
10. CQ 错误时设置 Queue Poison 并进入 KVAF Recovery。

旧 Generic LI Forward 保持不变。

---

## 8. 下一轮验证矩阵

### 8.1 LRU Contract

| 场景 | 预期 |
|---|---|
| 2048 个有效且唯一 Slot | 全部可接受 |
| 有效 Slot 只有 512 个 | AcceptedCount 不超过 512 |
| 候选中存在 -1 | 该位置不得生成 WQE |
| 候选 Slot >= resident | 拒绝本 Request |
| 候选 Slot 重复 | 拒绝或在 Admission 前修复，不允许别名写入 |
| LRU Generation 过期 | 拒绝本 Request |
| 多 Request 使用相同 Slot 编号 | 依据各自独立 Output Row 验证，不误判为跨 Request 冲突 |

### 8.2 Submit / CQ

- CandidateCount = 0；
- CandidateCount = 1；
- CandidateCount = 256；
- CandidateCount = 2048；
- Admission 部分接受；
- 单 Request 多个 WQE Bank；
- SQ Ring Wrap；
- 多 Request 并发；
- CQ Timeout；
- CQE Error；
- Poisoned Queue 二次提交必须被拒绝；
- KVAF Recovery 后重新建立 QueueView。

### 8.3 真实集成

- BS16；
- History = 32K / 512K；
- 真实 Score → Local → Global → Finalize → Candidate；
- Candidate IDs 与 Host Oracle 一致；
- WQE Local Address 与 Policy LRU Slot 一致；
- MappingJournal 与 changeSlots 一致；
- CQ 成功后 Resolver 正确发布 Residency；
- 连续 Graph Replay 无旧 Candidate / Mapping / Queue 状态泄漏；
- BS4 回归。

### 8.4 性能指标

正确性通过后才比较：

- Candidate / Admission Host 与 Device P50；
- Submit P50 / P95；
- CQ Drain P50 / P95；
- Resolver 增量开销；
- Prefetch 与后续 Score 的实际重叠时间；
- TPOT P50 / P95；
- HBM 流量和有效 Prefetch 命中率。

本轮没有性能数据，不作性能收益判断。

---

## 9. 未关闭问题与下一步阻断项

### Blocker A：外部 Policy 生产者

需要找到实际创建和更新以下字段的源码：

- \`policy.spare_slots\`
- \`policy.fused_fetch_rows\`
- \`policy.fused_reserved_hot\`

重点核对：

1. \`spare_slots\` 在哪里分配；
2. 哪个函数填充物理 Slot；
3. LRU 访问反馈在哪里提交；
4. 每个 Request / Group 的有效 Slot 数量如何确定；
5. LRU 更新与 Graph Replay 是否可能并发；
6. 是否有 Generation / Version 防止旧候选被使用。

当前 KVIP 仓库只展示了消费边界，没有包含该 Policy 的实现。

### Blocker B：NextGen Submit Adapter

需要独立实现 per-request cfg 准备和 Row 状态管理，不能把 P1 的 Submit Helper 误认为完整 Service。

### Blocker C：Queue Poison 与 NextGen CQ 状态桥接

需要继续保持唯一 CQ Consumer，并把 CQ 完成、错误和 Poison 状态正确回写到 NextGen Request State。

### 当前阶段结论

**C6-3A 已完成源码边界定位，但尚未达到可以开放 NextGen 非零 Prefetch 的条件。**

在 Blocker A 关闭前，不应假设 LRU Slot 的值、有效数量和 Generation 是正确的。

---

## 10. 本次交付与验证声明

### 本次已完成

- KVIP P1 分支源码扫描；
- \`SlotLRU\` 算法与测试审计；
- \`policy.spare_slots\` 实际绑定路径确认；
- \`LIFetchBinding\` 数据类型、形状、指针和 Reset 行为审计；
- \`PhysicalSlot\`、\`BatchBuild\`、\`RecordPrefetchSlot\`、Residency Publish 数据链审计；
- \`SubmitBatchedJobs\` 的输入、Row、SQ、Doorbell 契约审计；
- KVIP / KVAF Queue Poison 与恢复协议交叉审计；
- 本阶段 Markdown 入库。

### 本次未执行

- 未修改 KVIP 生产源码；
- 未修改 \`SlotLRU\`；
- 未修改 Prefetch Candidate / Submit / CQ Kernel；
- 未编译；
- 未运行 A5 NPU；
- 未进行 Eager / Graph Replay 性能测试；
- 未宣称 Prefetch 全链路 PASS。

### 下一阶段

P0-C6-3B：取得外部 Policy 的实际生产者源码，关闭 LRU Slot 来源、有效数量和 Generation 契约；之后再提交独立 NextGen Prefetch Service 的最小 Diff。

---

## 11. 关键源码索引

### KVIP

- [VLLM selector / group_scratch](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/selector.py)
- [VLLM Binding](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/binding.py)
- [LIFetch Binding](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/operators/lifetch/binding.py)
- [LRU implementation](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/cache/lru.py)
- [LRU unit test](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/tests/cache/test_lru.py)
- [PhysicalSlot metadata helpers](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/common/lifetch/cache_metadata.h)
- [Prefetch WQE / Submit helper](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h)
- [CQ completion worker](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h)
- [P1 B16 Submit extraction record](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/docs/nextgen/milestones/NEXTGEN_PREFETCH_REUSE_P1_B16_SUBMIT_EXTRACTION_20261202.md)

### KVAF

- [Direct-URMA BatchGet ABI at recorded A5 baseline](https://github.com/zxdgongjue-spec/KVAF/blob/87e261ae4d07d4868cfdbb306d15f3f137edfc3d/access_operator/algorithms/get/direct/urma_aiv/include/batch_get_abi.h)
- [Direct-URMA BatchGet AIV kernel](https://github.com/zxdgongjue-spec/KVAF/blob/87e261ae4d07d4868cfdbb306d15f3f137edfc3d/access_operator/algorithms/get/direct/urma_aiv/kernel/execute_batch_get_aiv.asc)
- [AIV Execution Resources](https://github.com/zxdgongjue-spec/KVAF/blob/87e261ae4d07d4868cfdbb306d15f3f137edfc3d/access_operator/providers/urma_aiv/execution_resources.cc)
- [KVAF Recovery Dispatcher](https://github.com/zxdgongjue-spec/KVAF/blob/87e261ae4d07d4868cfdbb306d15f3f137edfc3d/runtime/execution/execution_dispatcher.cc)
