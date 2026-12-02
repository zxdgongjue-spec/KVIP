# NextGen Prefetch P0-C6A：KVAF CachePolicy LRU Producer 与异步反馈生命周期审计

日期：2026-12-02

## 0. 审计基线

### KVIP

- Repository: \`zxdgongjue-spec/KVIP\`
- Branch: \`experiment/nextgen-v4-prefetch-reuse-p1\`
- 生产源码审计基线：\`cfd177e97e19369e01394d7d143db1a4755cd6cb\`
- 前一阶段文档提交：\`14e3044a06de8b29048a04bc8bad62e64dd9e7cd\`

### VLLM / KVAF Policy

- Repository: \`zxdgongjue-spec/gitcode_proj\`
- Branch: \`v0.30.0rc2\`
- Audited HEAD: \`30c69f40a867e39883f3a9d19b716bd4d093236e\`
- Main file: \`vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py\`
- Main file blob: \`6e2e7b6fbabaaf8f478b2c8576a76e603b724e0e\`

### 本轮目标

关闭上一阶段 P0-C6-3A 的外部 Policy 来源问题，确认：

1. \`policy.spare_slots\` 的生产者；
2. \`SlotLRU\` 如何生成 Victim；
3. \`hot_snapshot\` 如何进入设备 Tensor；
4. 实际访问反馈如何更新 LRU；
5. 异步反馈是否会造成候选数组并发写入或跨 Forward 状态污染；
6. Shared Index Group、Padding Row 是否存在特殊约束。

本轮为源码审计和文档提交，没有修改生产源码，没有编译，没有执行 A5 NPU 测试。

---

## 1. 执行摘要

### 1.1 外部 LRU 生产者已经找到

上一阶段只在 KVIP 仓库内追踪到：

\`\`\`
policy.spare_slots[group, :batch]
    -> group_scratch()
    -> LIFetchBinding
    -> Context.lruSlots
\`\`\`

本轮继续追踪到真正的生产者：

\`\`\`
KVAF DecodeHotCache
    -> RequestFeedback.lru
    -> SlotLRU.hot_snapshot
    -> committed_candidates()
    -> DecodeHotCache.spare_slots
    -> H2D copy
    -> KVIP group_scratch()
    -> Context.lruSlots
\`\`\`

因此，上一阶段的 Blocker A 已在源码层面关闭。

### 1.2 LRU 不需要由 NextGen 重新实现

实际 Policy 已经负责：

- 每 Request / Layer 的 LRU 状态；
- Victim 候选生成；
- 候选物理 Slot 与 reserved-hot 映射；
- H2D 候选数组更新；
- Forward 后实际访问反馈；
- 异步 LRU 更新；
- Request Release 时等待反馈完成。

NextGen 应复用这条链，不应新增第二套 LRU 管理器。

### 1.3 当前仍需处理的工程约束

| 项目 | 结论 | 状态 |
|---|---|---|
| Policy 生产者 | \`DecodeHotCache\` | 已找到 |
| LRU 算法 | KVIP \`SlotLRU\` | 已找到 |
| 候选快照 | \`hot_snapshot\` | 已确认 |
| 候选设备数组 | \`spare_slots\` | 已确认 |
| 候选与 reserved-hot 同源 | 同一份 candidates 生成 | 已确认 |
| 反馈数据来源 | 实际 Index Destinations | 已确认 |
| 反馈并发 | 单 Worker + 双缓冲 | 已确认 |
| Feedback Generation | 有 stale / duplicate guard | 已确认 |
| Snapshot Generation | 没有显式随设备候选传递 | 可观测性缺口 |
| Shared Group Follower | 候选数组不填充 | Service 必须跳过 |
| Padding Row | 候选数组为零初始化 | Service 必须跳过 |
| A5 运行时时序 | 尚未实测 | 待验证 |

---

## 2. 真实 LRU 数据生产链

### 2.1 Policy 创建设备候选数组

源码：\`vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py\`

\`DecodeHotCache.__init__()\` 创建：

\`\`\`python
self.spare_slots = torch.zeros(
    (layers, batch, TOPK),
    dtype=torch.int32,
    device=pool.device,
)
\`\`\`

其中：

- \`layers\`：Policy 管理的物理 Cache Group 数量；
- \`batch\`：最大 Request 数量；
- \`TOPK\`：2048；
- Tensor 位于 KV Cache Pool 对应的设备上。

同时还创建：

\`\`\`python
self.spare_bitmap
self.fused_reserved_hot
self.fused_fetch_rows
\`\`\`

这些对象分别服务于原始 LRU Bitmap、Reserved Hot Slot 和 KVIP Fetch Row。

### 2.2 CacheFeedbackManager 创建每 Request 的 SlotLRU

\`CacheFeedbackManager.__init__()\`：

\`\`\`python
from kvip.cache.lru import SlotLRU, warmup

warmup()
self.row_factory = SlotLRU
self.executor = ThreadPoolExecutor(
    max_workers=1,
    thread_name_prefix="kvaf-lru",
)
self.feedback_buffers = [{}, {}]
\`\`\`

因此：

- 每个 Request / 独立 Index Group 持有自己的 LRU 状态；
- Shared Index Group 可以共享同一个 LRU 对象；
- LRU 更新通过一个 Worker 串行执行；
- Feedback Host Buffer 使用双缓冲。

\`CacheFeedbackManager.prepare()\` 为每个 Request 建立 \`RequestFeedback(state, lru)\`，并记录当前 \`generation\`。

Shared Group 的 Follower 使用 Owner 的同一个 LRU 对象，不重复维护一套 LRU。

### 2.3 首次 Forward 的候选初始化

\`DecodeHotCache.prepare()\` 读取：

\`\`\`python
candidates, bitmap = getattr(
    item.lru, "hot_snapshot", (None, None)
)
\`\`\`

当 \`hot_snapshot\` 尚不存在时，使用：

\`\`\`python
candidates = np.arange(TOPK, dtype=np.int32)
bitmap = np.zeros(NATIVE_BITMAP_WORDS, np.int32)
bitmap[: TOPK // 32] = -1
\`\`\`

这代表冷启动时先使用物理 Slot：

\`\`\`
[0, 1, 2, ..., 2047]
\`\`\`

这不是已完成 LRU 反馈后的真实最近最少使用顺序，而是一个确定性的初始候选列表。

第一次真实反馈完成后，Policy 才会生成真正的 LRU Snapshot。

### 2.4 LRU 候选重排

当启用 \`fused_reserved_hot\` 时，Policy 调用：

\`\`\`python
candidates = committed_candidates(
    candidates,
    tail_begin,
    self.history_capacity,
)
\`\`\`

该函数位于 KVIP：

\`python/kvip/adapters/vllm/inputs.py\`

其核心逻辑：

\`\`\`python
limit = min(committed, resident)
if limit == resident:
    return candidates

eligible = candidates[candidates < limit]
missing = np.setdiff1d(
    np.arange(limit, dtype=np.int32),
    eligible,
    assume_unique=True,
)
return np.concatenate(
    (eligible, missing, candidates[candidates >= limit])
)[: len(candidates)]
\`\`\`

作用：

1. 保留 LRU 顺序中已经属于 Committed Prefix 的候选；
2. 将尚未出现在候选列表中的 Committed Slot 补齐；
3. 将 Committed Prefix 之外的候选放在后面；
4. 保持固定 2048 项 ABI。

因此，它不是简单截断 LRU 列表，而是为原始 v9 顺序分配器调整候选优先级。

该实现依赖输入候选唯一且在物理范围内。当前输入来自 SlotLRU 或冷启动 \`arange\`，满足这一前提。

---

## 3. LRU 与 Reserved Hot 必须使用同一份候选快照

在 \`DecodeHotCache.prepare()\` 中：

\`\`\`python
candidate_values[i, row_index] = candidates
reserved_values[i, row_index, candidates] = ordinals
\`\`\`

随后执行：

\`\`\`python
self.spare_slots.copy_(
    candidates_host,
    non_blocking=self.pool.on_npu,
)
self.fused_reserved_hot.copy_(
    reserved_host,
    non_blocking=self.pool.on_npu,
)
\`\`\`

这里形成一个重要的一致性关系：

\`\`\`
spare_slots[request][ordinal] = physical_slot
reserved_hot[request][physical_slot] = ordinal
\`\`\`

也就是说：

- \`spare_slots\`：逻辑 Prefetch Slot 到物理 Hot Slot 的映射；
- \`reserved_hot\`：物理 Hot Slot 到本轮预留序号的反向映射。

两份数组必须来自同一份 \`candidates\` 快照。

KVIP Candidate Predicate 会使用 \`reserved_hot\` 判断某些 Hot Token 是否已经被当前轮次预留，避免后续计算把即将被覆盖的 Slot 当成仍然有效的 Hit。

**NextGen 不得单独重排 \`spare_slots\`，也不得重新生成 \`reserved_hot\`。**

NextGen 应直接复用 Policy 提供的两份设备 Tensor。

---

## 4. KVIP Binding 的实际接入

KVIP：

\`python/kvip/adapters/vllm/selector.py\`

\`\`\`python
def group_scratch(policy, workspace, batch, group):
    scratch = dict(workspace.scratch)
    scratch["rows"] = policy.fused_fetch_rows[group, :batch]
    scratch["lru_slots"] = policy.spare_slots[group, :batch]
    scratch["reserved_hot"] = policy.fused_reserved_hot[group, :batch]
    return scratch
\`\`\`

KVIP：

\`python/kvip/adapters/vllm/binding.py\`

\`_bind_selectors()\` 对每个物理 Group 调用：

1. \`group_scratch()\`；
2. \`LIFetchBinding(..., scratch=scratch)\`；
3. \`DirectIndexUpdate(...)\`；
4. \`bind_group_selector(...)\`。

因此正常 VLLM Adapter 路径中的：

\`\`\`
Context.lruSlots
\`\`\`

确实指向 Policy 的：

\`\`\`
policy.spare_slots[group, :batch]
\`\`\`

并非 KVIP Workspace 的默认零初始化数组。

---

## 5. SlotLRU 的有效候选数量

### 5.1 实际初始化参数

\`CacheFeedbackManager._commit()\` 构造每 Request 的反馈任务：

\`\`\`python
(
    row.lru,
    self.policy.slot_capacity,
    self.policy.history_capacity,
    self.policy.history_capacity,
)
\`\`\`

提交时：

\`\`\`python
lru.resize(*resize)
lru.commit(values)
lru.hot_snapshot = (
    lru.slots[0].copy(),
    lru.bitmap[0].copy(),
)
\`\`\`

因此 LRU 的 Active Hot Slot 范围由：

\`\`\`
history_capacity
\`\`\`

决定。

\`SlotLRU.resize()\` 生成：

\`\`\`
valid_candidate_count = min(TOPK, history_capacity)
\`\`\`

当前 KVIP / KVAF Policy 默认：

\`\`\`
TOPK = 2048
MAX_QUERIES = 4
HISTORY = MAX_QUERIES * TOPK = 8192
\`\`\`

如果运行时没有覆盖 \`hot_tokens\`，默认 History Capacity 为 8192，足以生成完整 2048 项有效候选。

如果运行时覆盖了 \`hot_tokens\`，必须确认：

\`\`\`
history_capacity >= 2048
\`\`\`

否则 SlotLRU 的候选尾部会出现 \`-1\`，不能允许 Admission 将无效候选提交为 WQE。

### 5.2 当前实现为什么不会只产生少量候选

\`SlotLRU.resize()\` 使用：

\`\`\`python
lru.resize(history_capacity, history_capacity)
\`\`\`

其 Active 是整个物理 Hot Slot 容量，不是当前 Request 已写入的 Token 数量。

实际已提交 Token 前缀由 \`committed_candidates(candidates, tail_begin, history_capacity)\` 单独处理。

所以当 \`history_capacity >= 2048\` 时，候选列表可保持 2048 个有效物理 Slot，其中既包括已提交前缀的 Victim，也包括尚未被 Token 占用的 Hot Slot。

这也是为什么不能把 \`tail_begin\` 直接当成 LRU 的 Active Capacity。

---

## 6. Forward 后的真实 LRU 反馈

### 6.1 反馈数据来自真实 Index Destinations

\`DecodeHotCache.finish()\` 在 Indexer Selector 路径执行：

\`\`\`python
manager.submit_feedback(
    self.destinations[: self.group_count, :queries],
    generation=manager.generation,
    device_errors=self.fused_errors[:, :batch],
    fetch_rows=self.fused_fetch_rows[:, :batch],
)
\`\`\`

这里提交的是实际 Forward 的 Index Destination，而不是：

- Candidate IDs；
- Prefetch Accepted IDs；
- WQE 提交数量；
- 预测命中数量。

这点很重要：LRU 反馈依据真实 Resolver / Index Update 结果更新。

### 6.2 Feedback Generation 保护

\`CacheFeedbackManager.submit_feedback()\` 检查：

\`\`\`python
if generation != self.generation or generation == self.submitted_generation:
    raise RuntimeError("Stale or duplicate LIDU feedback")
\`\`\`

因此：

- 反馈必须属于当前 Forward Generation；
- 同一 Generation 不能重复提交；
- 旧 Forward 的反馈不能直接覆盖新 Generation 的状态。

\`release(req_id)\` 会先：

\`\`\`python
self.wait_pending()
self.policy.release(req_id)
self.generation += 1
\`\`\`

避免 Request 释放后，旧反馈仍在后台更新该 Request 的 LRU。

### 6.3 D2H 与 CPU LRU 更新异步执行

NPU Destination 通过独立 Copy Stream 拷贝到 pinned Host Buffer。

Worker 在：

\`\`\`python
ready.synchronize()
\`\`\`

之后才读取 Host 数据。

双缓冲容量为 2：

- 正常情况下异步提交；
- 两个 Buffer 都被占用时，等待最早的任务；
- 单 Worker 保证 LRU Commit 顺序；
- \`close()\` 和 \`release()\` 会等待未完成反馈。

这避免了在 Model Launch 线程上每轮强制同步 D2H。

### 6.4 整帧校验后再更新 LRU

\`CacheFeedbackManager._commit()\`：

1. 检查 Device Error；
2. 检查 Feedback Destination 范围；
3. 先收集整帧所有 Request 的更新任务；
4. 全部验证通过后才修改 LRU；
5. 对每个 Request 执行 \`resize()\` 和 \`commit()\`；
6. 保存新的 \`hot_snapshot\`。

反馈范围检查：

\`\`\`python
if np.any(values < -1) or np.any(values >= capacity):
    raise ValueError("LIDU feedback points outside request HBM slots")
\`\`\`

随后：

\`\`\`python
lru.commit(values[values >= 0])
\`\`\`

SlotLRU 的 Active 只覆盖 Hot History，因此 ABC Tail 不进入 Hot LRU 链。

---

## 7. 异步反馈的时序判断

### 7.1 已确认的同步边界

| 机制 | 保护对象 | 是否等待 CPU LRU Commit |
|---|---|---|
| \`DecodeHotCache._join_prefetch()\` | Layerwise Prefetch / KVAF Transport | 否 |
| \`done[ring]\` | H2D Host Staging Buffer 复用 | 否 |
| \`feedback_read_done\` | D2H Feedback Buffer 复用 | 否 |
| \`CacheFeedbackManager.poll_feedback()\` | 回收已完成 CPU Future | 仅 Poll |
| 双 Buffer Queue Full | 限制未完成 Feedback 数量 | 等待最老 Future |
| \`release()\` / \`close()\` | Request / Runtime 生命周期 | 是 |

这些机制保护的是不同资源，不能互相替代。

### 7.2 LRU Snapshot 可能滞后一轮或多轮

\`CacheFeedbackManager.prepare()\` 只调用：

\`\`\`python
self.poll_feedback()
\`\`\`

它不会无条件等待所有 LRU Feedback Future。

因此，当后台 Worker 尚未完成时，当前 Decode Prepare 可能继续使用上一次已经提交的：

\`\`\`
item.lru.hot_snapshot
\`\`\`

这是当前实现的异步 LRU 语义，不是意外的同步遗漏。

### 7.3 是否存在数组并发写入

当前实现有一个积极的性质：

\`\`\`python
lru.hot_snapshot = (
    lru.slots[0].copy(),
    lru.bitmap[0].copy(),
)
\`\`\`

Worker 更新的是 LRU 内部数组，随后将新数组的独立 Copy 赋给 \`hot_snapshot\`。

Decode Prepare 读取的是 Snapshot Copy，而不是直接读取正在被 \`SlotLRU.commit()\` 修改的内部数组。

因此，按当前 Python 对象生命周期：

- Prepare 可能读到上一版 Snapshot；
- 也可能读到新 Commit 完成后的 Snapshot；
- 不应读到正在原地修改的 \`lru.slots\` 半成品。

这解决了直接共享可变 LRU 数组的主要并发风险。

### 7.4 剩余问题是候选新鲜度，不是数组撕裂

当前没有把：

- \`SlotLRU.version\`；
- \`hot_snapshot\` 对应的 Feedback Generation；
- 最终复制到 \`spare_slots\` 的 Snapshot Version；

作为显式元数据传递到 KVIP。

所以当前系统能保证候选列表在一次 Forward 内保持稳定，但无法直接从 Device 侧观察候选列表比最新 Feedback 落后多少代。

建议后续增加轻量级 Host Profiling：

\`\`\`
feedback_generation
lru_version
snapshot_version
candidate_upload_generation
\`\`\`

先统计真实延迟分布，再决定是否需要调整异步反馈策略。

**不建议为追求最新 LRU 而直接在每个 Forward 前增加 Host Synchronize。** 这会破坏当前异步反馈设计，且可能把 LRU 更新开销重新引入 TPOT。

---

## 8. Shared Index Group 与 Padding Row 约束

### 8.1 Shared Group 只由 Owner 维护候选

\`DecodeHotCache.bind_shared_plans()\` 生成：

- \`plan_owners\`
- \`plan_layers\`
- \`plan_members\`
- \`plan_rows\`

\`DecodeHotCache.prepare()\` 中：

\`\`\`python
owns_map = i == self.plan_owners[i]
\`\`\`

只有 Owner Group 会填充：

- \`candidate_values\`
- \`reserved_values\`
- \`bitmap_values\`

Follower Group 的候选数组保留初始化值。

\`CacheFeedbackManager._bind_shared_plans()\` 同时将：

\`\`\`python
self.feedback_layers = self.policy.plan_layers
\`\`\`

因此 LRU Feedback 也只对 Owner Group 提交一次。

**NextGen Service 必须尊重 \`plan_owners\` / \`plan_layers\`，不能对 Shared Follower 再独立提交 Prefetch。**

### 8.2 Padding Row 不能使用零值候选

每次 Decode Prepare 开始时：

\`\`\`python
candidate_values.fill(0)
reserved_values.fill(-1)
\`\`\`

随后只填充真实 Request 行。

所以 Padding Row 的 \`spare_slots\` 可能是零值，但它并不代表 2048 个有效的物理 Slot 候选。

NextGen Service 必须根据 Candidate State / Request Active 状态跳过 Padding Row，不能仅凭 \`ctx->lruSlots != nullptr\` 就允许提交。

---

## 9. 对 NextGen Prefetch Service 的直接约束

本轮 Policy 审计后，NextGen 的 LRU 接入方案可以收敛为：

### 9.1 不新增 LRU 数据结构

直接使用：

\`\`\`
ctx->lruSlots
ctx->reservedHot
\`\`\`

两者都来自当前 Policy Prepare 的同一份候选快照。

### 9.2 Admission 的物理 Slot 预算

\`\`\`
valid_lru_count = min(2048, history_capacity)

accepted_count <= min(
    candidate_count,
    remaining_prefetch_budget,
    remaining_window_budget,
    valid_lru_count
)
\`\`\`

在 \`history_capacity >= 2048\` 的当前默认配置下，LRU 候选容量为 2048。

若未来支持小于 2048 的 Hot History，必须增加显式配置门控或有效候选数量限制。

### 9.3 Service 必须只使用当前 Forward 的快照

- 不从 Host 重新生成 LRU；
- 不在 Service 中调用 \`SlotLRU.commit()\`；
- 不重新排列 \`spare_slots\`；
- 不单独更新 \`reserved_hot\`；
- 不在 CQ 完成前更新 Policy LRU；
- 不对 Shared Follower / Padding Row 提交。

### 9.4 LRU 更新仍由原有 Feedback 路径负责

\`\`\`
NextGen Candidate
    -> Admission
    -> SubmitBatchedJobs
    -> CQ Complete
    -> Resolver / Index Update
    -> DecodeHotCache.finish()
    -> CacheFeedbackManager.submit_feedback()
    -> SlotLRU.commit()
    -> hot_snapshot
    -> next Decode Prepare
\`\`\`

这条链避免了 NextGen 和 KVAF Policy 同时维护两套 LRU。

---

## 10. 下一轮最小验证矩阵

### Policy / LRU

| 场景 | 验证内容 |
|---|---|
| 冷启动 | \`hot_snapshot=None\` 时使用 \`arange(2048)\` |
| 首次 Feedback | resize + commit 后生成真实 Snapshot |
| 2048 候选 | 范围合法且无重复 |
| Committed Prefix < 2048 | \`committed_candidates\` 补齐前缀 |
| Shared Group | 只有 Owner 有有效候选 |
| Padding Row | 不提交零值候选 |
| Feedback 延迟 | 允许读取旧 Snapshot，但不得读到半更新数组 |
| 双 Buffer 满 | 只等待最老 Feedback，不无限堆积 |
| Request Release | 等待反馈后释放 LRU |
| Device Error | 不提交失败 Forward 的 LRU Feedback |

### NextGen Service

- CandidateCount = 0 / 1 / 256 / 2048；
- AcceptedCount 受 Policy LRU 预算限制；
- WQE Local Address 与 \`spare_slots\` 对应；
- \`reserved_hot\` 与 \`spare_slots\` 使用同一 Snapshot；
- Candidate / Submit / CQ / Resolver 期间候选指针保持稳定；
- Shared Owner / Follower 不重复提交；
- Padding Row 不生成 WQE；
- 连续 Graph Replay 无旧 Snapshot / Row / Mapping 泄漏。

### A5 性能验证

正确性通过后记录：

- LRU Snapshot Generation Lag；
- Candidate Admission 数量；
- Prefetch WQE 数量；
- 实际 CQ Completed Batches；
- Prefetch 命中率；
- 因 LRU 反馈滞后造成的额外冷 Miss；
- Prefetch 与后续 Score 的重叠比例；
- TPOT P50 / P95。

本轮没有 A5 性能数据，不作收益声明。

---

## 11. 阶段结论

### 已关闭

- 外部 Policy 生产者已找到；
- SlotLRU 到 hot_snapshot 的生成链已确认；
- hot_snapshot 到 spare_slots 的设备更新链已确认；
- spare_slots / reserved_hot 同源关系已确认；
- Forward 后实际 Destination Feedback 已确认；
- Feedback Generation、双缓冲、单 Worker、Release 等生命周期保护已确认。

### 尚未验证

- A5 实际运行的 \`history_capacity\` / \`hot_tokens\`；
- 实际 Feedback Lag 的代数和时间分布；
- Shared Group 在 NextGen 新 Service 中的 Owner-only 调度；
- Padding Row 的 Service Gate；
- NextGen Submit / CQ / Resolver 的完整运行时正确性；
- Queue Poison 与 KVAF Recovery 的实际故障注入。

### 下一阶段：P0-C6-3B

可以开始设计独立 NextGen Prefetch Service：

1. 复用 Policy 的 \`spare_slots\` 和 \`reserved_hot\`；
2. 直接使用 CandidateIds，\`jobsStride=2048\`；
3. 只为 Owner Group / Active Request 构建 Submit cfg；
4. Admission 受 Policy LRU 有效预算限制；
5. 复用 \`SubmitBatchedJobs()\`；
6. Row.slots / Row.requests 由 Service 更新；
7. Row.pending 只由 BatchBuild 的最终提交阶段更新；
8. CQ 继续使用唯一 CompletePrefetch Consumer；
9. CQ 成功后再发布 Residency；
10. CQ 错误时执行 Queue Poison / KVAF Recovery。

**P0-C6A 已完成源码级闭环。下一阶段可以进入 Service 适配设计与最小 Diff，但仍需通过 Host Contract、Eager、Graph Replay 和 A5 故障测试后才能开放生产 Prefetch。**

---

## 12. 关键源码索引

### gitcode_proj：实际 KVAF Policy

- [DecodeHotCache / spare_slots / Prepare](https://github.com/zxdgongjue-spec/gitcode_proj/blob/30c69f40a867e39883f3a9d19b716bd4d093236e/vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py)
- [CacheFeedbackManager / SlotLRU / Feedback Commit](https://github.com/zxdgongjue-spec/gitcode_proj/blob/30c69f40a867e39883f3a9d19b716bd4d093236e/vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py)
- [KVAF LRU layout constants](https://github.com/zxdgongjue-spec/gitcode_proj/blob/30c69f40a867e39883f3a9d19b716bd4d093236e/vllm_ascend/distributed/kv_transfer/kvaf/layout.py)

### KVIP：候选绑定与消费

- [VLLM selector / group_scratch](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/selector.py)
- [VLLM Binding](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/binding.py)
- [committed_candidates](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/inputs.py)
- [SlotLRU](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/cache/lru.py)
- [PhysicalSlot metadata helpers](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/common/lifetch/cache_metadata.h)
- [BatchBuild / SubmitBatchedJobs](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h)
- [P0-C6 initial Runtime audit](https://github.com/zxdgongjue-spec/KVIP/blob/experiment/nextgen-v4-prefetch-reuse-p1/docs/nextgen/milestones/NEXTGEN_PREFETCH_P0_C6_RUNTIME_SLOT_LIFECYCLE_AUDIT_20261202.md)
