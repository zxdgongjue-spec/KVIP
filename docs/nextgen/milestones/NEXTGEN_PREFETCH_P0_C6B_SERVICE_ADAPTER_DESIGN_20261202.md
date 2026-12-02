# NextGen Prefetch P0-C6B：独立 Service Kernel 与 Resolver/CQ 接入设计

日期：2026-12-02

## 0. 审计基线

- KVIP：zxdgongjue-spec/KVIP
- KVIP Branch：experiment/nextgen-v4-prefetch-reuse-p1
- KVIP 生产源码审计基线：cfd177e97e19369e01394d7d143db1a4755cd6cb
- VLLM / KVAF Policy：zxdgongjue-spec/gitcode_proj
- Policy Branch：v0.30.0rc2
- Policy Commit：30c69f40a867e39883f3a9d19b716bd4d093236e
- Policy Source：vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py

本报告是代码改动前的 Service Adapter 设计审计。没有修改生产源码，没有编译，没有执行 A5 NPU 测试。

---

## 1. 本轮最重要的结论

### 1.1 现有 Resolver Kernel 不会重复提交 Prefetch

KVIP streaming.cpp 中的 Resolver 主流程：

~~~cpp
if (role == 0) {
    Producer(a, b);
    FinalizeStreaming(a, b);
}
~~~

Producer 的职责是：

1. 使用 ctx->changes；
2. 使用 ctx->lruSlots；
3. 使用 row->slots；
4. 调用 PublishPrefetch()；
5. 执行 Resolver 相关工作。

它不调用 FastService() 或 SubmitBatchedJobs()。

因此 NextGen 可以在 Resolver Kernel 之前单独提交 WQE，再复用原有 Resolver。

正确调用顺序：

~~~
Finalize
  -> NextGen Candidate Kernel
  -> NextGen Prefetch Service Kernel
  -> Streaming Resolver / CompletePrefetch
  -> Residency Publish
~~~

### 1.2 不应复用整个 FastService

旧 FastService 同时负责旧 TopK / Locations 扫描、UnionColdTopk、Covered Bitmap、旧 Epoch、Admission、Row 更新和 Submit。

NextGen 已经独立产生 CandidateIds，因此不应再次调用整个 FastService。

正确复用边界是：

**复用 P1 抽取的 SubmitBatchedJobs()，不复用旧 Candidate 扫描和旧 FastService 调度。**

---

## 2. NextGen Candidate 输出已经满足 Service 输入要求

### 2.1 Workspace 布局

nextgen_prefetch_abi.h 的 PrefetchWorkspaceHeader 提供：

- request_state_offset / request_state_stride_bytes
- bitmap_offset / bitmap_stride_bytes
- candidate_ids_offset / candidate_ids_stride_bytes
- candidate_capacity
- validation_status

每 Request 的 PrefetchRequestState 提供：

- generation / phase / error
- candidate_count / accepted_count
- submitted_wqes / submitted_batches / completed_batches
- transport union

Candidate Kernel 成功后：

~~~
phase = Filtered
candidate_count = N
candidate_ids[0:N] = unique cold Token IDs
~~~

Candidate Kernel 的 Bitmap 已经对四个 Query 的候选 Token 去重。

因此 Service 不需要再次执行 Query Union、扫描 Global TopK、创建第二份去重 Bitmap，或把 CandidateIds 复制到 ctx->locations。

### 2.2 Candidate State 的 Union 必须在 Kernel 边界后复用

Candidate 阶段使用 transport union 前半部分的 prefix_scratch。

Service 阶段可以复用 transport，但必须满足：

1. Candidate Kernel 已经结束；
2. Service 在同一 Stream 的后续 Kernel 中执行；
3. Service 不再读取 prefix_scratch；
4. 写入 transport 后执行必要的 Cache Clean / Fence；
5. Resolver Kernel 在 Service Kernel 之后执行。

不能在 Candidate Kernel 尚未完成时并发覆盖这个 Union。

---

## 3. 新增独立 NextGen Prefetch Service Kernel

### 3.1 推荐接口

新增独立 Device Kernel：

~~~cpp
extern "C" __global__ __aicore__
void v9_nextgen_prefetch_service_kernel(
    GM_ADDR prefetch_args,
    GM_ADDR bindings);
~~~

推荐一 Request 一个 Service Block：

~~~
service_blocks == batch == 16
lane = GetBlockIdx()
serviceLanes = batch
~~~

P0 当前约束为 BS16、每 Request 一个 CandidateIds 列表、Candidate Capacity 2048、WQE Bank 256。

每个 Service Block 只处理一个 Request，不跨 Request 共享 Row / Queue 状态。

### 3.2 CandidateIds 直接传给 SubmitBatchedJobs

Workspace Header 的 candidate_ids_stride_bytes 当前为：

~~~
2048 * sizeof(int32_t) = 8192 Bytes
~~~

SubmitBatchedJobs 的 jobsStride 按 int32 元素计数，不按 Bytes 计数。

所以：

~~~
jobsBase = workspace + candidate_ids_offset
jobsStride = candidate_ids_stride_bytes / sizeof(uint32_t)
           = 2048
~~~

必须避免将 8192 直接作为元素 stride 传入。

### 3.3 Service 处理步骤

每个 Request 的 Service Block：

1. 读取 PrefetchWorkspace Header；
2. 检查 validation_status；
3. 读取 RequestState；
4. 校验 generation == expected_global_epoch；
5. 校验 phase == Filtered；
6. 校验 error == 0；
7. 读取 candidate_count；
8. candidate_count == 0 时不提交；
9. 检查 Row 初始状态；
10. 检查 Queue Poison；
11. 计算 AcceptedCount；
12. 准备 80-word Submit cfg；
13. 更新 Row.slots / Row.requests / Row.suppressed；
14. 调用 SubmitBatchedJobs()；
15. 记录 SQ Head 和 Submit 统计；
16. 更新 PrefetchRequestState；
17. 发布 Service 完成状态。

### 3.4 Admission 公式

当前 NextGen 是 Finalize + Global TopK 后的一次全局 Candidate 提交。

建议：

~~~
accepted_count = min(
    candidate_count,
    args.prefetch_limit - row.requests,
    2048 - row.slots,
    valid_lru_count
)
~~~

其中：

~~~
valid_lru_count = min(2048, history_capacity)
~~~

Candidate Kernel 已限制 args.prefetch_limit <= 2048。当前 A5 目标 resident=16384；仍需在运行时确认 Policy history_capacity 不小于 2048。

### 3.5 关于 windowLimit 的重要区别

旧 Generic LI 的 ctx.prefetchLimit 和 ctx.windowLimit 分别表达全局 Prefetch Budget 和旧增量 Fetch Window Budget。

旧 PrefetchAllowance() 会同时使用 slotLimit、prefetchLimit、transportLimit 和 windowLimit。

但 NextGen Candidate Kernel 已经在 Global TopK 之后一次性生成整个 Request 的 Candidate 列表，不再执行旧的多轮 Candidate 扫描。

gitcode_proj 当前 VLLM Binding 设置：

~~~python
prefetch_limit = config.prefetch_tokens
window_limit = max(1, config.prefetch_tokens // setup.windows)
~~~

如果 NextGen Service 直接套用旧 PrefetchAllowance()，可能将一个全局 Candidate Batch 再次限制为旧的单 Window Budget。

例如：

~~~
args.prefetch_limit = 512
ctx.windowLimit = 128
~~~

若机械使用 windowLimit，NextGen 最终只提交 128，而不是预期的 512。

**建议：NextGen Service 不应机械复用旧 windowLimit 语义。**

应明确校验：

~~~
args.prefetch_limit == ctx.prefetchLimit
args.prefetch_limit == (stream_args.prefetchCount & 0xffff)
~~~

然后按 NextGen 单次全局提交预算进行 Admission。

如果未来需要限制单次 Doorbell 的最大 WQE 数量，应新增独立的 NextGen Service Batch Limit，而不是直接借用旧的增量 Window Limit。

该预算语义应通过 Host Contract 测试固定下来。

---

## 4. Submit cfg 与 Row 状态所有权

### 4.1 Submit cfg 来源

旧 FastService 已经给出完整的 KVAF Submit cfg 构造逻辑。

NextGen Service 应复用同一 ABI 字段布局，但直接使用 CandidateIds。

每 Request 80-word cfg 需要正确准备：

| 字段 | 作用 |
|---|---|
| input[64] | AcceptedCount |
| input[65] | resident + old_row_slots |
| input[66] | Submit 前 Row.pending |
| input[19] | SQ Depth |
| input64[7] | SQ VA |
| input64[8] | SQ Doorbell VA |
| input64[24] | Queue Magic / Initialized |
| input64[25] | SQ Producer |
| input64[34] | Remote Address Table |
| input64[35] | Local Output |
| input64[36] | KVAF Queue State |

Entity 及 Queue State 字段应沿用当前 KVAF ABI 的精确布局，不重新实现 WQE 字段编码。

### 4.2 Row 状态必须先于 Submit 发布

BatchBuild() 在最后一个 WQE Bank 生成时执行：

~~~cpp
row->pending = pending_before_submit + 1;
~~~

正确顺序：

~~~
读取旧 Row
  -> 计算 AcceptedCount
  -> Row.slots += AcceptedCount
  -> Row.requests += AcceptedCount
  -> Row.suppressed += CandidateCount - AcceptedCount
  -> 写回 Row
  -> SubmitBatchedJobs
  -> BatchBuild 更新 Row.pending
~~~

**Service 不得在 SubmitBatchedJobs 之后重新整行写回旧 Row。** 否则可能覆盖 BatchBuild 已经更新的 Row.pending。

### 4.3 Row 与 NextGen State 的对应关系

| 状态 | 更新者 |
|---|---|
| CandidateCount | Candidate Kernel |
| AcceptedCount | NextGen Service |
| Row.slots | NextGen Service |
| Row.requests | NextGen Service |
| Row.suppressed | NextGen Service |
| Row.pending | BatchBuild 最终提交阶段 |
| submitted_wqes | NextGen Service |
| submitted_batches | NextGen Service |
| completed_batches | CompletePrefetch 唯一 CQ Consumer |

当前一个 Candidate 对应一个 READ WQE：

~~~
accepted_count == submitted_wqes
~~~

一次非空 Submit 对每 Request 产生一个 CQ Batch：

~~~
submitted_batches = 1
Row.pending 增量 = 1
~~~

如果未来一个 Request 拆成多个独立 Doorbell / CQ Batch，必须同步调整该计数关系。

---

## 5. Service 与现有 Resolver 的连接

### 5.1 Service 必须更新现有 Resolver 使用的状态

SubmitBatchedJobs() 会调用：

- BatchBuild()
- PhysicalSlot()
- TrackMapping()
- RecordPrefetchSlot()
- FinalBuild()

因此 Service 不需要重新写 Mapping、MappingJournal、ctx->changes、ctx->changeSlots 或 WQE Local Address。

这些由原有 BatchBuild / Submit Helper 完成。

### 5.2 Resolver 消费顺序

下一 Kernel 的 Producer() 使用：

~~~
ctx->changes
ctx->lruSlots
ctx->eventsSrc
ctx->eventsDst
row->slots
~~~

并调用 PublishPrefetch()，随后执行 Resolver。

因此 Service Kernel 必须保证 Row.slots、ctx->changes、ctx->changeSlots 和 MappingJournal 已经写入，并且 Candidate 的物理 Slot 与 Policy 的 spare_slots 一致。

### 5.3 不需要修改旧 Producer

当前 Producer 已经可以消费 Row.slots、ctx->changes、ctx->lruSlots。

只要 NextGen Service 使用现有 BatchBuild 写入这些数据，旧 Resolver 的数据入口就能继续工作。

---

## 6. CQ 状态桥接：新增 NextGen Resolver Variant

### 6.1 当前缺口

FinalizeStreaming() 当前调用：

~~~cpp
CompletePrefetch(ctx, b, true, ...);
~~~

当前 CompletePrefetch 没有 NextGen Workspace 参数，无法更新：

- PrefetchRequestState.completed_batches；
- transport.cq_consumer_end；
- PrefetchRequestState.error；
- PrefetchRequestState.phase。

不能用 Row.pending 清零代替 NextGen State 完成状态。

### 6.2 推荐方案：新增 Resolver Kernel Variant

不建议为了一个状态指针扩展 Python pipeline_ab::Args ABI。

建议新增：

~~~cpp
extern "C" __global__ __aicore__
void v9_streaming_resolve_update_nextgen(
    GM_ADDR arg,
    GM_ADDR prefetch_args);
~~~

它与旧 v9_streaming_resolve_update 共享 Resolver 主体，只在 FinalizeStreaming() 调用时额外传入 NextgenPrefetchArgs*。

旧 Kernel 保持：

~~~cpp
FinalizeStreaming(a, b, nullptr);
~~~

NextGen Kernel 使用：

~~~cpp
FinalizeStreaming(a, b, prefetch_args);
~~~

这样不修改旧 Forward 调用 ABI、不修改 pipeline_ab::Args、不修改 Python Workspace Layout，保持唯一 CQ Consumer，只为 NextGen 增加 State 回写能力。

### 6.3 CQ 完成后的状态更新

成功时：

~~~
completed_batches = successfully drained CQ batches
transport.cq_consumer_end = queue.cq_consumer_index
error = 0
phase = Submitted
~~~

失败时：

~~~
error = CQ / Transport error
phase = Failed
~~~

当前 ABI 没有 Complete Phase，不应无必要增加新枚举值。

### 6.4 Queue Poison 必须遵循 KVAF 语义

KVAF 原生 BatchGet Kernel 在错误且仍有未完成任务时 Poison Queue。

NextGen 自有 WQE 路径必须补齐同样的保护：

- Submit 前检查 queue.poisoned；
- CQ Timeout 或错误导致仍有 Live READ / stale CQE 时设置 Poison；
- 保留 last_error；
- 禁止后续 Submit；
- 由 KVAF Runtime Recovery 重建 Transport。

不应把所有已完整 Drain 的 CQE Error 无条件等同于 Queue Poison；应沿用 KVAF 的 pending / incomplete 判断语义。

---

## 7. 推荐 Host API 与 Kernel 调用顺序

### 7.1 新增独立 Host API

建议：

~~~cpp
kvip_nextgen_finalize_prefetch_and_resolve(
    bindings,
    update,
    streaming_workspace,
    device_prefetch_args,
    stream,
    shape,
    workers,
    upstream_validated
)
~~~

### 7.2 Launch 顺序

~~~
1. v9_nextgen_finalize_prefetch_kernel
2. v9_nextgen_prefetch_candidate_kernel
3. v9_nextgen_prefetch_service_kernel
4. v9_streaming_resolve_update_nextgen
~~~

全部在同一 Stream 上按顺序提交，不隐藏 Host Synchronize。

### 7.3 旧 API 保持不变

| API | 语义 |
|---|---|
| kvip_nextgen_prefetch_candidates_only | Candidate 诊断 |
| kvip_nextgen_finalize_and_build_prefetch_candidates | Finalize + Candidate，不提交 WQE |
| kvip_nextgen_finalize_and_resolve | 当前无 Prefetch Resolver |
| 新增 kvip_nextgen_finalize_prefetch_and_resolve | 完整 NextGen Prefetch Forward |
| kvip_lifetch_streaming_forward | 原 Generic LI Forward |

不要改变现有 Candidate-only 诊断 API 的行为，不在新 API 中调用 LaunchLi() 或旧 FastService。

---

## 8. Shared Group / Padding / Queue Gate

### Shared Group

- 只为 plan_layers / Owner Group 启动 NextGen Candidate 和 Service；
- Follower 的 spare_slots 未填充，不允许提交；
- 一个 Shared LRU 只能由 Owner 提交一次 Feedback。

### Padding Row

- candidate_count == 0 时不提交；
- 不允许将 Padding Row 的零值 spare_slots 当成有效物理 Slot；
- 必须根据 Candidate State / Active Request Gate 决定是否执行。

### Queue Gate

Submit 前检查：

- Queue Magic；
- Initialized；
- Poisoned；
- Row.pending；
- Row.error；
- SQ / CQ 地址与深度；
- 当前 SQ Producer；
- Row.requests / Row.slots 预算。

不能只检查 ctx->lruSlots != nullptr。

---

## 9. 需要新增的验证

### Host Contract

- args.prefetch_limit 与 ctx.prefetchLimit 一致；
- args.prefetch_limit 与 stream_args.prefetchCount & 0xffff 一致；
- CandidateIds stride bytes = 8192；
- Submit jobsStride = 2048 elements；
- Service Blocks = Batch；
- WQE Bank Size = 256；
- LRU / Reserved Hot 使用同一 Policy Snapshot；
- Owner Group 才执行 Service。

### Device Contract

- CandidateCount = 0 / 1 / 256 / 2048；
- Candidate State Failed；
- Candidate Generation 不匹配；
- Queue Poisoned；
- Row.pending 非零；
- LRU Pointer 无效；
- Admission 部分接受；
- Submit 后 Row.pending 只增加一次；
- SQ Ring Wrap；
- CQ Timeout / CQE Error；
- Completed Batches 正确回写；
- Resolver Residency 只在 CQ 成功后发布。

### A5 Runtime

- BS16；
- History = 32K / 512K；
- Eager；
- Graph Replay；
- 连续 Forward；
- Prefetch 0 / 1 / 256 / 512 / 2048；
- BS4 回归；
- CQ Poll；
- HBM；
- Prefetch 与 Resolver 的实际重叠；
- TPOT P50 / P95。

---

## 10. 最小代码 Diff 范围

### C6B-1：Service Kernel

新增：

~~~
csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_service.cpp
~~~

只负责 Candidate Admission、Row 更新和复用 SubmitBatchedJobs。

### C6B-2：CQ State Bridge

修改：

~~~
csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h
csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp
~~~

增加可选 NextGen State 输出和 NextGen Resolver Kernel Variant。

### C6B-3：Host API

修改：

~~~
csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp
~~~

新增完整 Prefetch Forward API，旧 API 保持原行为。

### C6B-4：Queue Poison

单独修改 CQ 错误恢复路径，确保与 KVAF 的 pending / poison 语义一致。

### 不修改

- Generic LI 的 Candidate 扫描；
- Generic LI 的旧 FastService；
- KVIP SlotLRU；
- KVAF CachePolicy 的 LRU 算法；
- 增量 TopK；
- Bitmap 算法；
- Host 服务调度。

---

## 11. 当前结论与下一阶段准入

### 已确认

- 外部 Policy LRU 候选生产链已闭合；
- CandidateIds 可以直接作为 SubmitBatchedJobs 的 jobsBase；
- jobsStride = 2048；
- 现有 Resolver Producer 不会重复执行旧 Submit；
- BatchBuild 已负责 MappingJournal / changeSlots / Row.pending；
- 唯一 CQ Consumer 可以扩展 NextGen 状态回写；
- 不需要重写 KVAF WQE / SQ / CQ。

### 仍需实现和验证

- 独立 NextGen Prefetch Service Kernel；
- per-request Submit cfg；
- Row.slots / Row.requests 正确更新；
- Candidate State 与 Row.error 互相传播；
- prefetch_limit 与旧 windowLimit 的预算语义固定；
- NextGen Resolver Variant；
- CQ State Bridge；
- Queue Poison / Recovery；
- CCE 编译；
- A5 Eager / Graph Replay。

### 下一阶段

P0-C6-3C：按上述最小 Diff 实现独立 Service Kernel，先完成 Host Contract 和隔离编译，再进入 BS16 Eager / Graph Replay。

**本报告是可实施的源码改动设计，不代表上述代码已经实现或通过编译。**

---

## 12. 关键源码索引

### KVIP

- [Nextgen Prefetch ABI](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h)
- [Candidate Kernel](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp)
- [SubmitBatchedJobs / BatchBuild](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h)
- [Streaming Producer / FinalizeStreaming](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp)
- [CQ Completion Worker](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h)
- [Nextgen Host API](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp)
- [Legacy Host API](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp)
- [StreamingLIFetchForward Workspace](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/operators/lifetch/streaming.py)
- [Prefetch Budget](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/csrc/operators/common/lifetch/prefetch_budget.h)

### VLLM / KVAF Policy

- [DecodeHotCache / CacheFeedbackManager](https://github.com/zxdgongjue-spec/gitcode_proj/blob/30c69f40a867e39883f3a9d19b716bd4d093236e/vllm_ascend/distributed/kv_transfer/kvaf/cache_policy.py)
- [VLLM Binding / prefetch_limit / window_limit](https://github.com/zxdgongjue-spec/KVIP/blob/cfd177e97e19369e01394d7d143db1a4755cd6cb/python/kvip/adapters/vllm/binding.py)
