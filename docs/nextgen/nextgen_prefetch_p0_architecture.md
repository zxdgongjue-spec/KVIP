# NextGen Prefetch P0：接口与内存架构设计

> 状态：设计基线（Design Only），尚未进入设备实现  
> 日期：2026-12-01  
> KVIP 基线：\`b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7\`  
> 分支：\`experiment/nextgen-v4-prefetch-p0-architecture\`

## 1. 设计结论

本阶段不直接移植原 Prefetch P0 patch。采用以下架构决策：

1. 新增独立 NextGen Prefetch Kernel、Host ABI 和 Workspace；不改变 Generic LI 默认路径。
2. Global TopK 是 P0 的候选输入源，但不是已经完成 Hot/Cold 分类的候选集合。
3. 复用 KVAF 已有 WQE 格式、SQ Doorbell、CQ Drain 和状态协议；不复用旧 FastService 的 ServiceLane 调度主体。
4. 保留现有 Context / Row / MappingJournal / FinalizeStreaming 完成链的语义；新增状态不得覆盖旧 ABI 字段或复用现有模式位。
5. 所有 History 相关 Bitmap 放在独立 GM Workspace；UB 仅保留固定大小、分 bank 的临时工作区。
6. Mapping 表示候选到目标槽位的预留关系；只有 CQ 成功后才允许发布 Hot/Resident 有效状态。CQ 失败必须回滚或失效预留映射。
7. P0 先完成正确性和稳定性，不宣称 Score 与 Prefetch 已经重叠；Score/Prefetch overlap、GM Bypass、UB 资源协同放在后续阶段。

## 2. 基线代码事实

以下结论来自本分支基线的源码核对，不是对原 patch 的推测。

### 2.0 分支基线说明

本分支严格从 `b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7` 创建，用于隔离 Prefetch P0 架构设计和 P0-A ABI / Workspace 工作。用户此前 C2.3 / C2.4 Host Planner 的工作位于另一条工作线，未包含在本分支提交历史中；本分支不声称已经集成 C2.3 / C2.4。待 Prefetch P0 设计审查通过后，再将实现移植 / rebase 到双方确认的 C2.4 Planner 基线，届时重新做完整差分与兼容性验证。

### 2.1 NextGen 当前执行链

- \`nextgen_finalize.cpp\` 的 \`RunLiFinalize()\` 从 Finalize bindings 读取：
  - \`P(9)\`：外部 Global TopK 输入；
  - \`P(14)\`：\`rotating::Context\`；
  - \`P(15)\`：现有 Streaming Workspace。
- 随后调用 \`QLIVector::FinalizeExternalTopK(query)\`。
- \`nextgen_launch.cpp\` 的现有 \`kvip_nextgen_finalize_and_resolve()\` 先 launch \`v9_nextgen_finalize_kernel\`，再 launch \`v9_streaming_resolve_update\`，两者使用同一 stream。
- 当前 Host wrapper 明确要求 \`prefetch_limit == 0\`。P0 不应悄悄改变现有符号的语义，应新增 opt-in Host 入口。
- Global TopK 结果在组合调用方中绑定到 Finalize ABI 的 \`bindings[9]\`。Prefetch 读取同一份只读 TopK，不另造一份 TopK。

建议的 P0 顺序：

~~~text
DevicePlan H2D
    |
Score -> Local TopK -> Global TopK
    |
NextGen Prefetch Kernel（新增，提交传输，不等待 CQ）
    |
NextGen FinalizeExternalTopK
    |
Streaming Resolve / Index Update / FinalizeStreaming
    |
CompletePrefetch：唯一 CQ Consumer，检查完成并发布有效状态
~~~

所有设备阶段仍在同一 stream 上排队。P0 的性能目标不是跨 Score 的重叠，而是验证 Global TopK 之后的传输链路与完成协议。

### 2.2 现有 ABI 必须保持不变

基线中已经存在以下结构及布局约束：

| 结构 | 基线大小 | P0 约束 |
|---|---:|---|
| \`rotating::RuntimeShape\` | 80 B | 不增加 Prefetch 专用字段 |
| \`rotating::Context\` | 352 B | 不扩展、不复用保留字段 |
| \`rotating::Row\` | 1024 B | 继续承载旧传输完成链所需状态 |
| \`rotating::Event\` | 128 B | 不复用为新 Prefetch 状态 |
| \`MappingJournal\` | 8320 B / request | 继续记录已接纳 Token，支持回滚审计 |
| \`pipeline_ab::Args\` | 256 B | 不重定义现有 flag 位 |
| \`nextgen::DevicePlan\` | 6688 B | 与 Prefetch Workspace 分离 |
| \`StageLaneStatus\` | 64 B / lane，共 64 lanes | 继续服务 Score/Local/Global 阶段状态 |

特别注意：现有 \`pipeline_ab::Args::prefetchCount\` 已经承载多个模式位：

- \`0x10000000\`：parallel_finalize；
- \`0x08000000\`：prepare_metadata；
- \`0x04000000\`：ubmem_overlap_fetch；
- \`0x80000000\`：diagnostics；
- \`0x40000000\`：deferred_fetch。

新 Prefetch 不得复用这些位，也不得通过扩大旧 \`prefetchCount\` 的含义来接入。

### 2.3 现有传输完成协议

基线 \`staged_fetch_worker.h\` 中：

- \`CompletePrefetch()\` 读取每请求 \`Row.pending\`；
- 通过 \`ctx->args + b*2\` 找到 Prefetch 使用的 Queue / Entity；
- \`DrainQueue()\` 独占 CQ Consumer，读取 CQE、检查错误并提交 CQ Consumer；
- 成功时清零 \`Row.pending\`；失败时保留错误状态；
- 更新 KVAF Core Status。

基线 \`streaming.cpp\` 的 \`FinalizeStreaming()\` 调用 \`CompletePrefetch()\`，并在无错误时才进入 Prefetch Residency 发布路径。P0 应复用这一 CQ 完成入口，不再增加第二个 CQ Consumer。

现有 Queue 约定还明确区分 Prefetch Queue 与 Final Queue：\`ctx->args + b*2\` 是 Prefetch 侧使用的视图，奇数视图由 Final 路径使用。新实现不得让两个 Producer 同时拥有同一 SQ。

### 2.4 现有候选和映射语义

- \`PrepareCandidateWqes()\` 将逻辑 Token 转成目标物理 Slot，并记录 Mapping / Journal。
- 非 Parallel Terminal 路径中的 Mapping 值是 Prefetch Slot 序号；WQE 使用的目标地址则通过 \`PhysicalSlot()\` 计算。不能把两者混成同一个物理地址字段。
- \`TrackMapping()\` 将 Token 写入 \`MappingJournal\`，并在最后一个写入者完成后发布 Journal Count。
- \`PublishPrefetchResidency()\` 在完成条件满足后更新 \`hotValid\`。
- \`CompletePrefetch()\` 的 CQ 成功与 \`hotValid\` 发布是两个不同阶段。

因此，Doorbell 成功只能表示 WQE 已提交，不能表示 KV 数据已就绪。

## 3. P0 Host / Device ABI

### 3.1 新增独立 Prefetch Args

建议新增独立头文件：

~~~text
csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_abi.h
csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/nextgen_prefetch_abi.h
~~~

若 Host / Device 可共用同一份纯 C++ ABI 头文件，则优先共用，避免双份结构定义漂移。

建议结构（字段顺序是设计提案，落代码前需用 static_assert 固化）：

~~~cpp
struct alignas(64) NextgenPrefetchArgs {
    uint64_t context;             // rotating::Context*
    uint64_t global_topk_ids;     // int32[B][4][2048]，只读
    uint64_t workspace;           // NextgenPrefetchWorkspace*
    uint64_t global_stage_status; // Optional StageLaneStatus[64]

    uint32_t magic;
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t expected_global_epoch;

    uint32_t batch;
    uint32_t history;
    uint32_t resident;
    uint32_t token_bytes;

    uint32_t topk_row_stride;     // 2048
    uint32_t topk_k;              // 2048
    uint32_t prefetch_limit;      // 0..2048 / request
    uint32_t candidate_capacity;  // P0 固定 2048 / request

    uint32_t service_blocks;      // P0 与 batch 一致
    uint32_t wqe_bank_size;       // P0 固定 256
    uint32_t flags;               // 仅定义 Prefetch 自己的 flag
    uint32_t reserved0;

    uint64_t reserved[4];
};
static_assert(sizeof(NextgenPrefetchArgs) == 128);
static_assert(alignof(NextgenPrefetchArgs) == 64);
~~~

约束：

- \`global_topk_ids\` 是有符号 int32 输入，必须正确识别 \`-1\` 哨兵；不得把 \`-1\` 转成大于 History 的有效 Token。
- \`context\` 指向既有 Context；新 Kernel 只读取必要字段，并只更新明确约定的 Row / Mapping / Journal 字段。
- \`workspace\` 是独立 GM 分配；不复用 \`bindings[15]\` 的 Resolver Workspace。
- \`reserved_status\` 在 P0 不使用，后续若要增加 Device-side stage gate，必须升级 ABI version。
- \`expected_global_epoch\` 用于验证输入 TopK 对应的 Global 阶段版本；若 P0 首轮仍采用 Host 已验证的入口，该字段可以暂不启用，但 ABI 位置保留。
- Args 和 Workspace 在 Graph Capture 前分配；Forward 热路径不得临时 malloc、重新 pack 或做隐式 Host 同步。

### 3.2 新增 Host 入口，不破坏旧入口

保留现有：

~~~cpp
kvip_nextgen_finalize_and_resolve(..., prefetch_limit, upstream_validated);
~~~

其旧行为不变，\`prefetch_limit != 0\` 仍然拒绝。

新增 opt-in 入口：

~~~cpp
uint32_t kvip_nextgen_prefetch_finalize_and_resolve(
    void* bindings,
    void* update,
    void* resolver_workspace,
    void* device_prefetch_args,
    void* stream,
    const rotating::RuntimeShape* shape,
    uint32_t workers,
    uint32_t upstream_validated);
~~~

该入口只负责按固定顺序 enqueue：

1. NextGen Prefetch Kernel；
2. NextGen Finalize Kernel；
3. Streaming Resolve / Update。

不在 Host wrapper 内做隐藏的 stream synchronize。

P0 第一轮沿用当前 \`upstream_validated\` 合约：调用方只有在 Global 阶段 64 条 StageLaneStatus 全部完成且无错误后，才可传入 1。这样保留现有 StageStatus 的安全边界；后续如需彻底去掉 Global 后的 Host gate，再单独设计 Device-side stage dependency，不在 P0 混入。

## 4. GM Workspace 设计

### 4.1 原则

- 所有与 History 成比例的数据放 GM，不放 UB。
- 所有数组使用独立、显式、非重叠的区域。
- 所有区域至少按 128 B 对齐；需要 DMA / Vector 对齐的区域按实际指令要求提高对齐。
- 不再使用 \`work[0]\`、\`work[512]\`、\`work[1024]\` 这种固定偏移叠放多种动态长度数组的布局。
- 每个 Request 的 Workspace 由唯一 Service Owner 写入。
- Workspace 在 Graph Replay 间复用，但每次 invocation 必须重置本轮临时 Bitmap、计数和状态；不能依赖上轮残留值。

### 4.2 P0 Workspace 分区

建议采用以下布局：

| 分区 | 维度 | 类型 | 用途 |
|---|---|---|---|
| Header | 1 × 128 B | 固定结构 | magic/version/shape/offset/总字节数 |
| RequestState | B × 128 B | 固定结构 | generation、阶段、错误、候选数、提交数 |
| Dedup Bitmap | B × align128(ceil(H/32)×4) | uint32 | 精确 Token 去重 |
| Candidate IDs | B × 2048 × 4 B | int32 | 稳定顺序的 Cold Candidate 列表 |

其中 B=16，H 最大 512K。

建议的 Request State：

~~~cpp
struct alignas(128) PrefetchWorkspaceHeader {
    uint32_t magic, abi_version, struct_bytes, flags;
    uint32_t batch, history, bitmap_words_per_request, candidate_capacity;
    uint32_t request_state_offset, request_state_stride_bytes;
    uint32_t bitmap_offset, bitmap_stride_bytes;
    uint32_t candidate_ids_offset, candidate_ids_stride_bytes;
    uint32_t total_bytes, reserved0;
    uint64_t reserved[8];
};
static_assert(sizeof(PrefetchWorkspaceHeader) == 128);

struct alignas(128) PrefetchRequestState {
    uint32_t generation;
    uint32_t phase;             // EMPTY / FILTERED / SUBMITTED / FAILED
    uint32_t error;
    uint32_t candidate_count;
    uint32_t accepted_count;
    uint32_t submitted_wqes;
    uint32_t submitted_batches;
    uint32_t completed_batches;
    uint64_t sq_head_begin;
    uint64_t sq_head_end;
    uint64_t cq_consumer_begin;
    uint64_t cq_consumer_end;
    uint32_t flags, owner, service_block, reserved0;
    uint32_t reserved[12];
};
static_assert(sizeof(PrefetchRequestState) == 128);
~~~

P0 不把 CQ 完成状态伪造为 Prefetch Kernel 已经完成的状态。CQ 完成仍由既有 \`CompletePrefetch()\` 产生；若需要在 Workspace 中记录 CQ 结果，应由唯一 CQ Consumer 在完成后写入。

### 4.3 Workspace 大小

对 H=512K：

- 每 Request Bitmap：\((512K / 32) × 4 = 64KiB\)；
- 16 Requests Bitmap：1MiB；
- Candidate IDs：\(16 × 2048 × 4 = 128KiB\)；
- RequestState：\(16 × 128 = 2KiB\)；
- Header：128B。

总计（所有分区已按 128B 对齐）：

\[
1,048,576 + 131,072 + 2,048 + 128
= 1,181,824\ \text{bytes}
\approx 1.127\ \text{MiB}
\]

该容量属于 GM Workspace，不计入 UB。实际 Host Allocator 仍须对照 H、B、stride 计算，并将每个 offset / size / alignment 写入 Header；设备端对所有范围进行二次校验。

### 4.4 UB 固定分 Bank

P0 采用固定 bank_size=256。每个 WQE 是 16 个 uint32，即 64 B。

每个 Service Owner 的临时 UB 区域至少分为：

| UB 区域 | 容量 | 说明 |
|---|---:|---|
| WQE Words | 256 × 16 × 4 = 16 KiB | WQE 输出 |
| Candidate IDs | 256 × 4 = 1 KiB | 当前 bank 的 Token |
| Remote Low | 256 × 4 = 1 KiB | 远端地址低 32 位 |
| Remote High | 256 × 4 = 1 KiB | 远端地址高 32 位 |
| Physical Slots | 256 × 4 = 1 KiB | 目标物理 Slot |
| Config / Metadata | 独立分配 | Entity / Queue / 控制参数 |

这些区域必须使用独立 TBuf 或经过静态计算、静态断言的互不重叠布局。禁止把 WQE 输出区与 Bitmap / Remote Address / Slot 临时区复用为同一地址。

History=512K 时，UB 使用量不得随 History 增长。最终 UB 数值以 CANN 9.2.1 编译报告和实际 Kernel 资源报告为准，不能仅凭 Host sizeof 推断。

## 5. Candidate 语义与排序

### 5.1 输入布局

P0 输入为：

~~~text
global_topk_ids[B][4][2048] : int32
~~~

- 每 Request 读取四个 Query 行；
- \`-1\` 为无效哨兵；
- Token 必须小于该 Request 的有效 History / Query 可见范围；
- Query padding 行不得产生候选。

### 5.2 过滤规则

Global TopK 不是 Cold Candidate。每个 Token 必须经过以下判断：

1. 哨兵和 History / Query 可见范围检查；
2. Owner / Row 所有权检查；
3. Resident / Hot 命中检查；
4. Reserved Hot 检查；
5. Direct Tail 检查；
6. 已有 Mapping / 已接纳映射检查；
7. 当前四个 Query 之间的精确去重；
8. Prefetch Budget 检查。

必须复用或抽取现有 \`TagResidentHalf\`、\`DirectTailSlot\`、Owner、Reserved、Tail 的语义。不得只用 \`mapping[token] == UINT32_MAX\` 代表 Cold。

### 5.3 P0 稳定排序规则

为了使结果可复现，P0 暂定稳定扫描顺序：

~~~text
q = 0 -> 3
  rank = 0 -> 2047
    filter
    deduplicate (first occurrence wins)
    append until per-request budget is reached
~~~

每 Request 最多输出 2048 个 Candidate；实际数量为：

\[
N_{\text{candidate}}
\leq \min(\text{prefetch\_limit}, 2048)
\]

如果后续证明旧服务有必须保留的跨 Query 优先级，则通过单独的语义对照测试调整，不允许由并行 atomic_add 的执行先后偶然决定最终顺序。

## 6. Service Owner 与 SQ / CQ 所有权

### 6.1 P0 不复用旧 ServiceLane 映射

旧 \`ServiceLane(batch, splitQ, serviceAics, core, sub)\` 是旧 LI 的 AIC/AIV 服务调度规则。原补丁将连续 AIV Block 再映射到旧 ServiceLane，导致同一 Lane 可能出现多个写者。

P0 采用独立、可证明的唯一 Owner 规则：

~~~cpp
const uint32_t lane = GetBlockIdx();
for (uint32_t b = lane; b < batch; b += GetBlockNum()) {
    // This block is the sole owner of request b in this launch.
}
~~~

要求：

- \`GetBlockNum() > 0\`；
- 每个 Request 恰好被一个 Block 处理；
- 每个 Request 的 Row、MappingJournal、Bitmap、Candidate IDs 和 Prefetch Queue 只有该 Owner 写入；
- Host launch geometry 必须与设备端 Owner 规则一致；
- 不调用旧 \`ServiceLane()\` 对 Block Id 再映射。

P0 不做动态借用空闲 AIV。先证明所有权、无竞争和完整覆盖。

### 6.2 SQ 提交必须有真实 Credit 证明

基线 \`SubmitWqesAt()\` 对 \`final\` 分支有 \`count < sqDepth\` 检查；非 final 分支没有同等的完整 SQ Credit 验证。仅满足 \`count < sqDepth\` 不能证明 Queue 当前有足够空闲描述符，因为 Queue 可能已有 Outstanding WQE。

禁止把 \`cq_consumer_index\` 当成 \`sq_consumer_index\`。

P0 合入前必须确认 KVAF Queue ABI 提供的权威 SQ Credit / Consumer 语义，或由 KVAF Owner 给出可验证的独占 Queue Lease 保证。若无法证明可用 Credit，则设备端必须拒绝提交，不能冒险覆盖 SQ。

同时要求：

- Prefetch 使用每 Request 的专属 Queue；
- 一个 Request 只有一个 SQ Producer；
- WQE 按 256 个一 Bank 写入，Bank 完成后再复用 UB；
- 一次 Request 的 WQE 尽可能形成一个完整提交事务，避免多次 Doorbell；
- 对 SQ Ring Wrap-around、Outstanding、拒绝提交做真实设备测试。

### 6.3 pending / requests 不得改义

保持旧协议：

- \`Row.requests\` 继续记录已提交的 Token / Get 请求数量；
- \`Row.pending\` 继续按旧 Producer 的提交事务语义计数，供 \`CompletePrefetch()\` 的 CQ Drain 使用；
- 不得把 WQE 数、Token 数、CQE 数和 Submit 事务数混为同一个计数器。

原 \`FastService\` 在一次成功 \`SubmitWqesAt()\` 后增加 pending；P0 必须通过 CQE 数量测试再次确认该对应关系。

## 7. Mapping 与数据就绪协议

### 7.1 状态区分

| 阶段 | 允许行为 | 不允许行为 |
|---|---|---|
| CANDIDATE | 只读候选、过滤、去重 | 写有效 Mapping |
| RESERVED | 预留目标 Slot，构造 WQE | 作为 Hot 命中 |
| SUBMITTED | SQ Producer / Doorbell 已提交；可记录 provisional Mapping / Journal | 将数据视为已就绪 |
| DATA_READY | CQE 成功，完成协议通过 | — |
| FAILED | 回滚 Mapping / Journal，标记错误 | 发布 hotValid 或继续消费失败数据 |

现有 Mapping 表示逻辑 Token 与 Prefetch Slot 的关系，不等价于物理 DMA 已完成。现有 \`hotValid\` 的发布必须继续受 CQ 成功和 Finalize 成功条件约束。

### 7.2 提交与发布顺序

~~~text
Filter + Dedup
      |
Reserve Slot / Build WQE
      |
Validate Queue Credit
      |
Write SQ descriptors
      |
Doorbell commit succeeds
      |
Publish provisional Mapping + MappingJournal + Row.pending
      |
Existing CompletePrefetch drains CQ
      |
CQ success? ---------------- CQ error
      |                         |
      v                         v
Publish hotValid            Rollback Mapping / Journal
      |                         |
      v                         v
Resolve may consume          Mark FAILED; no consumer may
only after completion        treat provisional mapping as hit
~~~

具体实现需要核对现有 Resolver 对 Mapping 与 hotValid 的读取顺序。如果存在不等待 CQ、直接把 provisional Mapping 当作可读 KV 的路径，则必须增加明确的 completion gate，或者将 Mapping 发布推迟到 CQ 成功；不能只依赖 Doorbell 成功。

### 7.3 CQ 失败回滚

审计报告指出，现有 \`CompletePrefetch()\` 能检查 CQ 错误，但不能仅凭它返回错误就推断所有 provisional Mapping 已自动回滚。

P0 必须增加并验证：

- 按 MappingJournal 中的 Token 精确回滚；
- 仅当 Mapping 仍等于本轮预留值时才清除，避免误清并发更新；
- 清理本轮对应的 hotValid / Reservation 状态；
- FAILED 状态不得在下一轮被当成有效缓存命中；
- 回滚完成后再允许下一轮复用对应 Request 状态。

另外，现有 \`CompletePrefetch()\` 在进入 CQ Drain 前会检查 Row.error。实现时必须保证：提交前的致命错误不会留下 Outstanding WQE；提交成功后的 CQ 错误由 CQ Drain 识别并触发回滚。若存在部分提交场景，必须先 Drain 已提交部分，再回滚，不能因 Row.error 已置位而跳过 CQ 回收。

## 8. 生命周期与跨轮复用

| 对象 | 生命周期 | 所有者 / 规则 |
|---|---|---|
| Global TopK | Global 完成至 Prefetch 读取结束 | Prefetch 只读 |
| Context / RuntimeShape | 整个 Forward | 现有 Host / Device ABI |
| Row | Prefetch 至 CompletePrefetch 完成 | 每 Request 唯一 Owner 写 Prefetch 字段 |
| Mapping / MappingJournal | Prefetch 至本轮完成或回滚 | 每 Request 唯一 Owner |
| GM Bitmap | 单次 Prefetch invocation | 每 Request Owner 每轮清零 |
| Candidate IDs | 单次 Prefetch invocation | 只读有效前缀 |
| UB WQE Bank | 当前 Kernel 当前 Bank | Bank 完成后才能复用 |
| SQ WQE | Doorbell 提交至对应 CQE 回收 | 不能提前覆盖 |
| hotValid | CQ 成功后的有效缓存生命周期 | 只由完成协议发布 |
| RequestState | 本轮状态到下游消费完成 | 下一轮只在前轮已完成 / 回滚后复用 |

跨轮测试必须覆盖：

~~~text
ON -> OFF -> ON
正常轮 -> CQ Error -> 下一轮正常请求
连续 Graph Replay
同一 Workspace 重用
~~~

OFF 不应清除上一轮已经成功、仍然有效的缓存映射；但必须确保上一轮 pending、错误、临时 Candidate、Bitmap 和状态不会污染下一轮。

## 9. 512K 与现有 Python Runtime 的边界

基线 \`PrepareNextgenShape()\` 对 NextGen 几何允许 History 最大 512K；但当前 \`python/kvip/operators/lifetch/streaming.py\` 的旧 StreamingLIFetchForward 仍将 History 限制在 210944。

因此：

- 不得声称当前旧 Streaming Python Allocator 已支持 512K；
- 512K Prefetch P0 验证必须使用独立 NextGen Workspace Allocator / 测试入口；
- 不得直接复用旧 \`Args.prefetchCount\` 或 \`packed_fetch\` 的旧偏移布局；
- Generic LI 的 History 准入保持不变；
- 生产接入时再通过独立 NextGen Python / Host ABI 管理 Prefetch Args 与 GM Workspace。

## 10. P0 实施顺序

### P0-A：接口和内存布局

- 新增 ABI 头文件与 static_assert；
- 新增 Workspace size / offset 计算；
- 新增 Host 参数校验；
- 不新增设备传输逻辑；
- Host 单测覆盖 H=32K/64K/128K/512K，校验对齐、无重叠、总容量、溢出拒绝。

### P0-B：独立 Kernel 与候选正确性

- 新增 AIV-only Prefetch Kernel；
- 实现唯一 Block Owner；
- 实现 Global TopK 哨兵、可见范围、Hot/Cold、Reserved、Tail、Mapping、Dedup 过滤；
- 输出 Candidate IDs 和每 Request 计数；
- 不提交 WQE。

### P0-C：WQE / SQ 提交

- 引入固定 256 WQE bank；
- 分离 WQE / Remote Low / Remote High / Slot UB 区域；
- 先证明 SQ Credit；
- 写 SQ 后统一提交 Doorbell；
- 成功后才发布 provisional Mapping / Journal / Row.pending。

### P0-D：CQ / Mapping 回滚 / 跨轮

- 复用既有 CompletePrefetch CQ Consumer；
- CQ success 才发布 hotValid；
- CQ error 触发 Mapping / Journal rollback；
- 完成 ON/OFF/ON、Graph Replay、失败后下一轮恢复测试。

### P0-E：完整 Forward 验收

- Generic 与 NextGen 使用同一输入、Cache 状态、Queue 状态和分核表；
- 比较最终 KV、Mapping、hotValid、错误状态；
- 统计新增 Kernel Launch、有效 WQE、CQ Drain、最终 Fetch 节省；
- 通过正确性后再评估 P50/P95。

## 11. 强制测试矩阵

### 11.1 几何与内存

- History：32K / 64K / 128K / 512K；
- Batch=16，Resident=16384，splitQ=1；
- 检查所有 GM offsets、UB offsets、对齐和越界哨兵；
- CANN 9.2.1 编译报告必须记录 UB 使用量。

### 11.2 Candidate / WQE 边界

候选数覆盖：

\[
0,\ 1,\ 255,\ 256,\ 257,\ 511,\ 512,\ 513,\ 2048
\]

候选类别覆盖：

- 全热；
- 全冷；
- 热冷混合；
- 四个 Query 跨行重复；
- padding / -1；
- Direct Tail；
- Reserved；
- Owner 重排；
- 已有 Mapping；
- 预算为 0、1、2048。

全热输入必须产生 0 个 WQE。

### 11.3 Queue / CQ

- SQ Ring Wrap-around；
- 已有 Outstanding WQE；
- SQ Credit 不足；
- Submit 拒绝；
- CQ 延迟；
- CQ Timeout；
- CQ Error；
- 失败后 Mapping 回滚；
- 失败后下一轮正常请求。

### 11.4 构建与兼容

- NextGen Prefetch OFF：旧 Generic LI / NextGen prefetch_limit=0 路径不变；
- NextGen Prefetch ON：独立新入口；
- NextGen ON/OFF 编译；
- 原 Generic LI 构建与测试；
- A5 NPU 7 首轮，设备占用时按既有 gate 规则选择可用卡；
- 保存脚本、日志、JSON、SHA256 和设备信息。

## 12. P0 阻塞项与明确不做事项

### 阻塞项

1. **SQ Credit ABI**：需要 KVAF Owner / ABI 代码证明权威 SQ Consumer 或等价 Credit 语义。CQ Consumer 不可替代。
2. **Mapping 消费路径**：需要逐条核对 Resolver 是否会在 CQ 完成前消费 provisional Mapping。
3. **CQ Error Rollback**：需要确认 MappingJournal 能否覆盖本轮所有已发布映射，以及回滚的并发安全条件。
4. **CANN Launch Geometry**：需要在 CANN 9.2.1 确认 AIV-only Kernel 的 Block 数与 Owner 映射。
5. **512K Allocator**：需要独立 NextGen Python / Host Workspace 分配入口。

任何一个阻塞项没有证据，不得以“代码编译通过”替代。

### P0 明确不做

- 不做 Score 与 Prefetch 的重叠优化；
- 不做动态 Service Lane 借用；
- 不改 MTP Planner Cost Model；
- 不做 GM Bypass；
- 不做 UB 与 Score/TopK 的共享复用；
- 不扩大 Generic LI 的 History 准入；
- 不修改旧 \`pipeline_ab::Args\` flag 语义；
- 不引入第二个 CQ Consumer。

## 13. 评审状态

| 项目 | 状态 |
|---|---|
| 基线调用链与 ABI 核对 | 已完成源码核对 |
| 独立 Prefetch Args 设计 | 已提出，待代码 static_assert |
| GM Workspace 分区与容量 | 已提出，待 Host 单测 |
| 固定 UB bank 设计 | 已提出，待 CANN 编译报告 |
| Candidate 过滤语义 | 已定义规则，待逐项实现与对照 |
| SQ Credit | **阻塞，需 KVAF ABI 证据** |
| Mapping / CQ Error Rollback | **阻塞，需 Resolver 与失败路径验证** |
| 设备实现 | 未开始 |
| A5 设备验证 | 未开始 |

本文件是 P0 的设计约束，不代表设备代码已实现或已通过验证。后续每完成一个 P0 子阶段，必须在同一分支提交代码、脚本、日志索引和更新后的阶段报告。
