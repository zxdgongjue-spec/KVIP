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
- P0-B 使用独立 Host 入口 \`kvip_nextgen_finalize_and_build_prefetch_candidates()\` 和独立 Kernel 入口 \`v9_nextgen_finalize_prefetch_kernel(bindings, prefetch_args)\` 写入每个 Query 的 Finalize epoch；原有 \`v9_nextgen_finalize_kernel(bindings)\` 单参数 ABI 与旧 Host 路径保持不变。
- Global TopK 结果在组合调用方中绑定到 Finalize ABI 的 \`bindings[9]\`。Prefetch 读取同一份只读 TopK，不另造一份 TopK。

建议的 P0 顺序：

~~~text
DevicePlan H2D
    |
Score -> Local TopK -> Global TopK
    |
NextGen FinalizeExternalTopK（生成权威 locations 分类）
    |
NextGen Prefetch Candidate Kernel（新增；P0-B 只生成候选，不提交 WQE）
    |
P0-C Prefetch WQE Producer（预留 Slot、发布 provisional Mapping / Journal / locations）
    |
Streaming Resolve / Index Update / FinalizeStreaming
    |   CompletePrefetch：唯一 CQ Consumer，检查 CQE 并发布 flags[7]
    |   FetchQueryGroup phase=1 等待 flags[7] 后才执行最终 Fetch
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

基线 `streaming.cpp` 的 `FinalizeStreaming()` 在开始阶段调用 `CompletePrefetch()`，随后发布 `flags[7]`。`FetchQueryGroup()` 的 phase=1 在最终 Fetch 前等待 `flags[7]`，因此现有代码已经提供一条 CQ 完成门控：CQ 完成 / 错误状态先发布，最终 Fetch 再消费对应描述符。P0 必须复用这条门控，不增加第二个 CQ Consumer，并逐项确认没有其他路径在 `flags[7]` 前读取 Prefetch 目标 KV。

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

新增共享 ABI 头文件：

~~~text
csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h
~~~

该文件只保留 Host / Device 共用的 POD 结构与布局常量；Host-only Workspace 计算器和 type-traits 检查在 `!__CCE_AICORE__` 下编译，避免把 `std::numeric_limits` 等 Host 标准库实现带入 CCE Device 编译。

当前实现已固化以下 Host / Device ABI；字段顺序、偏移和总尺寸均由 `static_assert` 固定：

~~~cpp
struct alignas(64) NextgenPrefetchArgs {
    uint64_t context;              // rotating::Context*
    uint64_t global_topk_ids;      // int32[B][4][2048]，只读
    uint64_t workspace;            // PrefetchWorkspaceHeader + payload
    uint64_t streaming_workspace;  // pipeline_ab::Args; queryErrors must be valid
    uint64_t finalize_bindings;    // 与 Finalize 相同的 device pointer array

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

    uint64_t workspace_bytes;       // caller-provided allocation size
    uint64_t global_stage_status;   // StageLaneStatus[64], same expected epoch
    uint64_t global_stage_status_bytes; // exactly 4096 B
};
static_assert(sizeof(NextgenPrefetchArgs) == 128);
static_assert(alignof(NextgenPrefetchArgs) == 64);
~~~

约束：

- \`global_topk_ids\` 是有符号 int32 输入，必须正确识别 \`-1\` 哨兵；不得把 \`-1\` 转成大于 History 的有效 Token。
- P0 固定 `batch=16`、`resident=16384`、`history=32768..524288` 且按 256 Token 对齐、`candidate_capacity=2048`；`prefetch_limit` 为每 Request 的 0..2048 个候选预算。Host Layout、Host Launch 和 Device Kernel 使用相同边界。
- \`context\` 指向既有 Context；新 Kernel 只读取必要字段，并只更新明确约定的 Row / Mapping / Journal 字段。
- \`workspace\` 是独立 GM 分配；不复用 \`bindings[15]\` 的 Resolver Workspace。\`workspace_bytes\` 必须填写真实分配字节数，Device 校验 \`header.total_bytes <= workspace_bytes\` 后才允许访问可变偏移。
- \`streaming_workspace\` 必须指向与 Finalize \`P(15)\` 相同的 \`pipeline_ab::Args\`，且 \`queryErrors\` 非空；Candidate Kernel 检查四个 Query 的分类错误，任何一行失败则该 Request 不输出候选。
- \`finalize_bindings\` 必须与调用 Finalize 的设备指针数组相同；Host 将实际 \`bindings\` 指针作为 Candidate Kernel 第二个参数传入，Device 先校验指针完全相同，再校验 \`[0..7]\`、\`[9]\`、\`[12]\` 非空，以及 \`[9] == global_topk_ids\`、\`[14] == context\`、\`[15] == streaming_workspace\`。
- \`global_stage_status_bytes\` 必须等于 \`kStageStatusBytes = 4096\`；\`expected_global_epoch\` 必须非零，并与本次 Global TopK 的 64 个 \`StageLaneStatus.expected_epoch\` 相同；Host 每次 invocation 必须使用新 epoch。每个 Request 的 Candidate Block 校验自己对应的 4 个 lane 的 \`published_epoch/code/error\`（16 个 Request 合计覆盖 64 lanes）。Finalize 在每个 Query 成功完成后把该 epoch 写入 \`queryErrors[query*32+2]\`，Candidate 再校验本 Request 四个 Query 的 Finalize epoch，拒绝上轮残留的 TopK / locations。该 epoch 同时写入 RequestState.generation。
- Workspace Header 的固定 \`validation_status\` 仅由 AIV block 0 写入，表示 ABI / 布局校验状态；每个 Request 的最终候选状态以其 \`PrefetchRequestState.phase/error/candidate_count\` 为准。Global StageStatus 和 Finalize epoch 检查共同避免复用上轮的 TopK / locations。
- Args 和 Workspace 在 Graph Capture 前分配；Forward 热路径不得临时 malloc、重新 pack 或做隐式 Host 同步。
- Host 已提供 `kvip_nextgen_prefetch_workspace_layout()`、`kvip_nextgen_init_stage_status()`、`kvip_nextgen_stage_prefetch_args()`、`kvip_nextgen_stage_prefetch_workspace_header()` 和 `kvip_nextgen_stage_global_stage_status()`。所有 H2D helper 都使用调用方提供的 Host / Device Buffer，并只在传入 Stream 上 enqueue，不分配、不同步。
- Workspace Header 在首次运行前复制一次；每次 invocation 必须生成新 epoch，重新初始化 64 条 StageStatus Host 记录，并更新 Prefetch Args 的 `expected_global_epoch)，将两者复制到 Device 后再启动本轮 Score / Local / Global。Graph Replay 必须让这两份 epoch 更新随每次 replay 生效，不能用静态旧 epoch 重放。

### 3.2 新增 Host 入口，不破坏旧入口

保留现有：

~~~cpp
kvip_nextgen_finalize_and_resolve(..., prefetch_limit, upstream_validated);
~~~

其旧行为不变，\`prefetch_limit != 0\` 仍然拒绝。

P0-B 当前已实现的 opt-in 验证入口：

~~~cpp
uint32_t kvip_nextgen_finalize_and_build_prefetch_candidates(
    void* bindings, void* device_prefetch_args, void* stream,
    const rotating::RuntimeShape* shape, uint32_t upstream_validated);
~~~

它只 enqueue 两个 Kernel：

1. `NextGen Finalize Prefetch Kernel`：生成每个 Query 的权威 `ctx->locations` 分类，并发布该 Query 的 Finalize epoch；
2. `NextGen Prefetch Candidate Kernel`：验证本 Request 的 4 条 Global StageStatus 和 4 条 Finalize epoch，生成候选列表。

当前 P0-B 不接收 Resolver Workspace、不启动 Resolver、不提交 WQE，也不执行 CQ。候选数据由调用方从独立 Workspace 回读并与 Host Oracle 比较。

后续 P0-C/D 才增加完整入口 `kvip_nextgen_prefetch_finalize_and_resolve(...)`，按 Finalize -> Candidate/Producer -> Streaming Resolve/Update 顺序 enqueue，并复用现有 `CompletePrefetch()` CQ Consumer。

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

当前 Host ABI 采用以下固定布局：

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
    uint32_t validation_status; // only AIV block 0 writes this fixed field
    uint32_t reserved1;
    uint64_t reserved[7];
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
    union {
        uint32_t prefix_scratch[16]; // P0-B stable prefix scan, 64 B
        struct {                     // P0-C transport state, same 64 B
            uint64_t sq_head_begin, sq_head_end;
            uint64_t cq_consumer_begin, cq_consumer_end;
            uint32_t flags, owner, service_block, reserved0;
        } transport;
    };
    uint32_t reserved[8];
};
static_assert(sizeof(PrefetchRequestState) == 128);text
global_topk_ids[B][4][2048] : int32
~~~

- 每 Request 读取四个 Query 行；
- \`-1\` 为无效哨兵；
- Token 必须小于该 Request 的 History；Query 可见范围由上游 Score / Global TopK 负责，P0-B 不重复推导；
- `-1` padding 行不得产生候选。

### 5.2 权威 Cold 判定：复用 FinalizeExternalTopK 的分类结果

源码审计发现，NextGen 的 `FinalizeExternalTopK(query)` 已经调用 `EmitFinalClassification(query)`。后者使用 `ClassifyTopkHalf()`，并综合：

- `hotValid` / Owner；
- `reservedHot`；
- Direct Tail / `tailBounds`；
- `mapping` / LRU 物理槽解析；
- Token 哨兵与 History 边界。

最终把每个 TopK 位置对应的解析槽位写入 `ctx->locations[query][rank]`。

因此 P0-B 不应再复制一套 Hot / Reserved / Tail / Mapping 判定逻辑。否则两套分类器一旦在 Owner、LRU 或 Tail 边界上发生偏差，就可能把已有命中错误地当成冷候选，或者漏掉真正需要 Prefetch 的 Token。

P0-B 的权威候选条件为：

~~~cpp
token = global_topk_ids[query][rank];
slot  = ctx->locations[query][rank];

candidate = (token != UINT32_MAX) &&
            (token < history) &&
            (slot == UINT32_MAX);
~~~

这里 `slot == UINT32_MAX` 表示该有效 TopK Token 在 Finalize 分类阶段没有解析到已有可用槽位；它是 Prefetch miss 候选，而不是单凭 `mapping[token] == UINT32_MAX` 得出的结论。Candidate Kernel 还会检查 `pipeline_ab::Args::queryErrors[query*32]`；如果 Finalize 因输入、事件或分类错误提前退出，则整个 Request 的候选计数置零，避免读取未写出的 `ctx->locations`。

Prefetch Candidate Kernel 必须在 Finalize Kernel 之后、Resolver / Update 之前运行，并且只读 `ctx->locations`。P0-B 不修改 `locations`、Mapping、Journal、Row、hotValid 或 reservedHot。

这使 P0-B 与生产 Finalize 的分类语义保持单一事实来源。
### 5.3 P0 稳定排序与去重规则

为了使结果可复现，P0 暂定稳定扫描顺序：

~~~text
q = 0 -> 3
  rank = 0 -> 2047
    filter
    deduplicate against the request Bitmap (first Query occurrence wins)
    append in rank order while output budget remains
    continue validating remaining rows after output budget is full
~~~

注意：该策略是确定性的 Query 优先级，不是公平分配。若 Q0 单独产生的唯一 Cold Miss 已达到 `prefetch_limit`，Q1–Q3 将不再扫描，预算可能被 Q0 独占。P0-B 先固定这一语义以验证正确性；P0-C 前必须用 Q0 饱和、四 Query 均匀 Miss、长短 Query 混合三类数据评估。如果 Q0 优先导致明显的 Prefetch 覆盖率损失，再单独设计 rank-interleaved / fair-share 策略，不在当前正确性阶段隐式改变顺序。

每 Request 最多输出 2048 个 Candidate；实际数量为：

\[
N_{\text{candidate}}
\leq \min(\text{prefetch\_limit}, 2048)
\]

四个 Query 按序处理；每个 Query 内 TopK 位置由稳定前缀压缩输出。NextGen Global TopK 对每个 Query 合并互不重叠的连续 Task 分片，每个分片 TopK 位置唯一，因此单行 TopK ID 唯一；跨 Query 重复由 GM Bitmap 精确去重。

预算策略是确定性的 Query 优先级：Q0 的候选先占用预算，再依次处理 Q1–Q3。预算满后不再写入后续 Query 的候选，但仍继续扫描剩余行，以便发现非法 Token。该策略不是四个 Query 的公平配额；P0-B 先固定这一语义，公平分配留待性能覆盖率数据证明有必要后再设计。P0-B 必须加入重复 ID 的跨 Query 测试；如果上游 TopK 不能保证单行唯一，则先补充稳定的单行去重算法，不得依赖 atomic_add 的执行先后决定保留哪一个 rank。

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

- 新增 AIV-only Prefetch Candidate Kernel，排在 FinalizeExternalTopK 之后、Resolver 之前；先校验本 Request 对应的 4 个 Global StageStatus lane，再校验本 Request 四个 Query 的 Finalize epoch；
- 每个 Request 一个唯一 Block Owner；
- 读取原始 Global TopK IDs 与 Finalize 已写出的 `ctx->locations`；
- 使用 `token != UINT32_MAX && token < history && location == UINT32_MAX` 判定候选；
- 四个 Query 按序去重，稳定压缩输出 Candidate IDs 和每 Request 计数；预算达到上限后停止写输出，但仍扫描剩余 Query，确保后续行的非法 Token 不会被预算提前截断而漏检；
- 不重算 Hot / Reserved / Tail / Mapping 分类，不修改 Context；
- 不提交 WQE；P0-B 只验证 Candidate 结果，不宣称传输已完成。

### P0-C：WQE / SQ 提交

- 引入固定 256 WQE bank；
- 分离 WQE / Remote Low / Remote High / Slot UB 区域；
- 先证明 SQ Credit；
- 写 SQ 后统一提交 Doorbell；
- 成功后才发布 provisional Mapping / Journal / Row.pending，并把 `ctx->locations` 对应 miss 位置更新为物理目标 Slot；
- Resolver Producer 因 `locations` 已有目标 Slot 而不重复分配 / Fetch；最终 Fetch 必须继续等待 `flags[7]`。

### P0-D：CQ / Mapping 回滚 / 跨轮

- 复用既有 CompletePrefetch CQ Consumer 和 `flags[7]` 最终 Fetch 门控；
- CQ success 才发布 hotValid；
- CQ error 阻止 phase=1 最终 Fetch，并触发 Mapping / Journal / locations 回滚或退休；
- 逐项确认 Producer / Consumer 的提前工作只准备 Index / 描述符，不提前读取未完成 KV；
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
| 独立 Prefetch Args ABI | 已实现；128 B / 64 B 对齐，包含 workspace / Global StageStatus 分配大小 |
| GM Workspace 分区与容量 | Host 计算器和布局测试已实现；旧 ABI 版本布局测试曾通过，当前 ABI 变更后需重跑 |
| Candidate 过滤语义 | 已实现 Candidate Kernel 与 Host Oracle；尚未完成 CCE 编译和设备逐项对照 |
| Finalize 绑定身份 | Prefetch 专用 Finalize 入口校验真实 bindings 指针；旧单参数 Finalize 入口保留 |
| Invocation epoch 门控 | 已实现每 Request 4 个 Global StageStatus lane + 4 个 Finalize epoch 检查；Host Oracle 已覆盖，设备验证待做 |
| Workspace 越界 / 输出可见性 | 已加入真实分配大小检查、Header 校验状态、Candidate IDs / RequestState CleanCacheLines；待设备验证 |
| 固定 UB bank 设计 | 已提出，待 CANN 编译报告 |
| SQ Credit | **阻塞，需 KVAF ABI 证据** |
| Mapping / CQ Error Rollback | **阻塞，需 Resolver 与失败路径验证** |
| P0-B 设备实现 | Kernel 源码与独立 Host launch 入口已提交；未编译、未运行 |
| A5 设备验证 | 未开始 |

本文件是 P0 的设计约束，不代表设备代码已实现或已通过验证。后续每完成一个 P0 子阶段，必须在同一分支提交代码、脚本、日志索引和更新后的阶段报告。
