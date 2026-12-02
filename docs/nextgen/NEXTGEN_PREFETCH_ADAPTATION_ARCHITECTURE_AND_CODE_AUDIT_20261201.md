# NextGen Prefetch 适配方案：架构、代码调用链、改动设计与验证计划

> 文档用途：供独立模型和工程师进行架构审计、代码审计与验证方案复核。  
> 文档类型：源码事实审计 + 尚未实现部分的设计提案；两者明确分开。  
> 审计基线：KVIP 分支 **experiment/nextgen-v4-prefetch-p0c-c1-global-integration**，源码提交 **9180738de3def6f60d83ea3043069ac409e8fcc4**。  
> 硬件目标：Ascend A5 / Ascend950DT_9582；CANN 9.2.1；KVAF AIV BatchGet 接口。  
> 目标工作负载：Batch=16、每请求 4 个 Query、TopK=2048、Resident=16384、History=32K～512K。  
> 本文不代表生产接入批准；Prefetch WQE / CQ / Resolver 全链路仍需实现和验证。

---

## 0. 阅读约定与审计边界

本文使用以下标记，避免把代码现状、历史实验和未来设计混为一谈：

- **[源码已确认]**：在审计基线提交中直接检查了源码。
- **[已有验证]**：有当前对话提供的命令输出或仓库审计记录支撑。
- **[历史验证]**：曾经通过，但验证源码不是当前清理后的基线。
- **[未验证]**：当前没有足够证据。
- **[设计提案]**：建议的后续实现，不代表已经存在于代码中。
- **[阻断项]**：在关闭前不应宣称 Prefetch 全链路完成。

审计范围包括：

1. NextGen Score → Local TopK → Global TopK 的输入输出契约。
2. Global TopK 状态发布与 Epoch 协议。
3. FinalizeExternalTopK 如何消费 Global TopK，并生成 Locations / QueryErrors。
4. Candidate Kernel 如何筛选、去重、稳定压缩冷缺失 Token。
5. Host ABI、Workspace、H2D staging、Kernel launch 和 CMake 集成。
6. 旧 LI Prefetch 的 WQE、SQ、Doorbell、CQ 和 Resolver 完成语义。
7. NextGen 当前缺失的 WQE / CQ / Resolver 适配工作。
8. 当前代码中的验证缺口、风险和建议改动顺序。

本文不将 C2.1 编译成功等同于设备运行正确，也不将 Candidate 独立 Kernel PASS 等同于真实 Global → Finalize → Candidate 集成 PASS。

---

# 一、执行摘要

## 1.1 当前最重要的判断

NextGen Prefetch 目前不是一个已经端到端接通的 Prefetch 实现，而是一个分阶段搭建的验证架构：

- Score / Local TopK / Global TopK：已有独立 Kernel 和 Host launch API。
- FinalizeExternalTopK：已经复用现有 LI 分类逻辑，消费外部 Global TopK。
- Candidate Kernel：已经实现候选冷缺失 Token 的筛选、跨 Query 去重和稳定压缩。
- WQE / SQ 提交：NextGen Candidate 之后尚未接通。
- CQ 完成与 Resolver：NextGen Candidate 状态尚未接入现有 Resolver 的完成协议。
- 生产入口：现有 **kvip_nextgen_finalize_and_resolve** 仍明确拒绝非零 prefetch_limit，因此当前不能把它视为 Prefetch 生产入口。

**当前架构实际完成到 Candidate ID 生成，不是远端 KV 已经预取到位。**

## 1.2 最新构建证据

用户在 2026-12-01 提供的 A5 构建输出：

| 项目 | 结果 |
|---|---|
| 源码提交 | 9180738de3def6f60d83ea3043069ac409e8fcc4 |
| CANN 环境加载 | CANN_SOURCE_RC=0 |
| CANN 环境检查 | ASCEND_HOME_PATH=/usr/local/Ascend/cann-9.2.1 |
| C2.1 Runner | BUILD_RC=0 |
| Score / Local / Global 静态库 | 构建日志显示完成 |
| Finalize 静态库 | 构建日志显示完成 |
| Prefetch Candidate 静态库 | 构建日志显示完成 |
| libv9_bridge.so | 链接成功 |
| C2_UNIFIED_SYMBOLS_PASS | 出现 |
| C2_SCORE_HEADER_ISOLATION_PASS | 出现 |
| C2_1_UNIFIED_BUILD_PASS | 出现 |

构建目录：

    /tmp/nextgen-v4-c21-unified.P8jnNx

构建日志：

    /tmp/nextgen-v4-c21-build-20261201-211403.log

该结果证明：在该源码提交、CANN 9.2.1、KVAF Header 和 A5 SOC 配置下，C2.1 统一目标完成编译和链接。

**尚未由这份输出证明：**
- Prefetch 专用导出符号已经逐一通过独立 Symbol Gate；
- 当前清理后 Candidate 源码已在 A5 完成新的 Runtime 回归；
- 真实 Score / Local / Global → Finalize → Candidate 已完成设备集成；
- WQE 已提交、CQ 已完成、Resolver 已正确消费；
- Prefetch 有性能收益。

## 1.3 当前里程碑状态

| 里程碑 | 代码状态 | 验证状态 | 结论 |
|---|---|---|---|
| P0-A ABI / Workspace | 已实现 | Host ABI / Oracle 历史通过 | 需要基线复验 |
| P0-B Candidate | 已实现 | 历史 A5 独立运行通过，清理后未复验 | 待当前源码复验 |
| C2.1 Unified Build | 已实现 | 当前 9180738d A5 构建通过 | PASS |
| C1 Score / Local / Global | 已实现 | Host Planner / Oracle 通过 | A5 Device Gate 待执行 |
| Global → Finalize → Candidate | 有 Host API 和 Kernel | 尚无真实端到端设备证据 | 阻断 |
| P0-C WQE / SQ | 尚未接入 NextGen | 无 | 未实现 |
| P0-D CQ / Resolver | 尚未接入 NextGen Candidate State | 无 | 未实现 |
| P0-E Graph Replay / 生产接入 | 未完成 | 无 | 未实现 |
| 性能评估 | 无有效端到端 Prefetch 样本 | 无 | 不得宣称收益 |

---

# 二、总体架构：现状与目标必须分开

## 2.1 当前已经存在的代码链

当前代码可确认的调用结构：

    Host MTP Planner
        |
        v
    DevicePlan Pack / H2D
        |
        v
    Score Queue Kernel
        |
        v
    Local TopK Kernel
        |
        v
    Global TopK Kernel
        |
        |  StageLaneStatus[64] 发布
        v
    上游完成门控（当前 C1 验证采用 Host Gate）
        |
        v
    Finalize Prefetch Kernel
        |
        |  FinalizeExternalTopK
        |  输出 ctx->locations
        |  写 queryErrors / finalize epoch
        v
    Candidate Kernel（AIV-only，16 Blocks）
        |
        |  校验 Global StageStatus
        |  校验 Finalize QueryErrors / Epoch
        |  冷缺失过滤、跨 Query 去重、稳定压缩
        v
    PrefetchRequestState + CandidateIds

Candidate Kernel 输出的是候选 Token ID 和状态，不是 WQE，也不是 CQ 完成结果。

## 2.2 目标端到端架构

以下是建议的最终目标，不代表当前已经实现：

    Host Planner / DevicePlan
        |
        v
    Score -> Local TopK -> Global TopK
        |
        v
    Global StageStatus Gate
        |
        v
    FinalizeExternalTopK
        |
        v
    Candidate Filter / Dedup / Compact
        |
        v
    P0-C: Per-request SQ / WQE Submit
        |
        |  SQ credits / queue owner / WQE banks / Doorbell
        v
    P0-D: Unique CQ Completion Owner
        |
        |  CQE status / completed counters / timeout / error
        v
    Mapping / Residency Publish
        |
        v
    NextGen Resolver / Existing resolver primitives
        |
        v
    Output / Request Completion

目标架构必须保留以下状态边界：

1. **Stage Complete**：某个 Score / Local / Global 逻辑 Lane 的计算和输出发布完成。
2. **Finalize Complete**：某个 Query 的分类输出和 QueryError 检查完成。
3. **Candidate Filtered**：冷缺失 Token 已经生成，但没有提交 WQE。
4. **WQE Submitted**：SQ 已写入并完成 Doorbell 发布，但远端数据不一定已经到达。
5. **CQ Completed**：对应 CQE 已经观察并校验，才可认为传输完成。
6. **Resolver Ready**：映射、Residency 和后续 Resolver 需要的状态已经安全发布。

不能把以上状态合并成一个 ready 标志。

---

# 三、上游 Score / Local / Global 的职责和数据契约

## 3.1 Host Planner 与 DevicePlan

主要代码：

- csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/mtp_planner.cpp
- csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/device_plan.cpp
- csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp
- tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh

Host 侧根据 Batch 的 Key Length、Visible Length 和 H_cap 规划任务，再打包成 DevicePlan。

DevicePlan 负责将任务和每个 AIC 的任务区间传到设备端。H2D staging 使用调用方提供的 Host / Device Buffer，函数本身不隐藏分配或显式同步。

审计时必须保留两个概念：

- Planner 的任务分配是 Host 决策。
- Score / Local / Global 的实际完成状态是设备端 StageLaneStatus 决策。

不能用 Planner 返回成功代替 Kernel 完成验证。

## 3.2 Score Queue

源码：

csrc/operators/lightning_indexer_with_fetch/experiments/nextgen_v2_score_queue/b16_score_queue.cpp

Kernel：

v9_b16_score_clip_kernel

主要逻辑：

1. 输入 DevicePlan 的 Task 和 AIC Offset。
2. 一个 Task 表示某个 Batch、Group 和半开 S2 Tile 区间。
3. 通过 Visible Length 对 Task 终点裁剪。
4. 初始化 QLI Score Kernel 的 AIC / AIV 执行结构。
5. 所有任务共享原始输入、事件和逻辑 Score Buffer。
6. 任务执行不重新初始化底层 Score 目标，不进入旧 LI 的 FinishBaseBlock 旋转发布路径。
7. AIV 发布每个逻辑 Lane 的完成记录。

输出逻辑 Score 的主要布局为：

    Score[B][4][H]

Score 阶段的状态记录是 64 个 64-byte Lane：

- B=16。
- 每个 Batch 4 个 Query。
- 64 个逻辑 Query Lane。
- 每条 StageLaneStatus 为 64 bytes。

Score 阶段不是 Prefetch 阶段，也不直接提交 KVAF WQE。

## 3.3 Local TopK

源码：

csrc/operators/lightning_indexer_with_fetch/experiments/nextgen_v3_local_topk/b16_local_topk.cpp

Kernel：

v9_b16_local_topk_kernel

主要职责：

1. 对 Score Task 的局部区间执行 TopK。
2. 一个 Task 可以对应多个局部候选分片。
3. 输出每个 Task 的局部 Candidate Scores / Indices。
4. 使用独立 StageStatus 发布 64 个逻辑 Lane 的完成状态。

Local TopK 输出不是最终 Global TopK。其输出必须与 Task Offset、Task ID、Candidate Row ID 保持一致。

## 3.4 Global TopK

源码：

csrc/operators/lightning_indexer_with_fetch/experiments/nextgen_v3_global_topk/b16_global_topk.cpp

Kernel：

v9_b16_global_topk_kernel

主要职责：

1. 一个 AIV 负责一个逻辑 Query Row。
2. 根据该 Row 的 Offset 找到所属 Local TopK 分片。
3. 校验分片连续性、Group、Query、Tile 覆盖范围。
4. 对多个 Local TopK 候选执行精确合并。
5. 写出最终 Global TopK Index。

输出布局：

    GlobalTopKIds[B][4][2048]

逻辑上共有 64 行。

Global TopK 每行的 StageStatus 允许：

- kStageComplete
- kStageEmpty

错误状态使用 kStageErrorBase 及其后续错误码。

## 3.5 StageLaneStatus 的发布协议

源码：

csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h

结构：

    StageLaneStatus[64]

每条记录 64 bytes，主要字段：

| 字段 | 语义 |
|---|---|
| expected_epoch | Host 为当前 Invocation 准备的 Epoch |
| published_epoch | Device 完成发布时写入的 Epoch |
| code | NotRun / Complete / Empty / Error |
| tasks | 实际处理任务数 |
| tiles | 实际处理 Tile 数 |
| error | 错误码 |

Device 发布顺序：

1. 读取 expected_epoch。
2. 写 code、tasks、tiles、error。
3. DataSyncBarrier。
4. 最后写 published_epoch。
5. 再执行 DataSyncBarrier。

因此 published_epoch 是本次状态发布的提交标记。

Host / Device 消费方必须同时检查：

- expected_epoch 等于本次期望值；
- published_epoch 等于本次期望值；
- error 为 0；
- code 是允许的 Complete 或 Empty。

**只检查 code 或只检查 published_epoch 都不充分。**

---

# 四、FinalizeExternalTopK：如何从 Global TopK 生成分类 Locations

## 4.1 主要源码

- csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp
- csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_vector.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_topk_classify.h
- csrc/operators/lightning_indexer_with_fetch/include/context.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/pipeline_types.h

核心函数：

- RunLiFinalize
- QLIVector::FinalizeExternalTopK
- QLIVector::EmitFinalClassification

## 4.2 Finalize 的实际职责

Finalize 不重新计算 Score，也不重新执行 Global TopK。

它把 Global TopK 作为外部已完成输入，复用原有 LI 的最终分类逻辑，判断每个 TopK Token 当前处于什么状态。

主要流程：

1. 从 Finalize Bindings 取得 Context、Global TopK、Prefix Storage、Streaming Workspace。
2. 根据 BlockIdx 确定 Query，范围是 Batch × 4。
3. 检查 Prefetch Args 与当前 Context、Bindings、Streaming Workspace 是否一致。
4. 清除该 Query 上一次 Invocation 留下的 Finalize Epoch。
5. 初始化 QLI Kernel，启用 sequenceTopKOnly。
6. 调用 FinalizeExternalTopK(query)。
7. 从 Global TopK 读取该 Query 的 2048 个 Index。
8. 执行 EmitFinalClassification(query)。
9. 写入 ctx->locations[query][2048]。
10. 写入 queryErrors[query][32]。
11. 只有 Query Error 为 0 时，才发布本次 Finalize Epoch。
12. 完成 Kernel Pipe 生命周期。

## 4.3 Locations 的语义

Candidate Kernel 使用：

    location == UINT32_MAX

表示该 Token 尚未在当前分类中解析到有效物理位置，即 Candidate 的冷缺失候选。

    location != UINT32_MAX

表示该 Token 已被分类为有可用位置，不进入 Candidate 列表。

这里的 Locations 不是 Global TopK Index，也不是远端地址。

它是 Finalize 分类结果，供 Candidate 阶段进行 Cold Miss Filtering。

## 4.4 QueryErrors 的语义

当前 ABI 约定：

- 每个 Query 的 Error Record 为 32 个 uint32，即 128 bytes。
- Error Word 为第 0 个 Word。
- Finalize Epoch 位于第 2 个 Word。
- Query 索引为 batch * 4 + q。

Candidate 对一个请求的四个 Query 逐一检查：

- Error Word 必须为 0。
- Finalize Epoch 必须与 NextgenPrefetchArgs.expected_global_epoch 一致。

任意 Query 的 Finalize Error 或 Epoch 不一致，会使该请求的 Candidate 阶段失败。

## 4.5 当前重要风险：Finalize 前的 Global Gate

**[源码已确认]**

Host API：

kvip_nextgen_finalize_and_build_prefetch_candidates

要求调用方传入 upstream_validated == 1。

但 Host Wrapper 本身没有读取 Global StageStatus，也没有验证 64 条状态记录。它把这个参数作为调用方断言。

Candidate Kernel 确实会检查每个请求对应的 4 条 Global StageStatus，但这发生在 Finalize 之后。

因此，如果调用方错误地传入 upstream_validated=1：

1. Finalize 可能先消费尚未完成或过期的 Global TopK。
2. Candidate 后续可能检测到 Global StageStatus 失败。
3. Candidate 会拒绝输出，但 Finalize 已经执行过。

**[设计提案]**

必须在 Finalize 消费 Global TopK 之前建立真实 Gate，选择以下方案之一：

A. 验证阶段采用 Host Gate：

- Score / Local / Global 依次执行。
- 每个阶段完成后同步。
- Host 检查全部 64 条状态。
- 通过后才启动 Finalize。

B. 生产阶段采用 Device Gate：

- 在 Finalize Kernel 内，针对每个 Query 检查其对应 Global StageStatus。
- 只有本请求四条记录全部通过，才调用 FinalizeExternalTopK。
- 否则写入 QueryError，保持 Finalize Epoch 未发布。
- Candidate 再做一次消费侧校验。

B 更适合减少 Host 同步，但必须先验证设备端状态读取和缓存可见性语义。

不能把 upstream_validated=1 本身视为设备完成证明。

---

# 五、P0-B Candidate Kernel：代码逻辑逐步说明

## 5.1 主要源码

csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp

Kernel：

v9_nextgen_prefetch_candidate_kernel

Launch Geometry：

- KERNEL_TYPE_AIV_ONLY。
- 16 Blocks。
- 每个 Block 对应一个 Batch Request。
- 每个 Request 一个 Candidate State、Bitmap 和 CandidateIds 区域。

## 5.2 输入

| 输入 | 布局 | 用途 |
|---|---|---|
| GlobalTopKIds | B×4×2048 | 四个 Query 的最终 TopK Token |
| Context.locations | B×4×2048 | Finalize 的分类结果 |
| Global StageStatus | 64 条 | 检查本次 Global 完成状态 |
| Streaming Workspace QueryErrors | B×4×32 Word | 检查 Finalize Error / Epoch |
| Prefetch Args | 128 bytes | 当前 Invocation 描述符 |
| Prefetch Workspace | Header + Payload | 输出状态、Bitmap、CandidateIds |

## 5.3 每个 Request 的执行顺序

### Step 1：验证 Args / Context / Workspace

检查内容包括：

- Prefetch Magic / ABI Version / struct_bytes。
- Batch 必须为 16。
- History 在 32768～524288 范围内，并且 256 对齐。
- Resident 必须为 16384。
- TopK Row Stride = 2048。
- TopK K = 2048。
- Candidate Capacity = 2048。
- Prefetch Limit 不超过 Candidate Capacity。
- Service Blocks = Batch。
- WQE Bank Size = 256。
- Global StageStatus 指针、大小和对齐。
- Streaming Workspace 和 QueryErrors 指针。
- Finalize Bindings 必须与实际 Kernel 参数传入的 Pointer Array 完全一致。
- Workspace Header 中各区间不重叠、Offset 对齐、总长度没有越界。

结构校验失败时，不应该继续访问变长 Workspace Payload。

### Step 2：初始化 Request State

调用 InitializeCandidateState。

写入：

| 字段 | 初始化值 |
|---|---|
| generation | 当前 expected_global_epoch |
| phase | Empty |
| error | 0 |
| candidate_count | 0 |
| accepted_count | 0 |
| submitted_wqes | 0 |
| submitted_batches | 0 |
| completed_batches | 0 |
| reserved[8] | 0 |

注意：当前 Candidate 只负责生成候选 Token，不负责提交 WQE，因此后三个 Transport Counter 保持为 0。

### Step 3：检查 Global StageStatus

每个 Request 检查：

    stage_status + request * 4

要求该请求的四条 Query Lane 都满足：

- expected_epoch = 本次 Epoch。
- published_epoch = 本次 Epoch。
- error = 0。
- code = Complete 或 Empty。

一个 Query Empty 不代表整个 Request 失败。

一个 Query 的状态错误则使该 Request 的 Candidate 失败。

### Step 4：检查 Finalize QueryErrors

逐个检查该请求四个 Query：

- Error Word 为 0。
- Finalize Epoch 等于本次 Epoch。

不满足时：

- 设置 Candidate Error。
- phase 进入 Failed。
- candidate_count 清零。
- 不进入候选压缩。

### Step 5：清空 Request Bitmap

Bitmap 的逻辑容量为：

    ceil(History / 32) 个 uint32

每个 Request 独立拥有一份 Bitmap。

这确保：

- 同一 Request 的四个 Query 可以跨 Query 去重。
- 不同 Request 的相同 Token ID 不会互相去重。

### Step 6：按 Q0 → Q1 → Q2 → Q3 顺序扫描

每个 Query 有 2048 个 TopK 位置。

对每个位置：

1. 读取 Token。
2. Token == UINT32_MAX：视为 Padding，跳过。
3. Token >= History：记录 Invalid Token Error。
4. Location != UINT32_MAX：已经解析，跳过。
5. Location == UINT32_MAX：视为冷缺失候选。
6. 对 Bitmap 对应 Token Bit 执行 Atomic OR。
7. 只有此前未设置的 Bit 才能被选入 Candidate。

因此，跨 Query 重复 Token 只保留第一次出现。

### Step 7：SIMT Prefix Scan

每个 SIMT Thread 处理 4 个位置。

总线程数：

    512

Warp 数：

    512 / 32 = 16

每个 Thread 对自己的 4 个位置产生一个 4-bit Selected Mask。

随后：

1. 计算本 Thread 的 Selected Count。
2. Warp 内执行 Prefix Scan。
3. 每个 Warp 的 Thread 31 写入该 Warp 总数。
4. Warp 0 对 16 个 Warp Count 再执行 Prefix Scan。
5. 每个 Thread 得到自己的全局输出位置。
6. 按原始 Rank 顺序写入 CandidateIds。

这个流程保留 Query 内的 TopK Rank 顺序。

### Step 8：跨 Query 累计 Candidate Count

Q0 完成后，candidate_count 例如为 3。

Q1 的 output_base 应该读取 3。

Q2 的 output_base 应该读取 5。

Q3 的 output_base 应该读取 6。

对应：

| Query | 本轮新增 | output_base | 累计 |
|---|---:|---:|---:|
| Q0 | 3 | 0 | 3 |
| Q1 | 2 | 3 | 5 |
| Q2 | 1 | 5 | 6 |
| Q3 | 0 | 6 | 6 |

### Step 9：GM Cache Visibility 修复

这是本轮已经定位过的真实 P0 缺陷。

SIMT 侧通过：

    asc_stcg(&state->candidate_count, ...)

发布 Candidate Count。

AICore 外层在 VF 结束后如果直接普通读取：

    state->candidate_count

可能通过 DCache 读到旧值。

此前 A5 实际出现过：

- 每个 Query 的 scan_total 正确。
- 每个 Query 的 selected_count 正确。
- AICore 每次读取到的 output_base 都是 0。
- 最终 state_count 为 0。

当前源码已经改为：

    ReadGmByPassDCache<uint32_t>(&state->candidate_count)

并且同类跨执行上下文字段也采用绕过 DCache 的读取：

- state->error
- state->phase
- 最终 state->candidate_count

SetFlag / WaitFlag 仍然保留。

这里必须区分：

- SetFlag / WaitFlag：负责执行阶段同步。
- ReadGmByPassDCache：负责选择正确的 GM 读取路径。
- 二者不能相互替代。

### Step 10：结束状态发布

如果无错误：

    phase = Filtered

如果有错误：

    phase = Failed
    candidate_count = 0

成功时清理 CandidateIds 有效输出区间的 Cache Lines，并清理 Request State。

Candidate Kernel 不修改生产 Mapping，也不提交 WQE。

## 5.4 Candidate 算法的确定语义

当前代码定义的 Candidate 语义：

1. 只处理冷缺失 Token。
2. Padding 不进入 Candidate。
3. Invalid Token 使所属 Request 失败。
4. 同一 Request 跨 Query 去重。
5. 不同 Request 独立去重。
6. 保留 Query 优先级 Q0 → Q3。
7. 保留每个 Query 内 TopK Rank 顺序。
8. Prefetch Limit 是每个 Request 的总预算。
9. 达到预算后仍继续扫描后续 Query，以检测预算之后的非法 Token。
10. 错误 Request 不向后续 Submit 阶段提供有效 Candidate。

---

# 六、ABI 与 Workspace：字段、大小、生命周期

## 6.1 NextgenPrefetchArgs

源码：

csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h

结构大小：

- alignas(64)
- sizeof = 128 bytes

关键字段：

| 字段 | 语义 |
|---|---|
| context | rotating::Context Device Pointer |
| global_topk_ids | Global TopK 输出 |
| workspace | Prefetch Workspace Device Pointer |
| streaming_workspace | pipeline_ab::Args |
| finalize_bindings | Finalize 使用的同一 Pointer Array |
| expected_global_epoch | 当前 Invocation Generation |
| batch | 固定 16 |
| history | 当前 History |
| resident | 固定 16384 |
| token_bytes | 与 Context Shape 一致 |
| topk_row_stride | 2048 |
| topk_k | 2048 |
| prefetch_limit | 每个 Request 的候选预算，0～2048 |
| candidate_capacity | 固定 2048 |
| service_blocks | 固定等于 Batch |
| wqe_bank_size | 256 |
| flags | 必须启用 Global Status Validation |
| workspace_bytes | Device Workspace 分配容量 |
| global_stage_status | 64 条 StageLaneStatus |
| global_stage_status_bytes | 必须等于 4096 |

ABI 当前版本：

    kPrefetchAbiVersion = 1

如果未来修改结构字段、语义或状态机，必须评估是否提升 ABI Version。

## 6.2 PrefetchWorkspaceHeader

结构：

- alignas(128)
- sizeof = 128 bytes

包含：

- Magic / ABI Version / struct_bytes。
- Batch / History / Bitmap Words。
- Candidate Capacity。
- RequestState Offset / Stride。
- Bitmap Offset / Stride。
- CandidateIds Offset / Stride。
- Total Bytes。
- validation_status。

Header 与 Payload 都在同一个 Workspace Device Allocation 内。

## 6.3 PrefetchRequestState

结构：

- alignas(128)
- sizeof = 128 bytes

当前布局：

| 字段 | 当前 P0-B 用途 |
|---|---|
| generation | 当前 Invocation Epoch |
| phase | Empty / Filtered / Failed |
| error | Candidate 错误 |
| candidate_count | Candidate 数量 |
| accepted_count | 预留给后续 Submit |
| submitted_wqes | 预留给后续 SQ |
| submitted_batches | 预留给后续 SQ |
| completed_batches | 预留给后续 CQ |
| prefix_scratch[16] | Candidate Prefix Scan |
| transport | 与 prefix_scratch 共用 64-byte Union |
| reserved[8] | 保留，当前要求为 0 |

特别注意：

prefix_scratch 与 transport 是 Union，不能在 Candidate Prefix Scan 尚未完成时由其他执行单元复用。

Candidate 完成后，P0-C 才能初始化 transport 视图。

## 6.4 Workspace 计算公式

定义：

- B = Batch。
- H = History。
- C = Candidate Capacity。
- A = 128-byte Alignment。

则：

    bitmap_words = ceil(H / 32)

    bitmap_bytes = bitmap_words * 4

    bitmap_stride = align_up(bitmap_bytes, 128)

    state_stride = sizeof(PrefetchRequestState) = 128

    candidate_stride = C * 4

    state_offset = sizeof(PrefetchWorkspaceHeader)

    bitmap_offset = state_offset + B * state_stride

    candidate_offset = bitmap_offset + B * bitmap_stride

    total_bytes = align_up(
        candidate_offset + B * candidate_stride,
        128
    )

固定约束：

- B = 16。
- C = 2048。
- H 在 32768～524288 之间且 256 对齐。

已验证的历史 Host Layout 样本：

| History | Bitmap Stride / Request | Total Workspace |
|---:|---:|---:|
| 32768 | 4096 B | 198784 B |
| 65536 | 8192 B | 264320 B |
| 131072 | 16384 B | 395392 B |
| 524288 | 65536 B | 1181824 B |

这些值来自 Host Layout 测试记录，后续仍应在当前基线执行一次回归。

## 6.5 H2D staging 与内存生命周期

Host API：

- kvip_nextgen_prefetch_args_bytes
- kvip_nextgen_prefetch_workspace_header_bytes
- kvip_nextgen_prefetch_workspace_layout
- kvip_nextgen_init_stage_status
- kvip_nextgen_stage_prefetch_args
- kvip_nextgen_stage_prefetch_workspace_header
- kvip_nextgen_stage_global_stage_status

约束：

| 对象 | 对齐 |
|---|---:|
| NextgenPrefetchArgs Host / Device | 64 B |
| Workspace Header / Workspace Device Base | 128 B |
| StageLaneStatus Host / Device | 64 B |
| Finalize Bindings Pointer Array | 8 B |
| Context.locations | 128 B |
| Streaming Workspace / QueryErrors | 128 B |

这些 staging API 使用 aclrtMemcpyAsync：

- 在调用方指定 Stream 上排队。
- 不隐藏内存分配。
- 不执行显式设备同步。
- 如果需要真正异步 H2D，Host Buffer 必须使用 Page-Locked Memory。
- Host Descriptor 在 Stream 消费完成之前必须保持有效且不可修改。

Graph Replay 必须重新准备 Invocation Epoch 和状态记录，不能依赖上一次 Graph 执行留下的状态。

---

# 七、旧 LI Prefetch：必须保留的 SQ / CQ 语义

## 7.1 主要源码

- csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer_vector.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/indexer/indexer.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h
- csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp
- KVAF Header：kvaf_batch_get_device.h

## 7.2 旧 LI 的服务调用链

旧 LI 的关键顺序：

    FinishBaseBlock
        |
        v
    rotating::EpochAt
        |
        v
    AIC / AIV Event 8 同步
        |
        v
    QLIVector::RotateFetch
        |
        v
    AdvanceWindow
        |
        v
    PipeBarrier
        |
        v
    rotating::Service
        |
        v
    FastService
        |
        v
    UnionColdTopk / PrepareCandidateWqes
        |
        v
    SubmitWqesAt
        |
        v
    SQ Producer Index / Doorbell
        |
        v
    Service Event.complete

这里的 Event.complete 仅表示该 Service Epoch 的服务任务已经执行完毕。

**它不代表远端 KV 已经传输完成。**

## 7.3 FastService 的职责

当前旧实现中，FastService 主要负责：

1. 等待或依赖前一 Epoch 的服务完成。
2. 读取每个 Request 的 Row 状态。
3. 获取 TopK / Locations 对应的候选数量。
4. 执行 UnionColdTopk，去重并得到 Cold Candidate。
5. 根据 Prefetch Limit 和 Window Limit 裁剪数量。
6. 从 Mapping、地址表和 Entity 中准备 WQE。
7. 为每个请求准备 SQ 生产者位置。
8. 生成 WQE。
9. 将 WQE 写入 SQ Ring。
10. 更新 SQ Producer Index。
11. 执行 Doorbell。
12. 更新 Row 的 slots / requests / pending。
13. 最后发布 Event.complete。

当前旧实现使用：

- 每个 Request 的 ctx->args[b*2] 作为 Prefetch Queue View。
- ctx->args[b*2+1] 保留给 Final Queue。
- MappingJournal 记录已分配的 Prefetch Ordinal 与 Token。
- ctx->mapping 建立 Token 到物理 Slot 的映射。
- ctx->lruSlots 和 Change Records 维护 Residency 相关信息。
- SubmitWqesAt 按 WQE Bank 写入 SQ。

## 7.4 SubmitWqesAt 的职责

源码：

prefetch.h 中的 SubmitWqesAt

主要工作：

1. 读取 Queue State。
2. 获取 Entity 元数据。
3. 读取 SQ Depth、SQ 地址和 Doorbell 地址。
4. 准备 WQE 所需的控制字段。
5. 根据 Remote Address、Local Output Address、Token Bytes、Physical Slot 构建 WQE。
6. 按 Bank Size 分批写入 SQ。
7. 处理 SQ Ring Wrap。
8. 等待 MTE3 完成。
9. 更新 SQ Producer Index。
10. 执行 Doorbell。

当前 NextGen Candidate Kernel 没有调用这个函数。

不能因为 PrefetchRequestState 已经存在 sq_head_begin / sq_head_end，就认为 SQ 已经完成适配。

## 7.5 CQ 完成：CompletePrefetch

源码：

staged_fetch_worker.h

核心函数：

- DrainCq
- DrainQueue
- CompletePrefetch

旧路径由每个 Request 的 Resolver Finalize Owner 负责 CQ Drain。

CompletePrefetch：

1. 读取 Row.pending。
2. 获取该 Request 的 Prefetch Queue。
3. 读取 CQ Consumer Index。
4. 对每一个 Pending Completion 轮询 CQE。
5. 检查 CQE Owner / Phase。
6. 检查 CQE Error。
7. 统计完成数量。
8. 提交 CQ Consumer Index。
9. 更新 Row.pending / Row.error。
10. 更新 KVAF Core Status。

这是一套独立于 Doorbell 的完成协议。

**Doorbell 成功只代表提交动作已经发布，不代表 CQ 已经完成。**

## 7.6 Resolver 中的唯一 CQ 消费者

源码：

streaming.cpp 的 FinalizeStreaming

在 v9_streaming_resolve_update 中：

- 每个 Batch 的 role 0 执行 Producer 和 FinalizeStreaming。
- role 1 执行 Consumer。
- 其他角色执行 OutputWorker。
- 其他 Block 负责 FetchQueryGroup。

FinalizeStreaming 中调用 CompletePrefetch。

因此旧实现的 CQ 消费者不是任意 Fetch Worker，而是每个 Request 的唯一 Resolver Finalize Owner。

NextGen 必须保留单一 CQ Owner，不能让 Candidate、Submit Kernel、Q Worker、Resolver 同时消费同一 CQ。

---

# 八、当前 NextGen 与旧 LI Prefetch 的关键差异

| 对比项 | 旧 LI Prefetch | NextGen 当前实现 |
|---|---|---|
| Candidate 来源 | 旧 LI 增量 TopK / Locations | Global TopK + Finalize Locations |
| Candidate 去重 | UnionColdTopk / Mapping / Bitmap | Request Bitmap + Prefix Scan |
| Candidate 输出 | 进入 WQE 准备流程 | CandidateIds |
| Mapping 更新 | PrepareCandidateWqes 过程中执行 | Candidate Kernel 不修改 |
| Slot 分配 | 旧 LRU / Prefetch Ordinal 机制 | 尚未接入 |
| WQE 构造 | FinalBuild / SubmitWqesAt | 尚未接入 |
| SQ 提交 | SubmitWqesAt | 尚未接入 |
| Doorbell | 旧 Prefetch Service | 尚未接入 |
| CQ 完成 | CompletePrefetch | 尚未接入 |
| Resolver | v9_streaming_resolve_update | 当前 API 未把 Candidate State 接入 |
| Epoch | 旧 Rotation Epoch / Event | NextgenPrefetchArgs.expected_global_epoch |
| 执行粒度 | Rotation Epoch / Service Lane | B16，每请求一个 Candidate Block |

因此，旧代码可以作为 WQE / CQ 语义参考，但不能直接把 FastService 整体搬到 NextGen。

旧 FastService 依赖：

- AdvanceWindow。
- Rotation Epoch。
- Row 状态。
- 旧 Incremental Metadata。
- Mapping Journal。
- Prefetch Queue View。
- Event.complete。

NextGen Candidate 是 Global TopK 之后的一次性候选生成，不具备旧 Service 的全部前置状态。

---

# 九、当前代码审计发现：必须明确的缺口

## P0-01：NextGen Full Prefetch 入口尚未实现

**[源码已确认]**

kvip_nextgen_finalize_and_resolve 当前：

- 启动普通 v9_nextgen_finalize_kernel。
- 启动现有 v9_streaming_resolve_update。
- 要求 prefetch_limit == 0。
- 没有接收 NextgenPrefetchArgs。
- 没有启动 Candidate Kernel。
- 没有启动 NextGen WQE Submit。

因此它目前是无 Prefetch 的 NextGen Finalize / Resolve 路径。

## P0-02：Finalize 前的 Global Status Gate 依赖调用方断言

kvip_nextgen_finalize_and_build_prefetch_candidates 要求 upstream_validated == 1，但 Host Wrapper 不负责读取 64 条 StageStatus。

Candidate 在 Finalize 后才校验 Global StageStatus。

这需要通过 Host Gate 或 Finalize Device Gate 解决，不能只依赖 API 参数。

## P0-03：P0-C WQE / SQ 尚未实现

Candidate Kernel 只写 CandidateIds。

当前未实现：

- Candidate 到 Remote Address 的映射。
- Physical Slot / Prefetch Ordinal 分配。
- SQ Credit / Owner 协议。
- WQE 生成。
- SQ Ring 写入。
- SQ Producer Index 发布。
- Doorbell。
- 部分提交错误恢复。

## P0-04：P0-D CQ / Resolver 尚未实现

PrefetchRequestState 已有 completed_batches 等字段，但 Candidate 不负责 CQ。

当前 NextGen Candidate State 没有被 CompletePrefetch 消费。

如果直接把 Candidate Kernel 后接旧 Resolver，Resolver 不会自动知道 NextGen Candidate 的提交数量和 CQ 所有权。

## P1-01：C2.1 Symbol Gate 没有覆盖全部 Prefetch API

当前 C2.1 构建脚本检查了 Score / Local / Global / Planner / Finalize Resolve 等符号。

但它没有逐一检查：

- kvip_nextgen_prefetch_args_bytes
- kvip_nextgen_prefetch_workspace_header_bytes
- kvip_nextgen_prefetch_workspace_layout
- kvip_nextgen_init_stage_status
- kvip_nextgen_stage_prefetch_args
- kvip_nextgen_stage_prefetch_workspace_header
- kvip_nextgen_stage_global_stage_status
- kvip_nextgen_prefetch_candidates_only
- kvip_nextgen_finalize_and_build_prefetch_candidates

Candidate 静态库已在构建日志中完成，但必须补齐导出符号验收，才能把 C2.1 定义为 Prefetch Unified API Gate。

## P1-02：C2.1 Source Hash Manifest 未覆盖全部 Prefetch 关键源文件

当前 run_nextgen_v4_c2_unified_build.sh 的 source-sha256 输入列表没有完整包含：

- nextgen_prefetch_candidate.cpp
- nextgen_prefetch_abi.h
- context.h
- pipeline_types.h

虽然 test_commit.txt + clean worktree 可以锚定整个源码提交，但 Manifest 应覆盖实际影响 Prefetch ABI 和 Kernel 的全部关键文件，便于独立模型和外部审计者验证源文件与产物关系。

## P1-03：C1 Device Runner 仍有 CANN Source 严格模式风险

当前 run_nextgen_prefetch_p0c_c1.sh 的 Device Mode：

- 启动时使用 set -Eeuo pipefail。
- 加载 CANN 前只执行 set +u。
- 直接 source CANN set_env.sh。
- 没有将 source 放入 if 条件。

这与此前已在 A5 复现的 CANN 9.2.1 可选 Driver Metadata grep 与 errexit 问题相同。

因此 C1 Host Mode PASS 不代表 C1 Device Mode 的 CANN 初始化已经可靠。

**建议先将 C1 Runner 改为与 C2.1 Runner 相同的条件 source 方式，捕获返回码，显式恢复严格模式，并记录 CANN Source Log。**

## P1-04：Candidate 清理后的当前源码需要重新执行 A5 Runtime

历史 Candidate A5 PASS 的源码版本为：

aad23267ea0a2e6ae1559d4e4334e22f9b0c0dbc

该版本之后移除了临时 Diagnostic 写入和 Python Debug 解码。

当前基线 Candidate 源码已经清理 Debug 字段，但审计记录明确说明清理后的源码尚未重新完成 A5 Runtime 运行。

因此历史 20/20 Candidate 场景 PASS 不能直接作为当前 9180738d 源码的 Runtime PASS。

## P1-05：Candidate Header validation_status 的 Invocation 生命周期需要强化

当前 Candidate Kernel 在 Block 0 通过 Workspace Header 发布：

- Running
- Success
- BadArgs

但在部分早期参数失败路径中，Kernel 可能在写入 Running 之前返回。

如果 Graph Replay 复用 Workspace，而 Host 未重置 validation_status，可能残留上一次 Invocation 的状态。

建议 Host 每次 Invocation 都重新初始化 Header 的 validation_status，并增加 Generation 关联或等价的有效性检查。

不能只凭一次历史 Success 判断当前 Invocation 成功。

## P1-06：Python 正式 Workspace 分配接口尚未接入 Prefetch

当前 python/kvip/operators/lifetch/workspace.py 维护旧 LIFetch Workspace。

P0 Candidate Runtime Test 自己手工分配：

- Host / Device Prefetch Args。
- Workspace Header。
- Prefetch Workspace。
- StageStatus。
- QueryErrors。
- Finalize Bindings。

建议新增独立 NextGen Prefetch Workspace 管理对象，而不是直接改变旧 LIFetchWorkspace 默认布局。

---

# 十、建议的详细代码改动方案

本节是**设计提案**，不表示已经提交或实现。

核心原则：

1. 保持旧 Generic LI / 旧 Prefetch 默认路径不变。
2. NextGen Prefetch 继续独立 Forward / 独立入口。
3. 先建立真实 Global → Finalize → Candidate，再做 WQE。
4. 先保证状态、所有权和数据一致性，再做并行和性能优化。
5. 每一阶段只改变一个主要变量。
6. 不同时修改 Bitmap、TopK、KVAF Service 和 Resolver 调度。

## Phase A：构建与验证基础补齐

### A1. 修复 C1 Runner 的 CANN 初始化

文件：

tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh

改动：

- 使用 if source 方式加载 CANN。
- 捕获 CANN Source RC。
- 保存 CANN Source Log。
- 显式检查 ASCEND_HOME_PATH。
- 恢复 set -Eeuo pipefail。
- 保证失败只退出 Runner 子进程，不退出用户交互式 Shell。

不修改 CANN 安装目录。

### A2. 完善 C2.1 构建验收

文件：

tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh

增加 Source Hash 输入：

- nextgen_prefetch_candidate.cpp
- nextgen_prefetch_abi.h
- context.h
- pipeline_types.h
- nextgen_stage_status.h
- nextgen_finalize.cpp
- nextgen_launch.cpp
- api.h
- CMakeLists.txt

增加 Symbol Gate：

- Prefetch Args / Header Bytes。
- Workspace Layout。
- StageStatus Init。
- Prefetch Args H2D。
- Workspace Header H2D。
- Global StageStatus H2D。
- Candidate-only Launch。
- Finalize + Candidate Launch。

每个 Symbol 必须逐一存在，缺失即退出。

构建 PASS 还应包含：

- test_commit.txt。
- source-sha256.txt。
- evidence-sha256.txt。
- libv9_bridge.so。
- exported-symbols.txt。
- ldd.txt。
- SHA256 逐项核对。
- 源码 Commit 和实际 Worktree 一致。

### A3. 将 P0 Candidate Runtime 改成可复用 C2.1 Unified Library

建议新增 Runtime-only 入口或扩展已有 Runner：

输入：

- 已验证的 C2.1 BUILD_DIR。
- 已验证的 Unified Library。
- 当前源码 Commit。
- 物理 NPU。
- Runtime Manifest。

Runtime-only 不重新编译，直接使用已验证的 C2.1 产物。

这样可以避免：

- C2.1 编译一次。
- P0 Runtime 又独立编译一次。
- 两次产物源码或 CMake 选项不一致。

必须检查 Unified Library SHA 与 C2.1 Manifest 一致。

## Phase B：真实 Global → Finalize → Candidate 集成

目标：

**Candidate 不再使用人为注入的 Global Status / Finalize Error，而是消费真实上游 Kernel 的输出。**

### B1. 新增真实集成测试

建议新增：

tests/operators/lifetch/experiments/nextgen_prefetch_global_finalize_candidate_integration_test.py

测试流程：

1. 准备当前 Batch=16 / History / Resident / Token Bytes。
2. Host 初始化 Score、Local、Global 三套独立 StageStatus。
3. 使用同一个 Invocation Epoch。
4. H2D StageStatus / DevicePlan / Args。
5. 启动 Score。
6. 同步并验证 Score 64 条 Status。
7. 启动 Local TopK。
8. 同步并验证 Local 64 条 Status。
9. 启动 Global TopK。
10. 同步并验证 Global 64 条 Status。
11. 对 Global TopK 输出执行独立 Oracle 对比。
12. 通过真实 Host Gate 后启动 Finalize + Candidate。
13. Finalize 读取真实 Global TopK。
14. Finalize 写 Locations / QueryErrors / Finalize Epoch。
15. Candidate 读取真实 Global StageStatus 和 Finalize QueryErrors。
16. Copy Back Workspace。
17. 对 16 个 Request State 和 CandidateIds 执行 Oracle 检查。

第一版必须使用 Host Gate，先把正确性边界闭合。

Host Gate 的同步成本暂时接受，不在该阶段优化。

### B2. Finalize 前置 Global Device Gate

在 Host Gate 版本通过后，增加生产方向的 Device Gate。

建议修改：

csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp

在调用 FinalizeExternalTopK 之前：

- 取得本 Query 对应的 Global StageStatus。
- 检查 expected_epoch。
- 检查 published_epoch。
- 检查 code。
- 检查 error。
- 不通过则写 QueryError，不调用 FinalizeExternalTopK，不发布 Finalize Epoch。
- 通过后才进入分类。

这样 Candidate 的二次 Gate 与 Finalize 的前置 Gate 形成双向保护：

- Finalize 防止消费不完整 Global TopK。
- Candidate 防止消费不完整 Finalize 输出。

需要特别验证 Status 的 GM 可见性和内存屏障，不能仅依赖 Kernel Launch 顺序。

### B3. 统一 Epoch 生命周期

Host 每次 Invocation：

1. 生成非零 Epoch。
2. 初始化 Score / Local / Global StageStatus。
3. 初始化 Prefetch Args。
4. 初始化 Workspace Header validation_status。
5. 初始化 QueryErrors。
6. 在同一个 Stream 排入 H2D 和 Kernel Launch。

Finalize：

- 在本次 Query 开始时清除旧 Finalize Epoch。
- 成功后发布本次 Epoch。

Candidate：

- 验证 Global published_epoch。
- 验证 Finalize Epoch。
- 写 RequestState.generation。

Graph Replay：

- 每次必须使用新的有效 Epoch。
- 不允许复用上一次成功 Epoch 来掩盖当前未执行的 Kernel。
- 必须覆盖 Stale Global Epoch、Stale Finalize Epoch、重复执行和错误重放场景。
- 需要明确 32-bit Epoch 回绕和 ABA 规避策略。

## Phase C：P0-C Candidate → WQE / SQ Submit

目标：

将 CandidateIds 变成真实 KVAF BatchGet WQE，并提交到每个 Request 的 Prefetch SQ。

建议新增独立文件：

csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_submit.cpp

建议新增 Kernel：

v9_nextgen_prefetch_submit_kernel

初期 Launch：

- AIV-only。
- 16 Blocks。
- 每个 Request 一个 Submit Owner。
- 不跨 Request 共享 SQ 写入状态。

### C1. Submit 输入检查

每个 Block 检查：

- RequestState.generation。
- RequestState.phase 必须是 Filtered。
- RequestState.error 必须为 0。
- candidate_count <= candidate_capacity。
- accepted_count 初始为 0。
- Queue / Entity / Address / Output 指针有效。
- Queue Owner 唯一。
- SQ / CQ 状态合法。
- Candidate Token 全部在 History 范围内。
- Candidate Token 不重复。
- 物理 Slot 不冲突。
- Prefetch Limit 和可用 Queue Credit 不越界。

### C2. Candidate 到 WQE 的映射

需要从：

    CandidateIds[request][candidate]

获得：

- Remote KV Address。
- Local Output Address。
- Token Bytes。
- Physical Slot。
- Prefetch Ordinal。
- KVAF Entity / Queue 参数。

可审计复用的旧代码：

- PrepareCandidateWqes
- FinalBuild
- SubmitWqesAt

但不能直接复用 FastService 的完整执行流程。

原因：

- FastService 依赖 Rotation Epoch。
- FastService 依赖 AdvanceWindow。
- FastService 依赖旧 Row / Incremental Metadata。
- NextGen Candidate 是 Global TopK 后的一次性候选集合。

应该只复用已经审计清楚的 WQE 编码、地址转换和 SQ 写入协议。

### C3. WQE Bank

当前 ABI 定义：

    kPrefetchWqeBankSize = 256

每个 Request 最多 2048 个 Candidate。

理论上最多需要 8 个 256-Entry Bank。

但是：

- 256 是当前 ABI 的 Bank 配置。
- 不能仅凭该值推断 SQ 深度。
- 不能假定一个 Bank 就等于一个 CQE。
- 必须先审计 KVAF 的 WQE / CQE Completion Granularity。

### C4. RequestState Transport 字段

P0-C 可以复用：

    PrefetchRequestState.transport

建议定义：

| 字段 | 建议语义 |
|---|---|
| sq_head_begin | 本次 Submit 起始 SQ Producer |
| sq_head_end | 本次 Submit 结束 SQ Producer |
| cq_consumer_begin | Submit 前 CQ Consumer Snapshot |
| cq_consumer_end | CQ Completion 后的 Consumer Snapshot |
| owner | Request Queue Owner |
| service_block | Submit Owner Block |
| flags | Submit / Error / Partial 状态 |

Counters 建议定义：

| 字段 | 建议语义 |
|---|---|
| candidate_count | Candidate 阶段输出数量 |
| accepted_count | 通过 Submit Admission 的数量 |
| submitted_wqes | 实际写入 SQ 的 WQE 数量 |
| submitted_batches | 实际发布的 Submit Bank / Batch 数 |
| completed_batches | 以 KVAF 实际 CQE 粒度定义的完成数量 |

注意：completed_batches 的单位必须以 KVAF Completion ABI 审计为准，不能未经验证就认为它等于 submitted_batches。

### C5. 状态发布顺序

建议至少明确以下顺序：

1. 验证 Queue / Entity / Credit。
2. 决定本次可接受数量。
3. 构造 WQE。
4. 写 SQ Ring。
5. 等待 SQ 写入完成。
6. 发布 SQ Producer Index。
7. Doorbell。
8. 记录提交状态。
9. phase 进入 Submitted。

部分提交失败必须保留已提交数量，不能把状态伪装成“未提交”。

不能在 Doorbell 之后立刻宣称 CQ 完成。

### C6. Mapping / Residency 的发布策略

必须重点评审：

- ctx->mapping 的写入时机。
- lruSlots 的更新时机。
- MappingJournal 的写入时机。
- Change Records 的写入时机。
- Physical Slot 的占用与回收。
- Resolver 是否可能在 CQ 完成之前读到新 Mapping。

建议先定义唯一的 Mapping Commit Point：

- 传输完成前，哪些状态只是 Reserved / Inflight。
- CQ 完成后，哪些状态变成可供 Resolver 使用的 Valid / Resident。
- 失败或部分成功时，如何回滚或标记无效。
- 如何防止 Request 之间覆盖相同物理 Slot。

不能仅因为旧 FastService 在 PrepareCandidateWqes 中更新 Mapping，就默认 NextGen 可以无条件沿用同一写入时序。

## Phase D：P0-D CQ Completion 与 Resolver 接入

目标：

在不修改旧 Generic LI 默认行为的情况下，让 NextGen Prefetch State 能被唯一 CQ Owner 消费，并在完成后进入 Resolver。

建议新增独立 Host API，例如：

    kvip_nextgen_finalize_submit_resolve_prefetch(...)

现有：

    kvip_nextgen_finalize_and_resolve(...)

继续保持原有 no-prefetch 语义，不直接改变其行为。

建议增加独立 Resolver 入口或明确的 NextGen Resolver 分支。

优先复用：

- DrainCq
- DrainQueue
- CompletePrefetch 中已经验证的 CQE 检查逻辑

但要解决旧 CompletePrefetch 依赖 Row.pending，而 NextGen 当前状态在 PrefetchRequestState 中的问题。

必须明确以下两种方案之一：

A. 新增 CompleteNextgenPrefetch：

- 从 PrefetchRequestState 读取提交计数和 Queue Snapshot。
- 使用同一 KVAF CQ 协议。
- 每个 Request 只有一个 Completion Owner。
- 完成后更新 PrefetchRequestState。

B. 在 NextGen Resolver 前，将已经审核过的 NextGen 状态转换成旧 Resolver 可消费的 Row State。

方案 B 可能降低改动量，但会重新引入旧 Row 状态语义，必须评估是否符合 NextGen 独立执行路径原则。

**建议先实现 A，减少对旧 Row 的隐式依赖。**

CQ Completion 必须检查：

1. CQE Owner / Phase。
2. CQE Error。
3. Completion Count。
4. Consumer Index。
5. Timeout。
6. Partial Completion。
7. SQ Producer 与 CQ Consumer 的一致性。
8. RequestState.generation。

只有确认完成后才能发布 Resolver 可消费状态。

## Phase E：生产入口与性能评估

只有 P0-A～P0-D 全部通过后，才进入：

- NextGen Prefetch 完整 Forward。
- Graph Capture / Replay。
- 多 Request 并发。
- 多 History / 长短混合。
- KVAF SQ / CQ 压力。
- TPOT P50 / P95。
- HBM Traffic。
- Prefetch Overhead。
- End-to-End Throughput。

保持 Prefetch Disabled 的原始 NextGen 作为对照组。

---

# 十一、Host / Python Workspace 的适配方案

当前：

python/kvip/operators/lifetch/workspace.py

主要管理旧 LIFetch Workspace：

- Context Rows。
- Mapping。
- Locations。
- Events。
- LRU Slots。
- Prefix Storage。
- Resolver Scratch。

当前 Prefetch Runtime Test 在测试文件中自行创建 Prefetch ABI Buffer，没有正式的 Workspace Manager。

**[设计提案]**

建议新增独立类，例如：

    NextgenPrefetchWorkspace

负责：

1. 调用 Host ABI 获取 Prefetch Args Size。
2. 调用 Host ABI 获取 Workspace Header Size。
3. 调用 Workspace Layout 计算总大小。
4. 分配 Host Pinned Args / Header / StageStatus。
5. 分配 Device Args / Workspace / StageStatus。
6. 管理 Invocation Epoch。
7. 维护 Finalize Bindings Pointer Array。
8. 管理 QueryErrors。
9. 在同一 Stream 上执行 H2D staging。
10. 确保 Host Buffer 生命周期覆盖异步 H2D。
11. Graph Replay 时刷新 Epoch 和状态。

建议不要直接改变旧 LIFetchWorkspace 的默认分配逻辑。

NextGen Prefetch 仍然应该通过显式 Opt-in 方式接入。

---

# 十二、完整验证策略

必须按 Gate 逐级推进，不能跨级宣称成功。

## Gate 0：源码与构建溯源

检查：

- Branch / Commit。
- Clean Worktree。
- CANN 版本。
- SOC_VERSION。
- KVAF Header。
- Python / torch / torch_npu。
- CMake / CCE Compiler。

通过条件：

- 源码 Commit 唯一。
- Runner Bash Syntax PASS。
- CANN Source PASS。
- Source Manifest 完整。
- Unified Build RC=0。
- Unified Library 存在。
- Symbol Gate 完整。
- SHA256 校验一致。
- ldd 无 not found。

当前证据：

C2.1 当前提交 9180738d 构建 PASS。

尚需补充：

Prefetch 专用 Symbol Gate 和 Manifest 完整性检查。

## Gate 1：Host ABI / Workspace / Candidate Oracle

使用：

- run_nextgen_prefetch_p0_host_tests.sh
- nextgen_prefetch_workspace_layout_test.cpp
- nextgen_prefetch_candidate_oracle_test.cpp
- nextgen_cache_visibility_contract_test.py

覆盖：

1. Batch=16。
2. History=32768。
3. History=65536。
4. History=131072。
5. History=524288。
6. Workspace Offset。
7. 128B Alignment。
8. Overflow。
9. Bad Batch / Bad History / Bad Capacity。
10. Candidate Oracle。
11. Prefix Scan。
12. Dedup。
13. Budget。
14. Invalid Token。
15. Empty Query。
16. Reserved State 保持为 0。

通过条件：

- Host ABI Static Assert。
- Layout 精确匹配。
- Candidate Oracle 完全一致。
- 不存在越界。
- 不存在未定义状态。

## Gate 2：C1 真实 Score / Local / Global

使用：

run_nextgen_prefetch_p0c_c1.sh

先修复其中 CANN Source 的严格模式问题。

建议设备验证顺序：

1. smoke。
2. smoke_q2。
3. v05。
4. v07。
5. v08。
6. v09。
7. v10。

第一轮以 correctness-only 为目标。

每个 Stage 都必须：

- 同步完成。
- 检查 64 条 Status。
- 检查 Epoch。
- 检查 Error。
- 检查输出 Buffer。
- 检查 Exact Score / Local Membership / Global Membership。

当前已有 C1 Host Planner / Oracle PASS，但不是 Device PASS。

## Gate 3：当前清理源码的 Candidate A5 Runtime

使用：

nextgen_prefetch_p0_device_runtime_test.py

建议直接使用当前 C2.1 Unified Library，或先将现有 Runner 改成 Runtime-only 模式，避免重复编译。

覆盖 History：

- 32768。
- 524288。

每个 History 运行 10 个场景：

1. cross_query_dedup。
2. cross_request_isolation。
3. resolved_and_padding。
4. all_resolved。
5. budget_zero。
6. q0_budget_priority。
7. capacity_2048。
8. invalid_after_budget。
9. stale_global_epoch。
10. stale_finalize_epoch。

总计：

    2 History × 10 Scenarios = 20 Runs

必须验证：

- 16 个 Request State。
- generation。
- phase。
- error。
- candidate_count。
- CandidateIds 顺序。
- accepted_count = 0。
- submitted_wqes = 0。
- submitted_batches = 0。
- completed_batches = 0。
- reserved[8] = 0。

该 Gate 仍然是 Candidate 独立测试，不能作为真实 Global / Finalize 集成证明。

## Gate 4：真实 Global → Finalize → Candidate

这是当前最重要的集成 Gate。

使用真实：

- Score 输出。
- Local TopK 输出。
- Global TopK 输出。
- Global StageStatus。
- FinalizeExternalTopK。
- Locations。
- QueryErrors。
- Finalize Epoch。
- Candidate Kernel。

不允许人为注入 epoch-valid StageStatus 或 Finalize Error Record。

验证：

1. Global TopK 与 Oracle 完全一致。
2. Global StageStatus 64 条全部通过。
3. Finalize 每个 Query 都完成。
4. Finalize Epoch 正确。
5. QueryErrors 为 0。
6. Locations 与独立分类 Oracle 一致。
7. CandidateIds 与 Candidate Oracle 一致。
8. Request State 全部有效。
9. 不同 Request 的 Bitmap 不串扰。
10. 重复 Invocation 不读到旧 Epoch。

## Gate 5：SQ / WQE 独立验证

P0-C 实现后，先不启动完整 Resolver。

先单独验证：

- CandidateIds → Remote Address。
- CandidateIds → Physical Slot。
- Entity ABI。
- WQE 16-Word Layout。
- WQE Owner / Completion Encoding。
- Registered Base / Canonical Base 地址转换。
- SQ Ring Wrap。
- SQ Depth。
- SQ Credit。
- Bank Size 256。
- 2048 Candidate 上限。
- Partial Submit。
- Doorbell 发布顺序。
- Request 独占 SQ Owner。

建议提供独立 WQE Oracle，逐字段比较实际设备生成的 WQE。

## Gate 6：CQ Completion / Resolver

验证：

- 每个 Request 只有一个 CQ Owner。
- 不存在重复 Drain。
- 不存在漏读 CQE。
- CQE Error 能正确传递。
- Timeout 能正确终止。
- Partial Completion 状态可恢复或明确失败。
- submitted / completed 计数定义一致。
- Mapping 只有在允许的时点才可被 Resolver 消费。
- Resolver 只在 CQ Completion 通过后读取对应数据。
- 错误 Request 不污染其他 Request。

## Gate 7：Graph Replay / 稳定性

覆盖：

- 多次重复 Graph Replay。
- Epoch 递增。
- Stale Global Epoch。
- Stale Finalize Epoch。
- Candidate Workspace 复用。
- Header validation_status 复用。
- 连续零 Candidate。
- 全部 Candidate。
- 部分提交。
- CQ Timeout。
- 不同 History 切换。
- Host Pinned Buffer 生命周期。
- 同一 Stream 的 H2D / Kernel 顺序。

## Gate 8：性能

只在 Gate 0～7 全部通过后执行。

至少对比：

- Prefetch Disabled。
- Prefetch Enabled。

统一：

- 模型。
- Batch。
- History。
- TopK。
- Dataset。
- Graph Replay。
- NPU。
- Stream。
- Warmup。
- Replay 次数。

分解：

- Score。
- Local TopK。
- Global TopK。
- Finalize。
- Candidate。
- WQE Build。
- SQ Submit。
- Doorbell。
- CQ Wait。
- Resolver。
- End-to-End。

输出：

- P50 / P95。
- TPOT。
- Throughput。
- HBM Traffic。
- Candidate 数量。
- Accepted 数量。
- WQE 数量。
- CQ 完成数量。
- Prefetch 覆盖率。
- 无收益场景。

---

# 十三、必须单独审计的同步与缓存问题

## 13.1 SIMT / AICore GM 可见性

当前 Candidate 已经出现过：

- SIMT asc_stcg 写入。
- AICore 普通读取。
- AICore 读取到旧值。

因此后续代码审计必须逐字段建立 Producer / Consumer 表：

| 字段 | Producer | Consumer | 写入方式 | 读取方式 | 同步 |
|---|---|---|---|---|---|
| candidate_count | SIMT VF | AICore | asc_stcg | ReadGmByPassDCache | V_S |
| error | SIMT VF / AICore | AICore | atomic / asc_stcg | ReadGmByPassDCache 或已验证路径 | V_S |
| phase | SIMT VF | AICore | asc_stcg | ReadGmByPassDCache | V_S |
| Stage published_epoch | AIV | Candidate / Host | WriteGmByPassDCache | 必须验证一致的消费路径 | DDR barrier |
| Finalize Epoch | Finalize AIV | Candidate | GM store + CleanCacheLines | 必须验证 | Finalize Kernel 顺序 |

表中仍需针对 A5 实际缓存语义做设备验证。

## 13.2 Event 与内存可见性不是同一件事

- HardEvent 负责执行管线阶段之间的依赖。
- CrossCore Event 负责 AIC / AIV 或跨核执行同步。
- DataSyncBarrier 负责相应内存发布顺序。
- DCache Bypass / Cache Maintenance 负责实际数据可见性路径。

不能用一个 Event 的存在，推导所有 GM 数据都必然可见。

## 13.3 Workspace 不可重复使用的边界

Candidate 执行时：

- Bitmap 被清空。
- RequestState 被重新初始化。
- CandidateIds 只写有效 Count。
- Header validation_status 由 Block 0 写入。

Submit 执行前：

- 必须确保 Candidate Kernel 已经结束。
- 必须确认 RequestState.phase 为 Filtered。
- 才能复用 prefix_scratch / transport Union。

CQ 完成前：

- CandidateIds、RequestState 和 Queue Snapshot 仍然是后续审计证据。
- 不能被新的 Invocation 提前覆盖。

Graph Replay 必须通过 Epoch 区分不同 Invocation。

---

# 十四、代码改动清单与优先级

| 优先级 | 文件 | 改动内容 | 类型 |
|---|---|---|---|
| P0 | run_nextgen_prefetch_p0c_c1.sh | 修复 CANN source 严格模式 | 构建验证 |
| P0 | run_nextgen_v4_c2_unified_build.sh | 补齐 Prefetch Source Hash / Symbol Gate | 构建验证 |
| P0 | nextgen_prefetch_global_finalize_candidate_integration_test.py | 真实 Global → Finalize → Candidate | 集成测试 |
| P0 | nextgen_finalize.cpp | 增加 Finalize 前 Global Status Gate | Kernel 正确性 |
| P0 | nextgen_prefetch_candidate.cpp | 当前清理版本 A5 复验，必要时单变量修复 | Kernel 正确性 |
| P0 | nextgen_prefetch_submit.cpp | 新增 Candidate → WQE / SQ Submit | 新 Kernel |
| P0 | staged_fetch_worker.h 或新 NextGen Completion 文件 | 建立 NextGen CQ Completion Owner | Transport |
| P0 | streaming.cpp 或新 NextGen Resolver 文件 | 接入 NextGen Prefetch State | Resolver |
| P1 | api.h | 新增独立 Prefetch Submit / Resolve API | Host ABI |
| P1 | nextgen_launch.cpp | 新增对应 Host Wrapper | Host Launch |
| P1 | CMakeLists.txt | 加入 Submit / Resolver Kernel 和独立 Target | Build |
| P1 | workspace.py | 新增 NextgenPrefetchWorkspace | Python Workspace |
| P1 | Candidate / Submit Runtime Test | 增加真实集成、WQE、CQ、Replay 测试 | Runtime |
| P2 | profiling / evidence scripts | 完整成本拆解与性能报告 | Performance |

---

# 十五、建议的实际研发顺序

不建议现在直接开始 P0-C WQE Kernel 编码。

正确顺序：

1. C2.1 Build Artifact Provenance 和 Prefetch Symbol Gate。
2. C1 A5 Score / Local / Global Device Gate。
3. 当前清理源码 Candidate A5 Runtime。
4. 真实 Global → Finalize → Candidate 集成。
5. Finalize 前置 Global Device Gate。
6. 再设计 Candidate → WQE / SQ。
7. WQE Oracle 与 SQ Runtime。
8. CQ Completion。
9. Resolver 接入。
10. Graph Replay。
11. 性能评估。

理由：

如果 Global / Finalize / Candidate 还没有真正接通，就直接增加 WQE：

- 可能把上游错误转化成错误的远端 DMA。
- 会引入 SQ / CQ 新变量。
- 会混淆 Candidate 错误与 Transport 错误。
- 会增加调试复杂度。
- 无法判断收益或故障到底来自哪一层。

因此必须先闭合真实 Candidate 输入输出。

---

# 十六、交给其他模型的独立审计问题

请其他模型不要只做文档润色，应独立读取审计基线源码，逐项给出文件、函数、数据结构和证据。

## A. 架构正确性

1. Score / Local / Global 的数据布局是否一致？
2. FinalizeExternalTopK 是否真正消费 Global TopK，而不是走旧 LI TopK？
3. Finalize 的 QueryErrors / Epoch 发布是否覆盖所有错误返回路径？
4. Candidate 的冷缺失语义是否与旧 LI Prefetch 一致？
5. Candidate 跨 Query 去重是否严格保持 Q0→Q3 优先级？
6. Candidate Bitmap 是否有跨 Request 污染风险？
7. upstream_validated 是否构成不可靠的 Host 断言？

## B. ABI / Workspace

1. 128-byte Workspace 布局是否存在越界或整数溢出？
2. Workspace Header 是否覆盖所有必要的容量检查？
3. PrefetchRequestState Union 的生命周期是否安全？
4. validation_status 是否存在 Graph Replay stale-success 风险？
5. ABI Version 是否足以覆盖后续 Transport 字段语义变化？
6. Host / Device 对齐是否完全一致？

## C. AIC / AIV / Cache Visibility

1. 所有跨 SIMT / AICore GM 状态是否选择了正确的读写路径？
2. ReadGmByPassDCache 是否覆盖所有需要的字段？
3. CleanCacheLines 是否足以保证 StageStatus / QueryErrors 消费语义？
4. Event / Barrier 是否有遗漏？
5. Header、RequestState、CandidateIds 的 Cache Clean 范围是否准确？
6. 多 Block 是否存在对同一状态字段的并发写入？

## D. KVAF Transport

1. 旧 PrepareCandidateWqes 是否可以安全复用？
2. WQE 的地址转换、Physical Slot 和 Output 地址是否一致？
3. SQ Producer / CQ Consumer 是否有明确的唯一所有者？
4. SQ Credit 是否正确？
5. Ring Wrap 是否正确？
6. Doorbell 与 CQ Completion 是否被正确区分？
7. 部分提交和 CQ Timeout 是否有完整恢复策略？
8. NextGen RequestState 与旧 Row 是否应该桥接，还是完全独立？

## E. Resolver / 生产接入

1. 是否可以复用现有 Resolver Producer / Consumer / OutputWorker？
2. 如何保证 CQ 完成之前 Resolver 不读到新 Mapping？
3. 如何保证旧 Generic LI 路径不受影响？
4. 是否应该新增独立 NextGen Resolver Kernel？
5. Host Gate 与 Device Gate 的成本和正确性如何取舍？

## F. 验证设计

1. 当前测试是否真正覆盖当前源码 Commit？
2. Candidate 历史 PASS 是否被错误地当成清理后源码 PASS？
3. 是否有真正的 Global → Finalize → Candidate Runtime Test？
4. 是否覆盖 512K History？
5. 是否覆盖 Graph Replay / stale epoch？
6. 是否有 WQE 字段 Oracle？
7. 是否有 CQ Completion Oracle？
8. 是否有 End-to-End Prefetch Disabled / Enabled 性能对照？

请其他模型把结论分成：

- 已经被源码证明。
- 已经被 A5 运行证明。
- 逻辑上合理但未验证。
- 当前设计存在缺陷。
- 必须补充的测试。
- 建议修改的文件与函数。

---

# 十七、最终结论

当前 NextGen Prefetch 的核心思路是：

**复用 NextGen Global TopK 的精确输出，利用现有 Finalize 分类逻辑获得每个 Token 的 Residency / Location 状态，再通过独立 Candidate Kernel 生成稳定、去重、预算受控的冷缺失 Token 列表。**

这是一条合理的分阶段适配路线。

但 CandidateIds 只是 Prefetch 的输入准备，不是 Prefetch 完成。

真正完整的 Prefetch 还必须闭合：

    Candidate
      -> Address / Slot
      -> WQE
      -> SQ
      -> Doorbell
      -> CQE
      -> Mapping / Residency
      -> Resolver

当前最重要的研发决策：

1. 不改变旧 LI 默认执行路径。
2. 先完成真实 Global → Finalize → Candidate 的设备集成。
3. 修复 Finalize 前置 Global Gate。
4. 再独立开发 WQE / SQ。
5. 保留唯一 CQ Owner。
6. 最后接入 Resolver 和 Graph Replay。
7. 所有正确性通过后才进行性能优化。

**当前 C2.1 Unified Build 已通过，但 Prefetch 端到端适配尚未完成。**

这是本次架构评审必须坚持的结论。

---

# 十八、2026-12-02 验证基础设施修复与下一轮执行门槛

本节记录架构文档提交后，针对 C1 / C2.1 验证脚本完成的实际代码修改。它们只修改验证基础设施，没有修改 Score、Local TopK、Global TopK、Finalize 或 Candidate Kernel 的执行逻辑。

## 18.1 已提交的验证脚本修复

当前分支新增两个提交：

| 提交 | 修改文件 | 改动 |
|---|---|---|
| \`31991df387dc8de249ab69f7fe02cbd72089451f\` | \`run_nextgen_prefetch_p0c_c1.sh\` | CANN source 条件执行、RC 捕获、ASCEND_HOME_PATH 检查、CANN Log 入证据 |
| \`5e6b1f08d5e47b17aaabf4f8122811c36bcb0227\` | \`run_nextgen_v4_c2_unified_build.sh\` | 补齐 Prefetch 源码 Hash、KVAF Header Hash、Candidate Runtime Test Hash 和 Prefetch API Symbol Gate |

### C1 Runner 修复

原脚本在 \`set -Eeuo pipefail\` 下只执行 \`set +u\`，随后直接 \`source "$CANN/set_env.sh"\`。

现已改为：

1. 初始化 \`USER\`。
2. 仅在 CANN Source 阶段关闭 nounset。
3. 将 source 放入 if 条件执行。
4. 捕获 \`CANN_SOURCE_RC\`。
5. 显式恢复 \`set -Eeuo pipefail\`。
6. 检查 \`ASCEND_HOME_PATH\` 是否存在且为目录。
7. 显式设置 \`ASCEND_HOME_PATH\` 和 \`ASCEND_CANN_PACKAGE_PATH\`。
8. 保存 \`cann-set-env.log\`，并将其纳入最终证据 Hash。

同时，C1 Source Hash 清单补入 \`test_nextgen_v3b_resource_gate.py\`。

### C2.1 Source Hash 补齐

新增纳入 \`source-sha256.txt\` 的文件：

- \`include/context.h\`
- \`include/nextgen_prefetch_abi.h\`
- \`op_kernel/pipeline_types.h\`
- \`op_kernel/nextgen_prefetch_candidate.cpp\`
- \`op_kernel/staged_topk_classify.h\`
- \`op_kernel/indexer/indexer_vector.h\`
- KVAF \`kvaf_batch_get_device.h\`
- \`nextgen_prefetch_p0_device_runtime_test.py\`
- C1 Runner
- C2.1 Runner

原来已纳入的 \`api.h\`、\`nextgen_launch.cpp\`、\`nextgen_stage_status.h\`、\`nextgen_finalize.cpp\` 等文件继续保留。

### C2.1 Prefetch Symbol Gate 补齐

现在必须逐一检查以下 9 个 Prefetch Host API：

1. \`kvip_nextgen_prefetch_args_bytes\`
2. \`kvip_nextgen_prefetch_workspace_header_bytes\`
3. \`kvip_nextgen_prefetch_workspace_layout\`
4. \`kvip_nextgen_init_stage_status\`
5. \`kvip_nextgen_stage_prefetch_args\`
6. \`kvip_nextgen_stage_prefetch_workspace_header\`
7. \`kvip_nextgen_stage_global_stage_status\`
8. \`kvip_nextgen_prefetch_candidates_only\`
9. \`kvip_nextgen_finalize_and_build_prefetch_candidates\`

任意符号缺失时，C2.1 必须失败，不允许打印 \`C2_UNIFIED_SYMBOLS_PASS\` 或 \`C2_1_UNIFIED_BUILD_PASS\`。

最终 \`evidence-sha256.txt\` 现在也覆盖：

- Unified Shared Library
- Exported Symbols
- LDD 输出
- compile_commands
- default-off targets
- Score Header Overlay
- Source Hash Manifest
- test_commit
- CANN Source Log

## 18.2 当前分支与代码变更边界

上述两个验证脚本提交之后，分支 HEAD 为：

\`\`\`
5e6b1f08d5e47b17aaabf4f8122811c36bcb0227
\`\`\`

这两个提交均未修改 \`csrc/operators/lightning_indexer_with_fetch\` 下的算子源码。因此，Score / Local / Global / Finalize / Candidate 的算子源码仍与架构审计基线 \`9180738de3def6f60d83ea3043069ac409e8fcc4\` 一致。

此前构建目录：

\`\`\`
/tmp/nextgen-v4-c21-unified.P8jnNx
\`\`\`

对应的是旧基线 \`9180738d\` 和旧 C2.1 验收脚本。它可以作为历史构建记录，但**不能代替本次新增 Prefetch Source Hash / Symbol Gate 的重新构建结果**。

## 18.3 A5 环境参数

最近一次确认的环境参数如下；运行前仍需检查对应路径存在：

| 参数 | 路径 / 值 |
|---|---|
| KVIP 仓库 | \`/tmp/KVIP-nextgen-v4-b4-plan-bf8665b3\` |
| CANN | \`/usr/local/Ascend/cann-9.2.1\` |
| KVAF Include | \`/home/z00945955/Fuse/gitcode_proj/scripts/third_party/KVAF/access_operator/demo/aiv_batch_get/include\` |
| Python VENV | \`/home/z00945955/Fuse/nextgen-79c6a225/venv\` |
| Python | \`/home/z00945955/Fuse/nextgen-79c6a225/venv/bin/python\` |
| Runtime Manifest | \`/tmp/nextgen-prefetch-p0c-c1-runtime.env\` |
| SOC | \`Ascend950DT_9582\` |

之前的构建目录和 Library 路径仅用于历史证据，不应在新 Gate 中复用为本次构建产物。

## 18.4 下一轮验证顺序

必须按以下顺序执行：

1. 从最新分支 HEAD 建立干净隔离 Worktree。
2. 执行 C2.1 Unified Build，确认 Prefetch 全部 9 个 API 导出。
3. 检查 Build Commit、Source Hash、KVAF Header Hash、Library Hash 和 LDD。
4. 在确认物理 NPU 空闲后执行 C1 Device smoke。
5. C1 smoke 通过后，执行当前清理版 Candidate A5 Runtime（History 32K / 512K，共 20 个场景）。
6. 再执行 C1 长序列场景（优先 v07，History 512K）。
7. 上述 Gate 通过后，开发并执行真实 Global → Finalize → Candidate 集成测试。

C1 Device 与 Candidate Runtime 仍是两个不同 Gate：

- C1 Device 证明真实 Score / Local / Global 设备执行和 Host Gate。
- Candidate Runtime 证明 Candidate Kernel，但其输入 Global StageStatus / Finalize QueryErrors 仍由测试合成。
- 两者均通过仍不等于真实 Finalize 集成通过。

在真实 Global → Finalize → Candidate 集成通过之前，不进入 WQE / SQ 实现。

## 18.5 本轮状态

| 项目 | 状态 |
|---|---|
| C1 Runner CANN 初始化修复 | 已提交，尚待 A5 执行 |
| C2.1 Prefetch Source Hash 补齐 | 已提交，尚待 A5 执行 |
| C2.1 Prefetch Symbol Gate 补齐 | 已提交，尚待 A5 执行 |
| 新基线 C2.1 Build | 待执行 |
| C1 Device | 待执行 |
| 当前 Candidate 清理版 A5 Runtime | 待执行 |
| 真实 Global → Finalize → Candidate | 待实现 / 待验证 |
| WQE / SQ / CQ / Resolver | 暂不进入 |

**本轮提交完成的是验证门槛修复，不是 Prefetch Runtime PASS。**

## 18.6 Finalize 前置 Global Device Gate：代码已提交，待编译与设备验证

在本轮静态审计中，确认原有 Prefetch Finalize Kernel 会在 Candidate 检查 Global StageStatus 之前调用 \`FinalizeExternalTopK\`。这意味着调用方即使错误地声明 \`upstream_validated=1\`，Finalize 仍可能提前消费无效或过期的 Global TopK。

现已在 \`nextgen_finalize.cpp\` 增加设备端前置 Gate，提交如下：

| 提交 | 修改 |
|---|---|
| \`d509305a186ba5f6284113fc57a830a8ad8b41ee\` | 增加 Global StageStatus 检查、QueryErrors Invocation 清理和失败状态发布 |
| \`7e988f1ded98d8cc5d7fdd529c89ea2773175927\` | 将 Prefetch Descriptor Helper 参数修正为 \`__gm__ const\` 地址空间限定 |

### Gate 的实际检查

对当前 AIV Block 对应的 Query Lane：

1. Global StageStatus 指针必须非空、64-byte 对齐。
2. \`global_stage_status_bytes\` 必须等于 \`kStageStatusBytes\`。
3. Prefetch Flags 必须启用 Global Status Validation，且不能包含未知 Flag。
4. \`expected_epoch\` 必须等于本次 \`expected_global_epoch\`。
5. \`published_epoch\` 必须等于本次 \`expected_global_epoch\`。
6. \`error\` 必须为 0。
7. \`code\` 必须为 \`kStageComplete\` 或 \`kStageEmpty\`。

状态字段通过 \`ReadGmByPassDCache<uint32_t>\` 读取，与 StageStatus Publisher 的 GM DCache Bypass 写入路径保持一致。

### 失败行为

- 不调用 \`FinalizeExternalTopK\`。
- QueryErrors 第 0 Word 写入 \`1U << 18\`。
- Finalize Epoch 保持为 0。
- Candidate 后续仍执行自己的 Global StageStatus 和 Finalize Epoch 检查，因此保留消费侧第二道 Gate。

每次 Prefetch Finalize Invocation 会先清空当前 Query 的 32-Word QueryErrors Record，防止 Graph Replay 复用旧错误或旧成功 Epoch。

### 对旧路径的影响

原有 \`v9_nextgen_finalize_kernel(bindings)\` 仍以 \`prefetch_args=nullptr\` 调用 \`RunLiFinalize\`。新增 Gate 和 QueryErrors Invocation 清理仅在 Prefetch Descriptor 非空时生效；旧 no-prefetch Finalize 路径不进入该分支。

### 验证状态

**当前仅为源码提交，尚未通过 CCE 编译或 A5 Runtime。**

必须在本次重新执行 C2.1 Unified Build 后，继续验证：

- 正常 Complete Lane 能进入 Finalize。
- 正常 Empty Lane 能进入 Finalize。
- Stale Expected Epoch 被拒绝。
- Stale Published Epoch 被拒绝。
- NotRun / Error Code 被拒绝。
- 非零 Stage Error 被拒绝。
- 单 Query Gate 失败不污染其他 Query。
- 失败 Query 的 Finalize Epoch 保持 0。
- Candidate 对失败 Request 正确发布 Failed 状态。

在这些场景通过之前，不把 Device Gate 标记为已验证。
