# NextGen Prefetch P0-B 代码审计与阶段交接（2026-12-01）

## 1. 审计范围

本阶段只推进 **P0-B：Global TopK 之后的 Cold Candidate 收集**。目标是建立一条可独立验证的设备路径：

\`Global TopK -> FinalizeExternalTopK -> Prefetch Candidate -> Host Oracle 对照\`

本阶段不提交 WQE，不分配物理 Prefetch Slot，不修改生产 Mapping / Journal / Row，不接入 CQ。

- Repository: \`zxdgongjue-spec/KVIP\`
- Branch: \`experiment/nextgen-v4-prefetch-p0-architecture\`
- P0-A / P0-B 审计基线: \`62f6db8b358281f8193b65b2713244095008858b\`
- 本报告覆盖的代码状态: \`521a49a9407f62ce75fb0a43b23fe1ffda18a9ff\`
- 本报告与交接文档 HEAD: \`54b9b3347ea0e04393a4b7c4994e210f227fffba\`（该提交更新报告；代码状态仍为上一行 SHA）
- 目标环境: Ascend A5 / Ascend950DT_9582 / CANN 9.2.1
- 本报告不代表 CCE 编译或 A5 设备运行已通过。

## 2. 已确认的执行链

### 2.1 输入与 Finalize

1. Score / Local TopK / Global TopK 在同一设备 Stream 上依次执行。
2. Global TopK 将 \`int32[B][4][2048]\` 写入 Finalize bindings 的 \`[9]\`，并通过 64 条 \`StageLaneStatus\` 发布每个逻辑 Query 的完成状态。
3. P0-B 使用新的 \`v9_nextgen_finalize_prefetch_kernel(bindings, prefetch_args)\`。
4. Finalize 仍调用现有 \`QLIVector::FinalizeExternalTopK(query)\`，复用 \`ClassifyTopkHalf()\` 及既有 Hot / Owner / Reserved / Direct Tail / Mapping / LRU 语义。
5. Finalize 将每个 Query 的分类结果写入 \`ctx->locations[query][rank]\`。
6. P0-B invocation 开始时，Finalize 先清零本 Query 的旧 completion epoch；只有分类成功并执行 \`FreeEventID()\` 后，才将本次 \`expected_global_epoch\` 写入 \`queryErrors[query*32+2]\`。若参数校验或分类失败，Candidate 不能读到旧 epoch。

旧路径保持独立：

- \`v9_nextgen_finalize_kernel(bindings)\` 的单参数 ABI 保留。
- 旧 \`kvip_nextgen_finalize_and_resolve()\` 仍调用旧入口。
- P0-B 不改变旧入口的 \`prefetch_limit == 0\` 约束。

### 2.2 Candidate Kernel

新增文件：

\`csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp\`

入口：

\`v9_nextgen_prefetch_candidate_kernel(prefetch_args, finalize_bindings)\`

Launch geometry：

- AIV-only；
- block 数为 Batch=16；
- 每个 Block 独占一个 Request；
- 每个 Request 顺序处理 4 个 Query，每行 TopK=2048。

候选条件：

\`\`\`cpp
candidate =
    token != UINT32_MAX &&
    token < history &&
    location == UINT32_MAX;
\`\`\`

其中：

- \`token\` 来自 Global TopK；
- \`location\` 来自 Finalize 已写入的 \`ctx->locations\`；
- \`location == UINT32_MAX\` 表示 Finalize 没有解析到可用物理槽；
- 不再复制一套 Hot / Reserved / Tail / Mapping 分类逻辑。

去重与压缩：

1. 每 Request 清零 History Bitmap。
2. Query 按 Q0 → Q3 顺序执行。
3. 每行 2048 个 Token 由 512 个 SIMT 线程处理，每线程读取 4 个 Token。
4. GM Bitmap 用于跨 Query 精确去重。
5. Warp 内计数前缀扫描 + 16 个 Warp 的二级前缀扫描，按 Rank 稳定压缩。
6. 按 \`prefetch_limit\` 截断，最多输出 2048 个 Candidate ID。
7. 达到预算后停止写输出，但仍扫描剩余 Query，继续检查非法 Token；任意 Query 出现非法非 Padding Token，整个 Request 置为 Failed 且 Candidate Count 清零。
8. 成功路径清理 Candidate IDs 和 RequestState 对应 Cache Line。

### 2.3 Invocation Epoch 门控

P0-B 同时验证两个阶段的当前 Invocation 身份，避免把上一次 Graph Replay 的数据误认为本轮结果。

**Global TopK：**

- \`global_stage_status\` 指向 \`StageLaneStatus[64]\`。
- \`global_stage_status_bytes\` 必须等于 \`kStageStatusBytes=4096\`。
- 每个 Request 只检查自己对应的 4 个 Lane。
- 每个 Lane 必须满足：
  - \`expected_epoch == expected_global_epoch\`
  - \`published_epoch == expected_global_epoch\`
  - \`error == 0\`
  - \`code == kStageComplete || code == kStageEmpty\`

**Finalize：**

- \`queryErrors\` 每个 Query 的步长为 32 个 uint32。
- \`[0]\` 是分类错误状态。
- \`[1]\` 保留既有 miss/count 语义。
- \`[2]\` 是 P0-B 新增的 Finalize completion epoch。
- 每 Request 的 4 个 Query 都必须满足 \`[0] == 0\` 且 \`[2] == expected_global_epoch\`。

Host 每次 Invocation 必须使用非零且递增的新 Epoch，并同步写入 Global StageStatus 的 expected_epoch 与 Prefetch Args。Graph Replay 必须让这两处 epoch 更新随每次 replay 生效，不得长期复用固定 Epoch。Host helper 已提供 StageStatus 初始化与 H2D staging。

## 3. ABI 与 Workspace

新增共享头文件：

\`csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h\`

| 结构 | 大小 | 对齐 | 关键内容 |
|---|---:|---:|---|
| \`NextgenPrefetchArgs\` | 128 B | 64 B | Context、Global TopK、Workspace、Streaming Workspace、Finalize bindings、Epoch、History、Budget、Workspace bytes、Global StageStatus 地址及大小 |
| \`PrefetchWorkspaceHeader\` | 128 B | 128 B | Layout 元数据、固定 \`validation_status\` |
| \`PrefetchRequestState\` | 128 B | 128 B | generation、phase、error、candidate_count、prefix scratch / transport union |

Workspace 分区：

\`Header[1] -> RequestState[B] -> Bitmap[B][ceil(History/32)] -> CandidateIds[B][2048]\`

约束：

- P0 固定 `batch=16`、`resident=16384`、`history=32K..512K` 且按 256 Token 对齐、`candidate_capacity=2048`；`prefetch_limit` 为每 Request 的 0..2048 个候选预算。
- 所有分区按 128 B 对齐。
- Device 检查 `header.total_bytes <= args.workspace_bytes` 后才访问变长分区。
- RequestState 的 64 B union 在 P0-B 用作 Prefix Scratch；P0-C 使用 Transport View 前必须重新初始化 Transport 字段。
- Args 的 `flags` 必须包含 `kPrefetchFlagValidateGlobalStatus`；P0-B 不接受未知 flag。
- `global_stage_status` 必须与 Global TopK Stage Bindings[9] 是同一设备地址；`global_topk_ids` 必须与 Global TopK Stage Bindings[7]、Finalize Bindings[9] 是同一设备地址。
- Finalize Bindings 数组长度为 16，Host API 提供 `kvip_nextgen_finalize_binding_count()`。
- Header 的 `validation_status` 只表示 Args / ABI / Layout 校验结果。
- 每个 Request 的最终执行结果以其 `RequestState.phase/error/candidate_count` 为准。

Host ABI 辅助 API 已提供：

- `kvip_nextgen_prefetch_workspace_layout()`：计算 Header 和总 Workspace 字节数；
- `kvip_nextgen_init_stage_status()`：按新 Epoch 初始化 64 条 StageStatus；
- `kvip_nextgen_stage_prefetch_args()`、`kvip_nextgen_stage_prefetch_workspace_header()`、`kvip_nextgen_stage_global_stage_status()`：使用调用方 Buffer，在指定 Stream 上 enqueue H2D，不分配、不隐式同步。

Args / StageStatus 每轮需更新 Epoch；Workspace Header 可在首次运行前复制一次。

原始 Host Layout 测试曾通过，但 ABI 后续增加了 Workspace bytes、Global StageStatus 和校验字段；因此必须重跑当前版本测试，不能沿用旧 PASS。

## 4. 已新增的验证资产

| 文件 | 用途 | 当前证据状态 |
|---|---|---|
| \`tests/operators/lifetch/experiments/nextgen_prefetch_workspace_layout_test.cpp\` | ABI、偏移、Workspace 布局 | 已更新；当前版本待运行 |
| \`tests/operators/lifetch/experiments/nextgen_prefetch_candidate_oracle_test.cpp\` | Cold Candidate、跨 Query 去重、预算截断、Epoch Gate Host Oracle | 已新增；当前版本待运行 |
| \`tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_host_tests.sh\` | 统一编译、运行、SHA256 固化 | 已更新；当前版本待运行 |
| \`tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_device_build.sh\` | Host 测试 + A5 CCE / Host Bridge 编译 + 产物 SHA256 | 已新增；待在 A5 执行 |

Host Oracle 覆盖：

- 全部 TopK 已解析：输出空候选；
- 跨 Query 重复 ID：首次 Query / Rank 保留；
- 已解析槽和 \`-1\` Padding 排除；
- Budget=0 / 1；
- 2048 容量截断；
- 非法 Token；
- Global StageStatus 过期、未完成、错误状态；
- Finalize Epoch 过期；
- 512-thread / 16-warp Prefix Scan 的 Host 等价模型与稳定输出顺序；
- Q0 为空时继续从 Q1/Q2 取候选；Q0 饱和时按确定性 Q0 优先级截断；
- Budget 已满后，Q3 的非法 Token 仍必须令整个 Request 失败。

Host Oracle 额外实现了 512-thread / 16-warp Prefix Scan 的 CPU 等价模型，用于验证线程分组、Warp 前缀和输出 Rank 顺序；但它不执行实际 `asc_shfl_up` / GM atomic / CCE 指令，不能代替设备 Prefix Scan、CCE 编译或 A5 对照。

## 5. 已知风险与待评审项

### 5.1 Query 优先级不是公平分配

当前 Candidate 输出优先级为 Q0→Q3。如果 Q0 单独产生的唯一 Cold Miss 已达到 \`prefetch_limit\`，Q1–Q3 不再获得输出预算；但 Kernel 仍扫描 Q1–Q3，以检查非法 Token。

这是确定性基线，不是 fair-share。进入 P0-C 前，必须验证：

- Q0 单独饱和；
- 四个 Query 均匀 Miss；
- 长短 Query 混合；
- Q0 无 Miss、Q1/Q2/Q3 有 Miss。

若覆盖率损失明显，再单独设计 rank-interleaved / fair-share，不要在当前正确性验证中暗改顺序。

### 5.2 Candidate ID 不携带原始 Query / Rank

Workspace 只保存去重后的 Candidate Token IDs 和 Count。P0-C 若要更新所有命中的 \`ctx->locations\`，需要基于 Candidate Bitmap / Token Mapping 重新定位四行 TopK 中的对应位置，或明确增加 Candidate→Rank 元数据。不得假设 Candidate ID 顺序能直接恢复所有 Query 引用关系。

### 5.3 设备传输尚未实现

以下仍未解决：

- SQ 当前可用 Credit 的权威证明；
- WQE / Remote Low / Remote High / Slot UB 的最终布局；
- provisional Mapping / Journal / Row.pending 发布时序；
- CQ Error 的 Mapping / Journal / locations 回滚；
- \`CompletePrefetch()\` 与 \`flags[7]\` 最终 Fetch 门控的设备实证。

P0-B 不应提前触碰上述状态。

### 5.4 设备编译风险

当前未验证：

- CANN 9.2.1 对 Candidate SIMT Intrinsics 的实际编译；
- \`asc_shfl_up\` / \`__popc\` / \`asc_atomic_or\` / \`asc_stcg\` / \`asc_ldcg\` 的设备端组合；
- \`EVENT_ID0\` 与 \`HardEvent::V_S\` 在该 AIV-only Kernel 中的同步行为；
- KVAF \`CleanCacheLines\` 对非整行输出范围的实际行为；
- Finalize 双入口在同一个 AscendC Library 中的生成与链接。

必须以 A5 CCE 编译和设备日志为准。

## 6. 下一步执行顺序

1. 将工作区更新到本报告对应分支 HEAD。
2. 先运行 \`run_nextgen_prefetch_p0_host_tests.sh\`，确认当前 ABI / Oracle / Epoch Gate / Prefix 模型全部 PASS，并保留 SHA256。
3. 再运行 \`run_nextgen_prefetch_p0_device_build.sh\`，编译 Candidate Kernel、Finalize Kernel 和 \`v9_bridge\`，并固化 .a/.so 产物 SHA256。
4. A5 上用真实 Global StageStatus、Finalize bindings、Context 和 Streaming Workspace 运行 P0-B。
5. 将每个 Request 的 Candidate IDs / Count 拷回 Host，与 Oracle 逐项比较。
6. 覆盖 History=32K/64K/128K/512K、空 Query、跨 Query 重复、Budget 饱和、Epoch 过期和 Graph Replay。
7. 全部通过后再评审 P0-C；在 SQ Credit 与回滚协议未证明前，不接入 WQE。

**当前阶段结论：P0-B 源码和 Host Oracle 已建立；Host 测试待重跑，CCE 编译和 A5 设备验证均未通过 / 未开始。不得宣称 Prefetch 已可用。**
