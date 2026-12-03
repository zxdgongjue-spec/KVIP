# NextGen Prefetch C6B-2 Completion Bridge 阶段交接

日期：2026-12-03

## 1. 阶段结论

C6B-2 已在独立 Git 分支提交，目标是把 NextGen Prefetch Service 的 WQE 提交结果，与 Generic LI Resolver 的 CQ 完成结果建立状态闭环。

本阶段采用的关键约束：

- 复用 KVAF Generic LI 的 WQE / SQ / CQ / Resolver 协议，不重写 URMA、WQE 或 CQ。
- Generic LI 的 \`CompletePrefetch()\` / \`DrainQueue()\` 仍是唯一 CQ Consumer。
- NextGen Completion Bridge 只在原 Resolver 完成 CQ Drain 后读取队列状态，并发布 NextGen RequestState。
- Host 通过一个生产入口按同一 Stream 顺序提交 Finalize、Candidate、Service、Resolver。
- 不在 Host API 内执行隐式 Stream/Device Synchronize。

当前状态：源码已提交；静态源码契约检查通过；A5 本机工作树已有一次 \`v9_bridge\` CANN 构建成功记录；本分支尚需在新工作树重新构建并完成真实设备运行时验证。当前不应标记为生产准入。

## 2. Git 提交

仓库：\`zxdgongjue-spec/KVIP\`

分支：

\`experiment/nextgen-prefetch-c6b2-completion-bridge\`

基线：

\`356c73ffe91b26f59147f76167699aeb3bea4de3\`

提交顺序：

1. \`e5155964c5018eb4b45ed5491809546721120205\`
   - \`fix(prefetch): finalize KVAF V1 Service and host launch\`
   - 完成 KVAF V1 Service 地址/ABI 校验及 Host Service Launch。
2. \`9eaeaff661c7ea4b6658cd37b892d6181f87092d\`
   - \`feat(prefetch): bridge Generic LI CQ completion into NextGen state\`
   - 增加 Completed 终态、Resolver Completion Bridge、统一 Host Pipeline API 和契约测试。

## 3. 代码变更范围

### 3.1 C6B-1 Service V1 适配

文件：

- \`op_kernel/nextgen_prefetch_service.cpp\`
- \`op_host/nextgen_launch.cpp\`
- \`tests/operators/lifetch/experiments/nextgen_prefetch_service_contract_test.py\`

主要变化：

- 使用 KVAF V1 头文件定义的 Entity Magic、Version、WQE Bytes、SQ Depth 和 CQE Probe 常量。
- 删除 V1 Entity 中不存在的 \`registered_base\` 依赖。
- 检查 Remote DDR 地址区间加法溢出。
- 检查 Token Address Table 的 owner 偏移、地址加法及完整表区间。
- 检查 Output Buffer 的 stride 乘法及 output base + required bytes 溢出。
- 统一使用当前 CANN 的 \`ReadGmBypassDCache\` API；只在只读 Workspace 状态字段的 API 边界做 const cast。
- 保持 CandidateIds 传入完整 B16 矩阵基址；\`jobsStride\` 仍以 uint32 元素计数。
- Service 不直接修改 \`Row.pending\`；该计数仍由 BatchBuild 管理。
- 新增固定 16 Block 的 Host Service Launch，使用生成的 CANN ABI 声明，不做同步。

### 3.2 C6B-2 Completion Bridge

文件：

- \`include/nextgen_prefetch_abi.h\`
- \`include/api.h\`
- \`op_kernel/streaming.cpp\`
- \`op_host/nextgen_launch.cpp\`
- \`tests/operators/lifetch/experiments/nextgen_prefetch_completion_contract_test.py\`

ABI 新增：

- \`kPrefetchPhaseCompleted\`
- \`kPrefetchTransportFlagNoWork\`
- Descriptor / State / Queue Completion Error bits

新增 Resolver 辅助逻辑：

- \`FailNextgenPrefetchCompletion()\`
- \`PublishNextgenPrefetchCompletion()\`
- \`RunStreamingResolveUpdate()\`
- \`v9_streaming_resolve_update_nextgen()\`

原有 \`v9_streaming_resolve_update()\` 仍保留，并调用同一 Resolver 主体，传入空 Prefetch Args。NextGen 新入口只多传一个 Prefetch Args 指针。

## 4. Host 生产调用顺序

调用方必须已经在同一个 Stream 上完成 Score、Local TopK、Global TopK 的入队。

新增统一入口：

\`kvip_nextgen_prefetch_pipeline_launch()\`

其调用顺序：

1. \`kvip_nextgen_finalize_and_build_prefetch_candidates()\`
2. \`kvip_nextgen_prefetch_service_launch()\`
3. \`aclrtlaunch_v9_streaming_resolve_update_nextgen()\`

约束：

- 当前固定 Batch=16。
- Workers 仅接受 1、2、4。
- \`upstream_validated\` 必须为 1。
- Host 校验必要指针、对齐和 Resolver Grid 预算。
- 所有 Kernel 在同一 Stream 顺序入队。
- 不做隐式同步。

\`kvip_nextgen_prefetch_service_launch()\` 作为低层诊断入口保留；生产调用优先使用统一 Pipeline API。

## 5. Completion 状态闭环

### 5.1 正常提交路径

Service 在提交后记录：

- \`accepted_count\`
- \`submitted_wqes\`
- \`submitted_batches\`
- \`sq_head_begin / sq_head_end\`
- \`cq_consumer_begin / cq_consumer_end\`
- \`phase = Submitted\`

当前 Service 每个请求通过一次 \`SubmitBatchedJobs()\` 提交一个 CQ Batch，因此当前 ABI 约定 \`submitted_batches = 1\`。一个 Batch 可以包含多个 WQE，不能将 WQE 数量误当作 CQ Batch 数量。

### 5.2 Resolver 完成路径

原 Resolver 先执行：

\`CompletePrefetch(ctx, b, true, ...)\`

其中 Generic LI 的 \`DrainQueue()\` 消费 CQE、推进 CQ Consumer，并更新原有 Row/Queue 状态。

只有在该调用之后，NextGen 才执行：

\`PublishNextgenPrefetchCompletion()\`

成功条件包括：

- Generation 与 \`expected_global_epoch\` 一致。
- Service 状态为 Submitted，且无已有错误。
- \`submitted_wqes == accepted_count\`。
- SQ Producer 最终位置与 Service 记录的 SQ End 一致。
- CQ Consumer 增量等于 \`submitted_batches\`。
- Resolver 完成后 \`Row.pending == 0\`。
- Row Error 和 KVAF Queue Last Error 均为 0。

全部满足后，才设置：

- \`completed_batches = submitted_batches\`
- \`phase = Completed\`

Bridge 不调用 \`DrainQueue()\`，不读取 CQE，也不推进 CQ Consumer。

### 5.3 NoWork 路径

NoWork 不应等待不存在的 CQE。

只有当 accepted、submitted WQE、submitted Batch、Row.pending 均为 0 且没有错误时，直接发布：

- \`completed_batches = 0\`
- \`phase = Completed\`

### 5.4 失败路径

Descriptor、Generation、State、Queue 或 Row 状态校验失败时：

- 设置 Completion Error。
- 将错误传播到 Resolver Row，阻止后续路径误报成功。
- 可安全定位 State 时将其置为 Failed；Generation 不匹配时不覆盖可能属于新一轮调用的 State。

部分 WQE 提交失败、CQ Timeout 和 Queue Poison 的具体运行时行为仍须通过设备测试确认。

## 6. 本轮验证证据

### 6.1 用户提供的 A5 构建日志

原工作树执行：

\`cmake --build "$BUILD" --target v9_bridge -- -j1\`

日志结果：

- \`BUILD_RC=0\`
- \`Built target nextgen_prefetch_service_kernel\`
- \`Built target v9_bridge\`
- \`libv9_bridge.so\` 已生成
- 导出符号包含：
  - \`kvip_nextgen_prefetch_pipeline_launch\`
  - \`aclrtlaunch_v9_streaming_resolve_update_nextgen\`

该构建来自用户原工作树，不能替代新分支拉取后的重新构建。

### 6.2 契约检查

远端提交源码逐项检查：

- Service / Host 契约：28 项条件通过。
- Completion Bridge 契约：16 项条件通过。
- 合计：44/44。

先前 Completion Contract 的失败原因是测试依赖源码注释中的精确字符串：

\`Row.pending is intentionally not written here\`

而不是发现了 \`Row.pending\` 的赋值行为。新测试改为语义断言：Service 中不存在 \`row->pending =\`，且提交路径使用 \`SubmitBatchedJobs()\`。不为通过测试而修改正确的 Service 数据所有权。

注意：44/44 是本次对远端源码执行的静态条件核对；A5 上仍需实际运行两个 Python 契约测试脚本。

### 6.3 未完成验证

尚未完成：

- 新分支新工作树下的 CANN 完整构建。
- A5 设备端正常 CQ 完成。
- NoWork 设备端终态。
- CQ Timeout / Queue Error / Poison 错误传播。
- Graph Replay Workspace 重用与 Epoch 防串轮。
- 多请求并发时 RequestState 隔离。
- 端到端 Prefetch 与后续 Score 的真实重叠时间。

## 7. 下一阶段 C6B-3 / C6B-4

建议按以下顺序继续：

1. 从本分支创建全新工作树，运行 Service 与 Completion 两个契约测试。
2. 使用新工作树重新配置 R9 overlay，完整构建 \`v9_bridge\`；不要复用 CMakeCache 指向旧工作树的构建目录。
3. 先做单请求、单 Batch 的 Eager 正常完成验证。
4. 验证 NoWork 不等待 CQ，且状态为 Completed、completed_batches=0。
5. 注入 CQ Timeout / Queue Error，确认不会误报 Completed。
6. 做 B16 Graph Replay 连续多轮，验证 Epoch、Workspace 和 Queue 状态不串轮。
7. 最后再接入完整生产调用链并测量端到端耗时。

生产准入前必须确认：唯一 CQ Consumer、Completion 状态闭环、错误传播、Graph Replay 重用和多请求隔离全部通过设备验证。

---


## 8. A5 新工作树静态验收结果（2026-12-03）

用户已在 A5 环境从远端拉取本分支，并创建独立验证工作树：

- Worktree：\`/tmp/KVIP-prefetch-c6b2-verify-20261203\`
- HEAD：\`dd8c7c0291c7b60b69540656802253fa5659052b\`
- 工作区：detached HEAD
- \`git diff --check\`：PASS

实际执行两个契约测试：

- \`nextgen_prefetch_service_contract_test.py\`：28/28 PASS
- \`nextgen_prefetch_completion_contract_test.py\`：16/16 PASS
- 合计：44/44 PASS

两个测试均输出各自的终态标记：

- \`NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS\`
- \`NEXTGEN_PREFETCH_COMPLETION_CONTRACT_PASS\`

这次结果是用户在 A5 新工作树中实际运行的测试结果，不再只是远端源码的静态条件核对。

### 8.1 CQ Batch 计数的补充源码审计

复核 \`op_kernel/prefetch.h\` 中的 \`SubmitBatchedJobs()\` 和 \`BatchBuild()\`：

1. \`SubmitBatchedJobs()\` 按 \`rt_postBank\` 分片构建并写入 SQ。
2. 所有分片完成后，统一更新 Queue Producer。
3. 随后对该请求发布一次 Doorbell。
4. \`BatchBuild()\` 仅在最后一个 WQE 分片完成时，将该请求的 \`Row.pending\` 增加一次。

因此，在当前 Service 每个请求只调用一次 \`SubmitBatchedJobs()\` 的实现下：

- \`submitted_wqes = accepted\` 表示本次请求提交的 WQE 数。
- \`submitted_batches = 1\` 表示本次请求产生的一个待完成 CQ Batch。
- Generic Resolver 按 \`Row.pending\` 消费该 CQ Batch。

该计数关系与现有 Generic LI 提交协议一致。该结论是源码调用路径审计结果，仍需设备运行时验证 CQ 实际完成行为。

### 8.2 当前验证边界更新

已经完成：

- 新分支拉取与 HEAD 核对。
- Service / Completion 两套 A5 静态契约测试。
- CQ Batch 计数关系的源码审计。

仍未完成：

- 新工作树的 R9 overlay 完整构建。
- Eager 正常 WQE / CQ 运行时验证。
- NoWork、CQ Timeout、Queue Error 的设备端验证。
- B16 Graph Replay 连续多轮状态隔离验证。

当前阶段状态：**C6B-2 静态验收 PASS，进入 C6B-3 构建与设备验证准备；尚未生产准入。**


## 9. R10-C Host Bisheng 编译阻塞与修复（2026-12-03）

### 9.1 新工作树验证结果

用户在 C6B-2 新工作树执行 R10 验证：

- Source worktree：`/tmp/KVIP-prefetch-c6b2-verify-20261203`
- 原验证 Commit：`527c81700280ab1753e51a4334dfb7517d612a4c`
- R10 build：`/tmp/nextgen-prefetch-c6b2-device-r10/build`

结果：

- Host Precompile：PASS
- Device Preprocess：PASS
- AIV Device Compile / Merge：PASS
- AIC Device Compile / Merge：PASS
- 完整 `nextgen_prefetch_service_kernel`：FAIL
- 静态库未生成

失败位于 `host_bisheng_obj` 编译 `op_kernel/nextgen_prefetch_service.cpp`：

- `pipeline_types.h`：`KVIP_OUTPUT_WORKER` 未定义。
- `rank_threshold.h`：`AscendC::MicroAPI` / `RegTensor` 类型解析失败。

这不是 AIC/AIV 设备编译失败；两条设备编译和 Merge 路径已经通过。

### 9.2 根因判断

`nextgen_prefetch_service.cpp` 原先把以下设备侧头文件放在 `#if defined(__CCE_AICORE__)` 之前：

- `pipeline_types.h`
- `prefetch.h`
- 以及 Context、KVAF、SIMT、Prefetch ABI 等设备实现依赖。

因此 Host Bisheng 子构建也会解析设备侧头文件。其编译上下文没有设备编译所需的宏和 MicroAPI 类型，产生上述错误。

此判断与失败头文件、缺失宏和类型错误吻合。修复采用编译边界隔离，而不是给 Host 编译强行补设备宏或伪造 MicroAPI 类型。

### 9.3 修复提交

修复分支：

`experiment/nextgen-prefetch-c6b2-host-compile-guard`

基线：

`527c81700280ab1753e51a4334dfb7517d612a4c`

提交：

1. `1271edaeadc8cceeb81dbcf6638f297d6327dee1`
   - `fix(prefetch): guard device-only service headers from host compile`
2. `725f3ad5116ff6a51131e0ab12ae749ef8fb74fe`
   - `test(prefetch): enforce host-safe service include boundary`

代码修改：

- 保留 `kernel_operator.h` 在 AICORE guard 外，使 Host Stub 仍能识别导出的 Kernel 入口声明。
- 将 `context.h`、`pipeline_types.h`、Prefetch ABI、KVAF、SIMT 和 `prefetch.h` 等头文件移入 `#if defined(__CCE_AICORE__)`。
- 设备编译仍在同一 Guard 内看到完整头文件和 Kernel 实现。
- Host Bisheng 不再解析设备专属的 `pipeline_types.h` 和 MicroAPI Rank Threshold 实现。

新增 Service 源码契约，检查：

- `kernel_operator.h` 保持在 Guard 外。
- 设备实现头文件全部位于 AICORE Guard 内。
- 导出的 Kernel 入口声明仍位于设备实现 Guard 之后。

### 9.4 尚未验证与下一步

本修复目前已提交 GitHub，但尚未在 A5 上重新编译，不能标记为构建修复 PASS。

下一步必须从修复分支创建全新工作树和全新构建目录，重新执行：

1. Service / Completion 两个 Python 契约测试。
2. Host Precompile。
3. AIC/AIV Preprocess。
4. 完整 `nextgen_prefetch_service_kernel` 构建。
5. `v9_bridge` 构建及导出符号检查。

不得复用旧 R10 构建目录：其 CMake 生成规则仍指向原工作树 `/tmp/KVIP-prefetch-c6b2-verify-20261203`，无法作为新修复工作树的独立构建证据。

验收重点：Host Bisheng 编译不再出现 `KVIP_OUTPUT_WORKER`、`MicroAPI`、`RegTensor` 错误；AIC/AIV 原有编译及 Merge 路径继续通过。
