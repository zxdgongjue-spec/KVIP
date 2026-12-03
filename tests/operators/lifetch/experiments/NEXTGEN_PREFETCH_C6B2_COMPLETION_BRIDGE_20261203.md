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


## 10. R11 Host Guard 修复后完整构建验收（2026-12-03）

### 10.1 验证工作树与代码版本

用户在 A5 环境完成全新工作树验证：

- Worktree：`/tmp/KVIP-prefetch-c6b2-host-guard-20261203`
- Branch：`experiment/nextgen-prefetch-c6b2-host-compile-guard`
- HEAD：`f6a6cb480cc39dc02afd3bf691b40030f92e2078`
- `git diff --check`：PASS（无输出）

本次使用新建 R11 构建目录：

- Build：`/tmp/nextgen-prefetch-c6b2-host-guard-r11/build`
- Configure：`CONFIGURE_RC=0`
- 配置使用既有 R10 初始化缓存文件 `/tmp/nextgen-prefetch-c6b2-device-r10/init-cache.cmake`，但生成目录与构建目录均为全新 R11 路径；CMake 生成规则中的源路径指向本次 Host Guard 工作树。

### 10.2 契约测试

在新工作树实际执行：

- `nextgen_prefetch_service_contract_test.py`：28/28 PASS。
- `nextgen_prefetch_completion_contract_test.py`：16/16 PASS。
- 合计：44/44 PASS。

最终标记：

- `NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS`
- `NEXTGEN_PREFETCH_COMPLETION_CONTRACT_PASS`

### 10.3 Service Kernel 完整构建

执行：

`cmake --build "$R11/build" --target nextgen_prefetch_service_kernel -- -j1`

结果：`SERVICE_BUILD_RC=0`。

实际通过的目标：

- `precompile_obj`
- `preprocess_obj`
- `aiv_obj` / `merge_aiv_obj_text`
- `aic_obj` / `merge_aic_obj_text`
- `nextgen_prefetch_service_kernel_aiv_device`
- `nextgen_prefetch_service_kernel_aic_device`
- `nextgen_prefetch_service_kernel_host_stub_obj`
- `host_bisheng_obj`
- `nextgen_prefetch_service_kernel_host`
- `nextgen_prefetch_service_kernel`

Merge Guard 对 AIV/AIC 对象均输出 `MERGE_GUARD_DEVICE_ELF_PASS`，且 `MERGE_GUARD_REL_COUNT=1`。

最重要的是：原 R10-C 的 Host Bisheng 错误不再出现，`host_bisheng_obj` 与最终 Service Kernel 均成功。

### 10.4 v9_bridge 完整构建

执行：

`cmake --build "$R11/build" --target v9_bridge -- -j1`

结果：`BRIDGE_BUILD_RC=0`。

日志最终目标：

`[100%] Built target v9_bridge`

同时，构建过程重新确认以下 NextGen Kernel 的 Host / Device 子目标成功：

- NextGen Local TopK
- NextGen Global TopK
- NextGen Finalize
- NextGen Prefetch Candidate
- NextGen Prefetch Service

其中 Prefetch Service 再次通过 Host Bisheng、AIC、AIV 及 Merge 子目标。

### 10.5 R11 阶段结论

R10-C 的 Host 编译阻塞已由 Host Guard 修复，并在全新工作树、全新 R11 构建目录中得到完整验证。

当前可以确认：

- Host Guard 修复：构建验证 PASS。
- Service Kernel：完整构建 PASS。
- v9_bridge：完整构建 PASS。
- Service / Completion 静态契约：44/44 PASS。

本节证据只证明 CANN 编译和链接目标成功；用户本次日志尚未展示最终共享库的实际路径、`file/readelf/nm` 检查结果，也没有设备运行时 WQE/CQ 完成证据。因此不得据此宣称 Eager、NoWork、CQ Error、Graph Replay 或生产端到端已经通过。

### 10.6 下一阶段：R11 Artifact Audit → C6B-3 Eager

下一步先做低风险产物审计，再启动设备运行：

1. 定位 R11 输出的 `libv9_bridge.so` 和 Service Kernel 产物。
2. 使用 `file`、`readelf -h`、`nm -D` 检查共享库架构、依赖和公开入口符号；确认 NextGen Pipeline API 与 NextGen Resolver Launch 符号存在。
3. 核对构建产物与当前工作树源码/Commit 对应，记录 SHA256。
4. 产物审计通过后，准备单请求 Eager 正常路径：Finalize/Candidate → Service WQE Submit → Generic Resolver 唯一 CQ Drain → NextGen Completed。
5. 单请求成功后再验证 NoWork；错误注入、B16、多轮 Graph Replay 和并发隔离分阶段执行。

**当前阶段状态：C6B-2 源码、契约、Service Kernel 和 v9_bridge 构建全部 PASS；进入 Artifact Audit / C6B-3 设备运行时验证，尚未生产准入。**


## 11. R11 Artifact Audit（2026-12-03）

### 11.1 源码与产物身份

用户在 A5 上对 R11 产物执行 Artifact Audit：

- Source worktree：`/tmp/KVIP-prefetch-c6b2-host-guard-20261203`
- Source HEAD：`f6a6cb480cc39dc02afd3bf691b40030f92e2078`
- `git status --short`：无输出，工作树干净。
- R11 build：`/tmp/nextgen-prefetch-c6b2-host-guard-r11/build`
- Shared library：`build/libv9_bridge.so`

产物清单中还确认：

- `lib/libnextgen_prefetch_service_kernel.a`
- Service Host Bisheng object
- Service AIC/AIV device object
- Service 自动生成的 Host Stub C++ 文件
- Service Kernel Launch ABI 头文件

### 11.2 ELF 与架构

`file` 输出：

`ELF 64-bit LSB shared object, ARM aarch64, dynamically linked, stripped`

`readelf -h`：

- Class：ELF64
- Data：Little Endian
- Type：DYN（Shared object）
- Machine：AArch64

因此，本次共享库架构与 A5 目标平台一致。

### 11.3 生产入口导出

`nm -D --defined-only | c++filt` 确认三个关键入口存在：

- `aclrtlaunch_v9_streaming_resolve_update_nextgen`
- `kvip_nextgen_prefetch_pipeline_launch`
- `kvip_nextgen_prefetch_service_launch`

共享库 SHA256：

`6285142473e3cf5b60dcbf8bb7a8bfcea07159d2027f5ad7e575351517137313`

### 11.4 Artifact Audit 结论与边界

本轮确认：

- R11 源码工作树干净。
- 最终共享库已生成。
- 共享库为 AArch64 ELF64 DYN。
- Pipeline、Service、NextGen Resolver 三个生产入口均已导出。
- Service 静态库、Host Stub、AIC/AIV 编译对象及生成 ABI 头文件存在。

本轮尚未检查：

- `ldd -r` / 动态依赖闭包与运行时符号重定位。
- 实际进程中的 `dlopen`。
- A5 上对共享库执行完整的 Kernel Launch。
- WQE 提交、CQ Drain、NoWork Completed 和错误路径。

因此，**Artifact Audit PASS 不等于 Device Runtime PASS**。Stripped 共享库的动态符号仍可由 `nm -D` 检查，但这不能代替实际加载与执行。

### 11.5 C6B-3 运行时验证的测试边界

现有 `run_nextgen_prefetch_p0_a5_runtime.sh` / `nextgen_prefetch_p0_device_runtime_test.py` 是 P0-B Candidate + Finalize upstream-gate 测试。其脚本说明明确排除：

- 真实 Score/Local/Global producer chain；
- KVAF WQE submission；
- Streaming Resolver；
- CQ completion。

不得将该 P0 runner 的 PASS 当作 C6B-2 Completion Bridge 的运行时 PASS。

C6B-3 应新增独立的 Completion Bridge runtime test，至少分为两个隔离层次：

**C6B-3A：B16 NoWork Eager**

- 同一 Stream 先准备 epoch-valid Score/Local/Global StageStatus 与空 Global TopK 输入。
- Pipeline API 运行 Finalize → Candidate → Service → NextGen Resolver。
- 让 Service 对 16 个请求均走 NoWork，不创建 WQE、不等待 CQE。
- 检查 16 个请求状态均为当前 generation、Completed、error=0、accepted/submitted/completed 计数均为 0，NoWork flag 正确。
- 检查 Row.pending 为 0，Resolver Row Error 为 0。
- 此用例只验证 NoWork 完整链路，不宣称非空 WQE/CQ 已通过。

**C6B-3B：非空 WQE Eager**

- 使用真实、有效的 KVAF V1 Entity、SQ/CQ、URMA 注册、Output 与 Queue State。
- 先由 Service 提交真实 WQE。
- 必须由原 Generic LI Resolver 的唯一 `CompletePrefetch/DrainQueue` 消费 CQE。
- NextGen 只在 CQ Drain 之后镜像完成状态。
- 检查 submitted_wqes、submitted_batches、completed_batches、SQ Producer、CQ Consumer、Row.pending 和 Queue Last Error 的一致性。
- 不得使用伪造 CQE、伪造 Queue Counter 或第二个 CQ Consumer 来制造 PASS。

完成 C6B-3A 后再推进 C6B-3B；C6B-3B 通过后才进入 CQ Timeout / Queue Error / Poison 注入与 Graph Replay。

**当前阶段状态：C6B-2 构建、v9_bridge 链接、Artifact Audit 均 PASS；C6B-3 设备运行时尚未开始。**


## 12. R11 Artifact Audit 实际执行结果（2026-12-03）

### 12.1 源码身份

用户在 A5 执行 Artifact Audit：

- Worktree：`/tmp/KVIP-prefetch-c6b2-host-guard-20261203`
- HEAD：`f6a6cb480cc39dc02afd3bf691b40030f92e2078`
- `git status --short`：无输出，工作树干净。
- Build：`/tmp/nextgen-prefetch-c6b2-host-guard-r11/build`

### 12.2 最终共享库

定位到：

`/tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so`

`file` 确认：

- ELF 64-bit LSB shared object
- ARM aarch64
- dynamically linked
- stripped

`readelf -h` 确认：

- Class：ELF64
- Data：Little Endian
- Type：DYN（Shared object）
- Machine：AArch64

### 12.3 Service 产物

实际清单包含：

- `build/lib/libnextgen_prefetch_service_kernel.a`
- Service Host Bisheng object
- Service AIC/AIV device object
- `build/include/nextgen_prefetch_service_kernel/aclrtlaunch_v9_nextgen_prefetch_service_kernel.h`
- `build/auto_gen/nextgen_prefetch_service_kernel/auto_gen_nextgen_prefetch_service.cpp`

结合 R11 的 Service Kernel 和 v9_bridge 构建日志，确认 Service 目标已进入最终桥接库构建链。

### 12.4 动态导出符号

`nm -D --defined-only libv9_bridge.so | c++filt` 确认：

- `aclrtlaunch_v9_streaming_resolve_update_nextgen`
- `kvip_nextgen_prefetch_pipeline_launch`
- `kvip_nextgen_prefetch_service_launch`

三个入口均存在。

共享库 SHA256：

`6285142473e3cf5b60dcbf8bb7a8bfcea07159d2027f5ad7e575351517137313`

### 12.5 Artifact Audit 结论

本次 Artifact Audit 实际执行通过：

- 源码工作树干净且 Commit 身份明确。
- `libv9_bridge.so` 已生成，ELF 架构与 A5 AArch64 一致。
- Service 静态库、Host Stub/Host object、AIC/AIV device object 和生成的 Launch ABI 头文件存在。
- Production Pipeline、Service Diagnostic Launch、NextGen Resolver Launch 三个动态符号均已导出。
- 共享库 SHA256 已记录。

仍未验证：

- `ldd -r` 动态依赖闭包与运行时重定位。
- 目标进程对该共享库的实际 `dlopen`。
- Pipeline 在 A5 上的实际 Kernel Launch。
- 非空 WQE 提交、唯一 CQ Drain 和 Completion 发布。
- NoWork、Queue Error、CQ Timeout、Poison 与 Graph Replay 状态隔离。

因此本节只将 **R11 Artifact Audit 标记为 PASS**，不将其等同于 C6B-3 Device Runtime PASS 或生产准入。

### 12.6 下一步：C6B-3 Runtime Harness 开发

当前仓库只有 P0 Candidate/Finalize 设备测试：

- `nextgen_prefetch_p0_device_runtime_test.py`
- `run_nextgen_prefetch_p0_a5_runtime.sh`

该测试明确不覆盖 WQE submission、Streaming Resolver 或 CQ。不得复用其 PASS 作为 Completion Bridge 的运行时证据。

C6B-3 应新增独立的 Completion Bridge runtime harness。开发顺序：

1. 首先审计并实现 B16 NoWork Eager，使用真实 Pipeline API 和真实 Resolver，但不提交 WQE、不等待 CQE。
2. 确认 16 个 RequestState 的 generation、phase、error、NoWork flag 和计数；同时检查 Row.pending 与 Resolver Row Error。
3. NoWork PASS 后，再设计真实 KVAF V1 Entity/SQ/CQ/URMA 的非空 WQE Eager 测试。
4. 非空测试必须由原 Generic LI Resolver 作为唯一 CQ Consumer；禁止测试自行 Drain CQ 或伪造完成计数。
5. 再分别覆盖 Queue Error、CQ Timeout、Queue Poison 和 B16 Graph Replay。

在 NoWork fixture 尚未证明满足 Context/Resolver 的完整 ABI 和内存生命周期前，不得直接调用 Pipeline；先完成 Host-side fixture ABI 审计和设备内存布局检查。

**当前阶段：R11 Artifact Audit PASS；C6B-3 Completion Bridge 运行时 Harness 尚待开发，设备端 WQE/CQ 仍未验证。**


## 13. R11 动态依赖与实际加载审计（2026-12-03）

### 13.1 动态依赖闭包

用户在 A5 执行：

`ldd -r /tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so`

结果：

- `LDD_RC=0`
- 所列依赖均解析到实际路径。
- CANN 9.2.1 的 `libascendcl.so`、`libruntime.so`、`libregister.so`、`libplatform.so`、`libacl_rt.so` 等依赖均成功解析。
- Driver 的 `libascend_hal.so` 成功解析。
- `liburma.so.0` 与 `liburma_common.so.0` 成功解析。
- 输出未出现 `not found` 或 `undefined symbol`。

因此本次动态依赖与重定位检查通过。

### 13.2 目标进程实际加载

用户通过 Python `ctypes.CDLL` 使用：

`os.RTLD_NOW | os.RTLD_LOCAL`

实际加载共享库成功，随后通过 `getattr` 成功取得：

- `kvip_nextgen_prefetch_pipeline_launch`
- `kvip_nextgen_prefetch_service_launch`
- `aclrtlaunch_v9_streaming_resolve_update_nextgen`

输出：

`NEXTGEN_DLOPEN_PASS`

`DLOPEN_RC=0`

这证明目标进程可以在当前 A5/CANN 9.2.1 环境中加载该共享库，并完成这三个动态符号的立即解析。它仍不证明这些入口已经执行或设备 Kernel 已成功运行。

### 13.3 产物身份复核

本次加载审计后的 SHA256：

`6285142473e3cf5b60dcbf8bb7a8bfcea07159d2027f5ad7e575351517137313`

与 R11 Artifact Audit 记录一致，未发现共享库产物漂移。

### 13.4 R11 最终审计结论

R11 的以下检查均已通过：

1. 源码工作树干净，Commit 身份明确。
2. AArch64 ELF64 共享库生成成功。
3. Service Kernel Host/AIC/AIV 产物进入最终桥接库构建链。
4. Pipeline、Service、NextGen Resolver 三个入口均动态导出。
5. `ldd -r` 动态依赖和重定位检查通过。
6. A5 进程以 `RTLD_NOW` 实际加载成功，并能取得三个入口符号。
7. SHA256 与 Artifact Audit 一致。

**R11 Artifact + Dynamic Load Audit：PASS。**

本结论不包含 Kernel Launch、设备执行、WQE Submit、CQ Drain、NoWork Completed 或 Graph Replay。

### 13.5 C6B-3A NoWork Eager 的 Host/Device ABI 审计约束

对当前生产 Pipeline 与 Generic Resolver 源码的复核发现：C6B-3A 不能沿用 P0 Candidate Runtime 的轻量 Context fixture，也不能仅分配 Prefetch ABI 的几个缓冲区后直接调用 Pipeline。

**A. Pipeline 的调用前提**

`kvip_nextgen_prefetch_pipeline_launch` 是异步 Host 编排入口，不执行隐藏同步。调用前，Score、Local TopK、Global TopK 必须已经在同一 Stream 入队；Pipeline 随后依次入队：

1. NextGen Finalize Prefetch；
2. Candidate；
3. Prefetch Service；
4. NextGen Generic LI Resolver。

Pipeline 要求 B16、NextGen 合法 RuntimeShape、workers ∈ {1,2,4}，且 shape / bindings / device Prefetch Args / streaming workspace 的 ABI、地址和字段必须一致。测试必须显式同步并读取设备状态，不能把 Host launch 返回 0 当作运行成功。

**B. Resolver 是完整 Generic LI 执行体**

`RunStreamingResolveUpdate` 并非仅执行 Completion Bridge。对每个 B16 请求，它还执行：

- Producer + FinalizeStreaming；
- Consumer；
- OutputWorker；
- 由额外 AIV block 执行的四组 FetchQueryGroup（每组按 workers 分 lane）。

因此，Resolver 需要完整的 `rotating::Context`、`pipeline_ab::Args`、BatchFlag、Row、FinalPost、Event、Mapping、Locations、Selected、Owners、KVAF Args、Queue State、Core Status，以及 Output/Fetch 所依赖的工作区。具体指针必须按实际启用的编译配置和分支逐项确认，不能把一个大块 dummy allocation 的基地址填入所有字段来冒充有效 ABI。

**C. NoWork 仍然需要合法的 Generic Resolver Queue State**

Service 的 `candidate_count == 0` 分支会调用 `PublishNoWork` 并提前返回，不提交 WQE，也不验证该请求的 KVAF Entity/Queue。

但随后 Resolver 的 `CompletePrefetch` 仍会：

- 从 `ctx->args + b*2` 读取 KVAF 参数；
- 获取并清理 Queue State；
- 读取 SQ Producer / CQ Consumer；
- 将结果写入 Core Status；
- 初始化 spare Core Status。

当 `row->pending == 0` 时，`DrainQueue` 不读取 CQE；但 Queue State 和 Core Status 指针仍必须有效。不能因为这是 NoWork case 就把 `ctx->args`、`queue_state` 或 `core_status` 置空。

此外，四组 FetchQueryGroup 也可能使用其各自的 KVAF Queue/Entity 视图。测试必须证明它们没有产生意外的非空请求；否则这个测试就不再是“无 WQE”的 NoWork 用例。

**D. 推荐的 NoWork 输入**

Candidate 现有设备测试已覆盖 `all_resolved` 与 `budget_zero` 两类零候选情形。C6B-3A 至少应分别保留：

- all-resolved：真实有效 TopK/可见长度/上游 StageStatus，Candidate 输出 16 个零候选 RequestState；
- budget-zero：相同的有效上游链路，将 Prefetch Limit 设为 0，并确保 `Args.prefetchCount`、`Context.prefetchLimit` 与 `NextgenPrefetchArgs.prefetch_limit` 三处一致。

两者都必须让 Service 真正执行 NoWork 分支，并由同一个 Resolver 完成状态发布。测试需要同时验证所有 16 个请求的 generation、phase、error、NoWork flag、accepted/submitted/completed 计数，以及 Row.pending、Row.error、Queue State 和 Core Status。

**E. 开发前置门槛**

在写入并运行 C6B-3A Device Harness 前，先完成一个独立的 Resolver Fixture ABI Manifest，逐项记录：

- 每个 Host ctypes/C++ 结构的 sizeof、alignof、offsetof；
- 每个 Context / Streaming Args 指针的生产来源、shape、字节数、对齐和生命周期；
- B16 每个请求的两个 Prefetch Queue Views；
- 四组 FetchQueryGroup 使用的 Queue Views；
- 每个 Queue 对应的 Entity、SQ/CQ、Doorbell 和 Core Status；
- Flags、Rows、FinalPost、Events、Mapping、Locations、Selected、Owners、Output/Fetch scratch；
- 每个字段由哪个 Kernel/Block 写入、哪个 Kernel/Block 读取，以及同 Stream 顺序或设备同步依据。

只有 ABI Manifest 和 Host fixture preflight 通过，才允许启动真实 Pipeline。首轮应使用隔离 NPU、超时保护和完整证据目录；不允许自动重置设备、清理未知 URMA 资源或重启现有服务。

**阶段状态更新：R11 Artifact + Dynamic Load Audit PASS；C6B-3A Resolver Fixture ABI Manifest 尚待完成，尚未启动 Pipeline Device Runtime。**


## 14. C6B-3A ABI Manifest and whole-Resolver NoWork correction (2026-12-03)

### 14.1 New isolated audit branch

The previous working branch reference was no longer present in the repository branch list. To preserve the last known audit commit and continue without touching production source, a new branch was created from the C6B-3A ABI probe commit:

- Branch: `experiment/nextgen-prefetch-c6b3a-abi-preflight`
- ABI probe commit: `f193d74abc339ce22f4f38302ee249ff925e1116`
- Current branch contains only test/audit tooling and documentation additions; no production kernel or Host launch source is modified.

### 14.2 Whole-Resolver NoWork semantic correction

Source review of `streaming.cpp`, `staged_fetch_worker.h` and `nextgen_prefetch_service.cpp` confirms:

- Service `candidate_count == 0` takes `PublishNoWork()` and submits no NextGen Prefetch WQE.
- The Generic LI Resolver still executes four `FetchQueryGroup` workers.
- A Q worker calls KVAF BatchGet when its derived request size is nonzero.
- Therefore `prefetch_limit=0` alone does not establish a whole-Pipeline NoWork case.

C6B-3A must prove all B16 x Q4 FinalPost counts are zero and all FetchQueryGroup lanes take the zero-size path. All-resolved is the preferred input. Budget-zero is acceptable only if the generic Q fetch work is independently proven empty.

### 14.3 Host-only ABI probe added

Added:

- `tests/operators/lifetch/experiments/nextgen_prefetch_resolver_abi_probe.cpp`
- `tests/operators/lifetch/experiments/run_nextgen_prefetch_resolver_abi_preflight.sh`
- `tests/operators/lifetch/experiments/NEXTGEN_PREFETCH_C6B3A_RESOLVER_FIXTURE_ABI_MANIFEST_20261203.md`

The runner reads `CMAKE_HOME_DIRECTORY` and `KVAF_INCLUDE` from the exact R11 build's `CMakeCache.txt`, then compiles a Host-only C++ probe against the matching KVIP and KVAF headers. It prints structure sizes, alignments, field offsets, B16 queue-view counts and Prefetch workspace layouts.

It performs no NPU allocation, URMA operation, kernel launch or device synchronization.

### 14.4 Queue-view and completion ABI

For B16, `ctx->args` requires `2*B + 8*workers` KVAF argument views:

| workers | total views | bytes at 112 B/view |
|---:|---:|---:|
| 1 | 40 | 4480 |
| 2 | 48 | 5376 |
| 4 | 64 | 7168 |

`CompletePrefetch` reads each request's primary queue and writes its primary CoreStatus plus the odd spare CoreStatus. `FinalizeStreaming` also reads the Q3 worker QueueState and writes `ctx->finalStatus`. These objects must be valid even when `row->pending == 0`.

### 14.5 Current stage

- R11 Artifact + Dynamic Load Audit: PASS.
- C6B-3A source ABI audit: documented.
- Host ABI probe: added, not yet executed on A5.
- Full Host Fixture Allocation Manifest: pending actual ABI probe output and selected H/workers.
- C6B-3A All-resolved Eager: not started.
- C6B-3B non-empty WQE/CQ: not started.

**Next action:** run the Host ABI preflight script against the exact R11 `libv9_bridge.so` and return `abi-layout.txt`, `compile.log`, and `source-identity.txt`.


### 14.6 ABI preflight runner hardening

The runner was hardened after review:

- It compares the R11 build's production ABI/Resolver source files with the new audit worktree before compiling, preventing a mixed-source probe.
- It reads the exact `KVAF_INCLUDE` from the R11 `CMakeCache.txt`.
- The C++ probe has compile-time assertions for the KVIP and KVAF record sizes, including the 192-byte Direct URMA Entity.
- It reports B16 KVAF view counts and Prefetch workspace layouts for H=32K, 64K, 128K, 256K and 512K.
- It is Host-only and does not allocate or access an NPU.

Latest continuation branch HEAD:

`4dd547537d1d7c8a48c19d05cb42a868c61af82d`

Run from the new branch checkout:

```bash
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_resolver_abi_preflight.sh \
  /tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so \
  /tmp/nextgen-prefetch-c6b2-r12-abi-manifest
```

The runner stops if the build source differs from the checked-out audit source. If that happens, do not bypass the guard; reconcile the source/build identity first.


### 14.7 First A5 Host ABI probe result and correction (2026-12-03)

The first A5 run reached the C++ compile stage after all of the following passed:

- Clone and exact audit HEAD check.
- R11 KVIP production-source byte comparisons.
- KVIP build and probe worktree `diff --check`.
- Exact CMakeCache extraction of `KVAF_INCLUDE`.

The compiler then rejected `registered_base` in the probe's `KvafBatchGetDirectUrmaEntity` field list. This was a test-probe assumption error, not a production source or runtime failure.

The exact AIV BatchGet header from the R11 build's KVAF commit `1c1310387ebfb6776a07316874e924265b209ada` declares:

```cpp
uint32_t jfc_id;
uint32_t cq_depth;
uint32_t cqe_size;
uint32_t reserved0;
uint64_t reserved[7];
```

The Entity has no `registered_base` member. The probe was corrected to print `reserved` (the start of the seven-element array) and retain the 192-byte compile-time size assertion. No production code or KVAF header was changed.

The runner was also hardened to:
- resolve the exact `batch_get_abi.h` path from the R11 build's `KVAF_INCLUDE`;
- require that header to be tracked by the KVAF Git worktree;
- compare the actual header bytes with `HEAD:<relative-path>`;
- record the header path, Git commit and SHA-256.

The initial failing output directory must be preserved as evidence; do not delete or overwrite it. Re-run with a new output directory.

Next run:

```bash
WT=/tmp/KVIP-prefetch-c6b3a-abi-preflight
bash "$WT/tests/operators/lifetch/experiments/run_nextgen_prefetch_resolver_abi_preflight.sh" \
  /tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so \
  /tmp/nextgen-prefetch-c6b2-r12-abi-manifest-r2
```

Expected to proceed beyond the previous missing-member error. This is a new attempt; Host ABI PASS is not yet established.


### 14.8 C6B-3A Host ABI Preflight PASS (2026-12-03)

The corrected A5 Host ABI probe completed successfully against the R11 artifact.

- R11 source commit: `f6a6cb480cc39dc02afd3bf691b40030f92e2078`
- R11 library SHA256: `6285142473e3cf5b60dcbf8bb7a8bfcea07159d2027f5ad7e575351517137313`
- Probe commit: `7a3a5fc5e084198fa2d23d257fbe94fdf331e05b`
- KVAF commit: `1c1310387ebfb6776a07316874e924265b209ada`
- KVAF ABI header SHA256: `3db6b0cf8edd7b3116093e11ef6a4489b8b818cb64ad090812feb9f7ef12a077`
- Output: `/tmp/nextgen-prefetch-c6b2-r12-abi-manifest-r2`

Markers:
- `ABI_PROBE_COMPILE_PASS`
- `ABI_HOST_PROBE_PASS`
- `NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS`
- Five evidence files passed `sha256sum -c`.
- `NO_DEVICE_ACTION=1`.

The probe confirmed all KVIP Resolver, NextGen Prefetch and KVAF ABI record sizes/alignments, all reported field offsets, B16 queue-view counts for workers 1/2/4, and Prefetch Workspace layouts for H=32K/64K/128K/256K/512K.

This closes **C6B-3A.1 Host ABI Preflight**. It does not close C6B-3A Host Fixture Allocation Preflight, All-resolved Eager, or any device runtime gate.

Next work is to derive and verify every Resolver pointer's backing allocation, size, alignment, initialization and lifetime from the R11 source ABI. In particular, do not infer whole-Resolver NoWork from Service candidate_count alone: the fixture must independently verify B16 x Q4 FinalPost counts and zero-size FetchQueryGroup paths. Do not start Pipeline launch until that Host Fixture Allocation Manifest and pointer preflight are complete.


### 14.9 Full Resolver NoWork fixture source-audit correction

Before building the next fixture, the source audit found two constraints that must be carried into implementation:

1. `nextgen_prefetch_service.cpp::ValidateServiceArgs` requires non-null `ctx->reservedHot`; `streaming.cpp::Producer` also uses its non-nullness to select `streamQueries`. Do not null this pointer to force a simpler Resolver path. Allocate `B * resident` int32 values and initialize them to -1. Initialize `hotValid` to 1 for the all-resident case.
2. The P0 Candidate-only `all_resolved` scenario manually injects Locations for TopK IDs above the resident window. The full Pipeline runs `FinalizeExternalTopK` first and recomputes Locations from Global TopK plus Context residency. Do not reuse that synthetic Location image. Use TopK IDs inside [0, resident), e.g. `q*2048+rank`, with visible length=history and all corresponding hot-valid slots set.

For the first full-pipeline case use B16, H=131072, resident=16384, tokenBytes=656, finalWorkers=4, Resolver workers=4, prefetch_limit=2048. This yields 64 Resolver blocks and 64 NextGen queue views. Keep `NextgenPrefetchArgs.prefetch_limit`, `Context.prefetchLimit`, and the low 16 bits of `StreamingArgs.prefetchCount` equal; encode the worker count in bits 16..23.

Service's `candidate_count==0` branch publishes NoWork before non-empty Entity/SQ/CQ/doorbell validation. Resolver still accesses QueueState and primary/spare CoreStatus; with `row.pending==0`, `DrainQueue` returns before dereferencing Entity. The first All-resolved test therefore proves NoWork orchestration and zero WQE submission, not live URMA validity or non-empty transport.

The immediate next gate is a device-allocation-only fixture preflight. It must record each required pointer, capacity, alignment, owner, initialization pattern and alias relationship. It must not launch Finalize, Candidate, Service, Resolver or any other kernel. Only after that preflight passes should the full All-resolved Eager test be implemented.
