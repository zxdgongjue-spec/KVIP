# LIFetchV2 Prefetch on main-nextgen：P1 集成记录

- 日期：2026-12-05
- 目标集成分支：`main-nextgen`
- 当前研发分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 集成基线：`main-nextgen @ e04e0e322b9f27af110ddbb590acca60ed2b7e30`
- Prefetch 源分支：`experiment/lifetchv2-prefetch-dualpath-p0`
- 源分支快照：`ac4e494b5e30bf83ddda3d6bd7a0b51c30161189`
- 本文档性质：集成分支 P1 记录；不代表 Prefetch 生产功能已经完成或获准合入。

## 1. 本轮执行结论

已从 Prefetch 独立分支把 P0 ABI Contract、P1 Queue Cursor 和对应 Host Tests 移植到以 `main-nextgen` 为基线的新集成分支。

**移植时没有直接复制 Prefetch 源分支的整个 `post_group.h`。** 源分支与 `main-nextgen` 的该文件存在关键功能差异：源分支仍使用旧的 `ScoreRow / OrderScoreRows / ScoreBoundary`，而 `main-nextgen` 已经使用 `WeightedScoreRow / OrderWeightedScoreRows / WeightedScoreBoundary`。整文件覆盖会意外回退 NextGen Weighted Score 调度。

本轮只将 Queue Cursor 变量和状态转移替换移植到 `main-nextgen` 版本，并保留 Weighted Score 调度逻辑。

## 2. 分支关系与集成风险

- `main` 是上游同步基线，不是 NextGen / Prefetch 的最终集成目标。
- `main-nextgen` 当前包含 NextGen Weighted Score 调度迁移，合并基线为 `e04e0e322b9f27af110ddbb590acca60ed2b7e30`。
- Prefetch 源分支从 main 基线分叉；相对 main-nextgen 已发生分叉，不能直接把该分支整支合并。
- 当前集成分支从 main-nextgen 创建，按文件/逻辑选择性移植 P0/P1 变更。

### 2.1 必须保留的 NextGen 代码

`post_group.h` 必须保留：

- `WeightedScoreRow ordered[kMaxBatch]`
- `OrderWeightedScoreRows(...)`
- `WeightedScoreBoundary(...)`
- `activeQ` 与实际 Query 数量参与的工作量计算
- NextGen Post 端按同一 Weighted Score 排序和边界消费 Score Ready 的逻辑

本轮移植后已对文件内容做静态检查，要求上述符号存在，且不允许出现旧的 `OrderScoreRows` 调度调用。

## 3. 本轮移植的代码

### 3.1 新增 ABI Contract

`csrc/operators/lifetchv2/include/prefetch_contract.h`

定义独立的：

- `PrefetchWorkItem`
- `PrefetchProgressRecord`
- `PrefetchSlotRecord`
- `PrefetchQueueLedgerRecord`
- `PrefetchBindingsExt`

该 ABI 仍然独立于 Legacy `ScoreBindings`，不在本轮追加或重排旧结构字段。

### 3.2 新增 Queue Cursor

`csrc/operators/lifetchv2/op_kernel/urma/queue_ledger.h`

`lifetchv2_queue_detail::QueueLedgerCursor` 负责：

- 单调 SQ Producer Cursor：`nextSq`
- 已 Retire SQ Cursor：`retiredSq`
- 两批在途完成边界：`completionSqEnd[2]`
- 在途批次数和最老批次索引
- `OutstandingSq()`
- `ShouldStage()`
- `RetireOldest()`
- `CommitBatch()`

Cursor 仅在 Post Group 的 Q0 提交者上使用。Cursor 类型和 `kQueueRequestWindow` 常量均通过 `lifetchv2_queue_detail::` 显式限定，避免 `post_group.h` 在 `score.cpp` 匿名命名空间中 include 时发生命名空间查找错误。KVAF `UrmaQueueState` 仍然是跨 Invocation / Graph Replay 的权威队列状态。

### 3.3 Post Group 适配

`csrc/operators/lifetchv2/op_kernel/post_group.h`

保留原来的：

- `SubmitTerminalWqes()`
- `PublishStagedWqes()`
- `DrainQueue()`
- Q0 单一 WQE 提交者
- requestWindow=2 的两批 CQ 在途语义
- 原有 Final Miss 提交、完成和错误路径

只将原有局部变量替换为 Queue Cursor：

| 原局部状态 | Cursor |
|---|---|
| `nextHead` | `queueLedger.nextSq` |
| `retiredHead` | `queueLedger.retiredSq` |
| `completionHeads[2]` | `queueLedger.completionSqEnd[2]` |
| `pendingCompletions` | `queueLedger.pendingCount` |
| `oldestRequest` | `queueLedger.oldestPending` |
| pending 达到 2 | `queueLedger.ShouldStage()` |
| 计算在途 SQ 数 | `queueLedger.OutstandingSq()` |
| 回收最老 CQE | `queueLedger.RetireOldest()` |
| 发布批次后提交状态 | `queueLedger.CommitBatch()` |

**当前仍没有发送 Prefetch WQE。** 本轮是为后续 Prefetch / Final Miss 共用 Cursor 做结构准备，不改变原 Final Miss 业务行为。

### 3.4 新增 Host Tests

- `tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp`
- `tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp`
- `tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp`

分别验证 ABI 布局、Queue Ledger 状态模型和匿名命名空间 include 下的类型/窗口常量查找。

### 4.5 P2：Host Policy Oracle（候选、预算、Slot 状态）

新增：

- `tests/operators/lifetch/support/prefetch_policy_model.h`
- `tests/operators/lifetch/lifetchv2_prefetch_policy_model_test.cpp`

这是 Host-only Oracle，不包含 Device WQE、CANN Runtime 或 Host Launch 接入。它先把 Generic LI 策略语义和 V2 Queue Reserve 约束变成可测试的纯 C++ 契约。

**Candidate Union：**

- 按 Q0→Q3、每个 Query 内 TopK rank 顺序稳定扫描。
- 只把 `tokenToSlot[token] == UINT32_MAX` 的 token 视为未映射冷候选。
- 已映射到 resident slot 的 token 和已映射到 resident 之外 hot slot 的 token 都必须跳过；不能仅以 `slot < resident` 判断是否已缓存。
- 跳过 Prefetch / FinalMiss reservation bitmap 中已有预留的 token。
- 用 seen bitmap 做跨 Q 去重；超出 Candidate Capacity 时稳定截断。
- 候选 ID 越界或已有 Mapping Slot 越过 `slotCapacity` 时，整批 Candidate 输出作废，不向 Transport 暴露部分列表。

**Budget：**

`ComputeBudget()` 将 Generic LI `PrefetchAllowance` 的四类限额扩展到 V2：

`min(candidateCount, candidateCapacity, slotCapacity - slotsReserved, requestLimit - requestIssued, transportLimit - transportIssued, windowLimit, SQ free - finalFetchSqReserve)`

同时要求：

`additionalPrefetchBatches = max(0, requestWindow - finalFetchCqReserve - pendingPrefetchBatches - pendingFinalMissBatches)`

因此，已在途 FinalMiss 批次、已在途 Prefetch 批次和保留给后续 FinalMiss 的 CQ 容量都不能重复使用。Queue Poison 时准入量为 0；非法 SQ/CQ geometry 或超出窗口的 pending 状态直接判 invalid。

**Slot 状态闭环：**

`Empty → Reserved → Submitted → CqCompleted → MappingCommitted → Consumable`

- 不允许跳过 CQ 或 Mapping Commit 直接变成 Consumable。
- 每次状态推进都校验 Generation + Epoch + Expected State。
- CQ Error / Timeout / Queue Poison 将当前 Generation 中尚未 Consumable 的 Reserved / Submitted / CqCompleted / MappingCommitted Slot 标为 Failed。
- 已经 Consumable 的 Slot 和其他 Generation 的记录不被 Poison 清理误伤。

**验证：**

已在隔离 Linux C++17 Harness 对预算、候选过滤/去重、SQ/CQ Reserve、Generation/Epoch 状态门控和 Queue Poison 做 source-matched Host Smoke，结果 `PREFETCH_P2_POLICY_MODEL_SMOKE_PASS`。随后在 GitHub Actions 上对集成分支执行完整四项仓库 Host Contract，当前代码全部 PASS；这不是 CANN Device 或 A5 验证。

统一执行四项 P0-P2 Host Contract：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_host_contract.sh
```

脚本会单独编译并运行 ABI、Queue Ledger Model、匿名命名空间和 Policy Model 四项测试；使用唯一临时输出目录，遇到非空自定义输出目录会拒绝覆盖。

## 4. 当前验证状态

截至 2026-12-05，本分支已完成四项 Host Contract、A5 CANN Device 编译，以及 A5 Native FinalMiss-only 功能正确性回归。最新 Host CI run `47505153803` 成功；A5 Native 完整回归 `FULL_NATIVE_RC=0`，11/11 项正确性检查通过。

**当前验证边界：**Native 回归证明现有 FinalMiss / URMA 路径在本轮矩阵中正确，不证明 Prefetch WQE 已经提交，也不证明 Prefetch 与 Score 重叠或有端到端性能收益。该次 check 模式没有产生计时样本（Serial/Fused 的 N=0），因此只能记为正确性 PASS。

| 验证项 | 状态 |
|---|---|
| 从 main-nextgen 创建独立集成分支 | 已完成 |
| P0 ABI Contract 移植 | 已完成 |
| P1 Queue Cursor 移植 | 已完成 |
| 保留 Weighted Score 调度 | 已做源码静态检查 |
| 四项 Host Contract 在 GitHub Actions 重编译/运行 | PASS（最新代码） |
| KVAF Direct AIV 生产 Runtime 定向构建 | PASS（KVIP build.py --without-pull；AIV Get/Put + DefaultAccessOperator + kvaf_npu_runtime + Python binding） |
| KVAF 全量测试目标构建 | 非阻塞测试构建问题：两个 AIV model test 因 namespace 常量未限定而编译失败；部署构建通过 BUILD_TESTING=OFF 绕过，未修改 KVAF 主仓 |
| P2 Host Policy Oracle | 已新增并通过 Host CI | Budget / Candidate Union / Slot Generation / Poison 模型；四项仓库原生 Host Contract PASS |
| CANN Device 编译 | PASS（2026-12-05，CANN 9.2.1 / Ascend950DT_9582） |
| A5 Native FinalMiss-only 功能正确性 | PASS，11/11（2026-12-05） |
| Native Graph Capture/Replay 正确性 | PASS（11 项 check 均执行 NPUGraph capture/replay；Stateful 另执行 retained-cache replay） |
| SQ/CQ Error / Timeout / Queue Poison 故障恢复 | 待执行 |
| Prefetch ON / WQE / CQ / Resolver / Mapping Commit | 尚未实现生产闭环 |
| Prefetch Device WQE 接入 | 未实现 |
| Candidate / Resolver / Slot 状态闭环 | 未实现 |
| Tile Progress / 增量 TopK | 未实现 |
| Extended Host Launch ABI | 未实现 |
| NextGen + Prefetch 联合回归 | 未执行 |

### 4.2 KVAF Direct AIV 生产 Runtime 构建（2026-12-05）

**构建入口：** KVIP scripts/build.py，使用部署构建路径，而不是直接构建 KVAF 的所有测试目标。

```bash
python scripts/build.py \
  --kvaf-root /tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205 \
  --umdk-root /home/z00945955/Fuse/gitcode_proj/third_party/KVAF/third_party/umdk \
  --transport urma \
  --without-pull \
  --cann /usr/local/Ascend/cann-9.2.1 \
  --soc Ascend950DT_9582 \
  --jobs 8
```

**固定依赖**
- KVAF revision：54b5fd0b4703ed849467f357cfaca9f499236798
- UMDK：8cb685a80bf92e6287c3262d46b3d513fb3a3302（br_UMDK_24.12.0_LTS）
- CANN：9.2.1
- Python：3.12.13
- dependencies.json 记录：pull_enabled=false，KVAF NPU build dir 为 build-npu。

**构建目标结果**
- Direct AIV BatchGet / BatchPut Device Kernel 均生成。
- kvaf_execute_batch_get_host、kvaf_execute_batch_put_host 均构建成功。
- kvaf_default_access_operator 构建成功。
- libkvaf_npu_runtime.a 构建成功。
- Python _kvaf 扩展和 kvaf_python_package 构建成功。
- get_graph_urma_resources Python API 属性检查通过。
- bindings/verify_python_binding.py --require-npu 通过。
- 随后 LIDU 与 LIFetch / LIFetchV2 Bridge 构建完成。

最终标记：FULL_BUILD_RC=0、KVIP_NATIVE_BUILD_READY。

**与先前 RC=2 的关系：**此前手动执行 `BUILD_TESTING=ON` 的 KVAF all-target build 返回 RC=2，但该问题未能在固定 revision 的独立 CPU-only 构建中复现。2026-12-05 GitHub Actions #47508822768 直接 checkout KVAF `54b5fd0b4703ed849467f357cfaca9f499236798`，未修改源码，成功配置并编译 `kvaf_batch_get_window_model_test` 与 `kvaf_multi_fe_kernel_test`，两项 CTest 均 PASS。此前关于缺少 `kvaf_device::` 限定的归因不成立为已证实结论；没有应用 namespace 临时补丁，也没有修改 KVAF 主仓。原机器 all-target RC=2 的具体环境原因仍未定位，但不再阻塞 CPU Host Model 验收。

**功能边界：**--without-pull 表示该次部署构建只启用 Direct AIV 路径，不包含 CPU Pull / peer-HBM Pull。该构建证明 AIV Get/Put、DefaultAccessOperator、NPU Runtime 和 Python Binding 已构建，不代表 Prefetch WQE 已接入。

### 4.1 A5 Native FinalMiss-only 功能正确性回归（2026-12-05）

**代码版本与环境**
- KVIP HEAD：`d216503cd3b3730da76858ae6ee9681524becd08`
- CANN：`/usr/local/Ascend/cann-9.2.1`
- Python：`/usr/local/python3.12.13/bin/python3`
- NPU Device：4
- KVAF 服务端点：`127.0.0.1:28885`
- KVAF 固定构建根目录：`/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205`
- `batch-per-round=8`，`post-aiv-count=16`
- 运行入口：`tests/operators/lifetch/test_lifetch.py check --operator lifetchv2 --transport urma`

**All-Hit 定向复测**
- 命令退出码：`ALL_HIT_RC=0`
- 结果：`PASS 1/1`
- 耗时：8.8 秒
- 输出目录：`/tmp/lifetchv2-prefetch-p1-allhit-d216503/20261205_174026_28219_370080`

**完整 Native 回归**
- 命令退出码：`FULL_NATIVE_RC=0`
- 结果：`Completed 11/11; correctness PASS 11/11`
- 输出目录：`/tmp/lifetchv2-prefetch-p1-full.B9B1to/20261205_174109_28473_547180`

| 测试 | 配置 | 结果 |
|---|---|---|
| Init | Miss 5%，BS1 | PASS |
| Basic | Miss 10%，BS1/2/4/8/16 | PASS |
| Basic | Miss 5%，BS32 | PASS |
| All-Hit | Miss 0%，BS2 | PASS |
| All-Miss | Miss 100%，BS2 | PASS |
| Boundary Regular | Miss 10%，BS2 | PASS |
| Stateful | Miss 100%，BS2 | PASS |

本轮最初的 All-Hit 失败已定位为测试夹具把 full-capacity LRU Victim Bitmap 错误用于 All-Hit：LIDU 将置位的 miss-slot membership bit 解释为强制 Miss。提交 `d216503` 后，只有满足 `history == TOPK && resident == TOPK` 且 forward/reverse map 全有效的 All-Hit 夹具清空 bitmap；其他场景继续沿用 SlotLRU。独立 All-Hit 与完整 11 项回归均通过。

**计时限制：**本轮使用 correctness check，汇总中的 Serial/Fused timing 均为 `-`，样本数 N=0。不得将这组结果作为性能数据或 Prefetch 性能收益证据。

**服务检查说明：**机器未安装 `ss`，因此 `ss -ltnp` 检查无法执行；随后以 `--kvaf-server 127.0.0.1:28885` 运行的 URMA 测试完成 11/11。服务连通性由测试运行结果支持，不引用缺失的 `ss` 输出。

**Graph Capture/Replay 覆盖：**本轮 check 调用的 measure_v2_case() 会创建 NPUGraph，在 torch.npu.graph(...) 中捕获 submit()，执行 graph.replay() warmup，并通过 replay_graph_samples() 执行 measured replay；Stateful 场景还会在首次提交后额外执行 retained-cache replay，确认不会再次 Fetch。对应源码：v2_bench.py 第 442–457 行。因本轮是 correctness check，不能将 N=0 的汇总计时作为性能结果。

**本次 A5 Native 回归本身未覆盖：**真实设备上的 SQ/CQ Error、Timeout、Queue Poison、队列 Drain/Reset 故障注入，以及 Prefetch ON 的真实 WQE 提交和 CQ→Resolver→Mapping Commit 闭环。KVAF CPU Host Model 的独立验证已在 §10 通过；它不替代 A5 真实设备故障恢复验证。

## 5. Host Contract 复测命令

在集成工作树根目录运行：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_host_contract.sh
```

脚本不启用 errexit/nounset/pipefail；每个编译和测试步骤都单独检查返回码，失败立即打印 `STOP` 并退出，不会误报 PASS。脚本会单独编译并运行 ABI、Queue Ledger Model、匿名命名空间和 Policy Model 四项测试；使用唯一临时输出目录，遇到非空自定义输出目录会拒绝覆盖。最新 Host CI 已通过：PR run `47474789988`、push run `47474785968`。


## 5.1 A5 CANN Device 编译 Gate

在独立集成 worktree 根目录运行：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_p1_a5_gate.sh
```

脚本会先核对当前分支必须为 `experiment/lifetchv2-main-nextgen-prefetch-p1`，然后执行四项 Host Contract，再使用 CANN 9.2.1 / `Ascend950DT_9582` 配置编译 `lifetchv2` Device Library。默认输出在新的 `/tmp/lifetchv2-prefetch-p1-a5.*` 目录，不覆盖已有构建目录。可通过 `CANN_ROOT`、`SOC_VERSION`、`JOBS`、`OUT` 覆盖默认值。

该 Gate 只证明当前 P1 Device Kernel 可编译；仍不等价于 Native Prefetch-OFF Runtime / Graph Replay / SQ-CQ 错误回归，更不代表 Prefetch ON 已接通。

## 6. Prefetch 最终功能尚需完成的部分

当前 P0/P1/P2 Host Oracle 不能视为完整 Prefetch。真正闭环还需要：

1. **WorkPlan / Progress Producer**：Native 和 NextGen 两种调度输出统一 Work Contract；Tile Progress 必须在真实 Score Tile 完成并完成内存可见性后发布。
2. **Candidate Engine**：从 ScoreTopK / `topk::LITopk` 的真实内部状态设计安全的增量 Snapshot / Export；不能把当前内部 16K Chunk 直接视作稳定 Candidate ABI。
3. **Prefetch Policy**：Candidate 去重、预算、Epoch / Generation、Prefetch 与 Final Miss 优先级，以及 Final Fetch SQ/CQ Reserve。
4. **Batch Ledger**：每批记录 Operation、Epoch / Generation、SQ/CQ 区间、Token / Slot 范围和状态，确保 CQE 可以准确完成或失效对应 Slot。
5. **Transport Adapter**：Prefetch 只调用现有 `SubmitTerminalWqes()` / `DrainQueue()`，不得新建独立 SQ Head 或 CQ Consumer。
6. **Resolver / Mapping Commit**：CQ 成功、Mapping 更新和可见性同步完成后，Prefetch Slot 才能变成 Consumable；Queue Poison 后所有相关 In-flight Slot 必须失效。
7. **Host Launch / Memory ABI**：扩展入口、Workspace 分配、Graph Replay Reset 与 KVAF Lease 生命周期一起冻结。
8. **NextGen 联合验收**：分别测试 Native/NextGen × Prefetch OFF/ON，验证正确性、Graph Replay、SQ/CQ 生命周期和端到端收益。

## 7. 合入策略：先合入 P1 基础集成，再完成 Prefetch 生产闭环

本 PR 的交付范围是将 P0 ABI、P1 Queue Cursor、P2 Host Policy Oracle 选择性移植到 `main-nextgen`，并保持现有 NextGen Weighted Score 调度与 Native FinalMiss 行为。它不是 Prefetch 生产功能 PR。当前合入决策是：**先合入已经验证的基础集成，不再把尚未实现的 Prefetch ON 功能作为本 PR 的阻塞条件；生产 Prefetch 在后续独立 PR 完成。**

### 7.1 本 PR 的合入门槛

- 四项 KVIP Host Contract CI：PASS；
- A5 CANN Device 编译：PASS；
- KVAF Direct AIV 生产 Runtime 定向构建：PASS；
- A5 Native FinalMiss-only 正确性：11/11 PASS；
- 上述 Native Check 覆盖 NPUGraph Capture/Replay 正确性，但没有性能计时样本；
- PR 与 `main-nextgen` 无分叉落后，GitHub 报告 mergeable；
- PR 无未解决 Review Thread。

截至本次审计，上述 KVIP Host Contract、CANN 编译、Direct AIV Runtime 构建和 Native 11/11 正确性均已有结果证据；PR 与目标分支比较为 Ahead 49 / Behind 0，GitHub Mergeable=true，Review Threads=0。

### 7.2 明确保留的后续门槛（不得宣称已完成）

- KVAF 独立 SQ/CQ CPU Host Model：已通过固定 KVAF revision 的独立 GitHub Actions 构建和 CTest（§10）；不修改 KVAF 源码。
- CQ Error / Timeout、Queue Poison、Drain / Reset 的真实 A5 故障恢复验证。
- Prefetch WQE → CQ → Resolver → Mapping Commit 生产闭环。
- Native / NextGen × Prefetch OFF/ON 联合正确性、Graph Replay 和端到端性能验收。

本 PR 没有新增 Prefetch WQE 提交，也没有改写 KVAF WQE/CQ 协议；因此 Prefetch ON 与真实 A5 设备故障注入属于后续生产接入的强制门槛。CPU Host Model 已通过，但它不能模拟 AIV Pipeline 时序、真实 DMA/cache visibility 或 A5 CQE 到达时序；必须先完成真实 A5 SQ/CQ 故障恢复验证，才能启用 Prefetch Doorbell。

### 7.3 合入后的工作边界

- 本 PR 合入后，`main-nextgen` 获得 P0/P1/P2 基础契约与 Queue Cursor。
- Native FinalMiss 路径继续作为已验证的回退路径。
- Prefetch Device WQE、Candidate Export、Progress Producer、Resolver、Mapping Commit 和 Extended Host Launch 不属于本 PR 的已交付功能。
- 后续生产实现从合入后的 `main-nextgen` HEAD 新建独立分支和 PR；不得将旧 Prefetch 分支整支合并，也不得将目标改为上游 `main`。

**结论：本 PR 可以按“基础集成”范围合入；不能以“Prefetch 生产功能完成”名义合入或发布。**


## 8. 当前远端集成状态（2026-12-05 最新）

- 已合入集成分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`（PR #4）；后续生产实现分支：`experiment/lifetchv2-main-nextgen-prefetch-device-integration`
- 目标分支：`main-nextgen`
- 基线：`main-nextgen @ e04e0e322b9f27af110ddbb590acca60ed2b7e30`
- 相对目标分支无落后（Behind 0）；精确 Ahead 数以 PR #4 实时显示为准
- 已合入 PR：[#4](https://github.com/zxdgongjue-spec/KVIP/pull/4)，本次仅合入 P0/P1/P2 基础集成
- 当前功能边界：P0 ABI、P1 Queue Cursor、P2 Host Policy Oracle 已进入集成分支；尚未提交 Prefetch Device WQE。

PR #4 已于 2026-12-05 合入 `main-nextgen`，Merge Commit：`9193a4dcab8867fdda63f7d661cc4c9c9e494b2d`。本次仅合入 P0/P1/P2 基础集成，不代表 Prefetch 生产闭环完成。后续生产实现仍以 `main-nextgen` 为唯一集成基线，不得改向 `main`。

### 下一步唯一优先级

Host Contract、CANN Device 编译、KVAF Direct AIV 生产 Runtime 构建、A5 Native FinalMiss-only 11/11 正确性、NPUGraph Capture/Replay 正确性，以及 KVAF SQ/CQ CPU Host Model 均已通过。下一步不重复已通过的构建与 CPU 模型，转向真实 A5 故障恢复：

1. **A5 真实 SQ/CQ 故障恢复验证**：在隔离 Queue 上验证 CQ Error、Timeout、Queue Poison、Drain/Reset 和失败后 Slot 失效；不能用杀死 KVAF 服务进程代替 CQ 故障注入。
2. 对 SQ/CQ 故障路径完成 Host/Device 证据审查，确认 P1 Queue Cursor 不会在 CQE 失败或 Graph Replay Reset 后错误复用状态。
3. 上述 OFF 路径 Gate 通过后，再实现 Prefetch WQE → CQ → Resolver → Mapping Commit 的真实 Device/Host 接入。
4. 最后执行 Native / NextGen × Prefetch OFF/ON 正确性和端到端性能对比，明确 Prefetch 提前覆盖收益、额外 Host/SQ/CQ 开销及 Final Miss 尾延迟。

KVAF CPU Host Model 已通过（见 §10）；在完成 A5 真实 SQ/CQ 故障恢复 Gate 前仍不接 Prefetch Doorbell。原机器 all-target RC=2 的根因未定位，但固定版本的两个独立 Host Model 目标已在无补丁 CI 中通过；保持 KVAF 主仓不变。

本轮 Native 11/11 的日志目录见 §4.1；KVAF Direct AIV 构建证据见 §4.2。PR #4 已完成基础集成合入；后续生产 Prefetch 从合入后的 `main-nextgen` HEAD 新建工作分支开展；目标始终是 `main-nextgen`，不得改向 `main`。


## 9. PR #4 最终合入记录（2026-12-05）

- PR：[#4 feat(lifetchv2): integrate Prefetch P0-P2 foundation on main-nextgen](https://github.com/zxdgongjue-spec/KVIP/pull/4)
- 状态：Closed / Merged
- 合并方式：Squash
- 源分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 目标分支：`main-nextgen`
- 合入前 PR HEAD：`e3319a147330e92d4918461349e4bfc19731d07b`
- Merge Commit：`9193a4dcab8867fdda63f7d661cc4c9c9e494b2d`
- 合并时间：2026-12-05T10:16:56Z

本次合入的是 P0 ABI、P1 Queue Cursor、P2 Host Policy Oracle 和配套 Host/A5 验证设施。NextGen Weighted Score 调度与 Native FinalMiss 回退路径得到保留。

**合入不代表 Prefetch 生产功能完成。** KVAF SQ/CQ Host Model、真实 A5 故障恢复、Prefetch WQE → CQ → Resolver → Mapping Commit，以及 Prefetch ON/OFF 联合性能验收仍是后续工作。SQ/CQ Host Model 未通过前不接 Prefetch Doorbell。



## 10. KVAF SQ/CQ Host Model CI（2026-12-05）

**GitHub Actions：** [Run #47508822768 — KVAF Direct AIV SQ-CQ Host Model](https://github.com/zxdgongjue-spec/KVIP/actions/runs/47508822768)

- Workflow commit：`f6690091ee101d87409bc8ebfe6a7653b08473bf`
- KVAF revision：`54b5fd0b4703ed849467f357cfaca9f499236798`
- Runner：Ubuntu / GCC / CMake，CPU-only，无 CANN / NPU 依赖。
- KVAF 源码：固定 SHA checkout，未应用临时 namespace 补丁，未修改 KVAF 主仓。
- CMake 配置：`BUILD_TESTING=ON`，Python、CPU Service、AIV/AICPU/CPU Pull 等生产硬件选项关闭。

| 阶段 | 结果 |
|---|---|
| KVAF SHA 校验 | PASS |
| CPU-only CMake Configure | PASS |
| `kvaf_batch_get_window_model_test` 编译 | PASS |
| `batch_get_window_model` CTest | PASS |
| `kvaf_multi_fe_kernel_test` 编译 | PASS |
| `multi_fe_kernel` CTest | PASS |
| GitHub Actions Job | Success |

SQ/CQ 模型覆盖生产 Direct AIV BatchGet 控制流的 CPU 模拟，包括 CQ Error、CQ Timeout、Queue Poison、后续请求拒绝以及 Poison 后不再新增 Doorbell。Multi-FE 模型同时验证多 FE / Jetty 映射。

**证据边界：**该结果证明固定 KVAF revision 的 Host Model 在未修改源码的情况下可以构建和运行；它不模拟真实 AIV Pipeline 时序、DMA/cache visibility 或 A5 硬件 CQE 到达行为。因此 A5 真实 CQ Error/Timeout 故障恢复仍未通过，必须在启用 Prefetch Doorbell 前单独验证。

**关于此前 RC=2：**原机器的 KVAF all-target build RC=2 尚未定位具体环境原因；但两个相关 CPU Model 目标在本次隔离 CI 中均 PASS。当前没有证据支持对 KVAF 源码添加 `kvaf_device::` 前缀，不应用该临时补丁。



## 11. SQ/CQ Host Model 自动化门禁合入记录（2026-12-05）

- PR：[#5 ci(prefetch): add pinned KVAF SQ-CQ Host Model gate](https://github.com/zxdgongjue-spec/KVIP/pull/5)
- 状态：Closed / Merged
- 合并方式：Squash
- Merge Commit：`bfe536544f7205bca9e9eebc89074a8f70371454`
- 合并时间：2026-12-05T10:22:30Z
- Workflow：`.github/workflows/kvaf-sqcq-host-model.yml`
- CI：[#47508822768](https://github.com/zxdgongjue-spec/KVIP/actions/runs/47508822768) 与 PR Check [#47508990376](https://github.com/zxdgongjue-spec/KVIP/actions/runs/47508990376)，均 Success。

PR #5 将固定 KVAF revision 的 CPU-only SQ/CQ Host Model 验证纳入 KVIP 自动化：BatchGet CQ Error/Timeout/Queue Poison 模型与 Multi-FE Transport Mapping 模型均可在不安装 CANN/NPU、不修改 KVAF 源码的环境下编译和运行。

**下一阶段仍未完成：**真实 A5 SQ/CQ 故障恢复验证，以及 Prefetch WQE → CQ → Resolver → Mapping Commit 生产闭环。Host Model PASS 不替代真实设备故障注入。

后续生产实现工作分支从当前 `main-nextgen` HEAD 新建：`experiment/lifetchv2-main-nextgen-prefetch-device-integration`。旧验证分支 `experiment/lifetchv2-main-nextgen-prefetch-runtime-integration` 已用于 PR #5，不继续在其上叠加生产代码。
