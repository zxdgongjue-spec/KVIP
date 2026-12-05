# LIFetchV2 Prefetch 阶段交接总结

- 日期：2026-12-05
- 仓库：`zxdgongjue-spec/KVIP`
- 当前分支：`experiment/lifetchv2-prefetch-dualpath-p0`
- 交接快照的代码基线 HEAD：`f1943144b4e78ecc9f6c74ec1816d0ff57a23311`
- 对比基线：`main @ 4f2624d87b174312e00cb8306eb0a09da1f9ddeb`
- 快照时分支状态：相对 main **ahead 15 / behind 0**；之后仅追加本文档及其元数据校正文档提交，不修改功能代码。
- 最新分支 HEAD：以新会话执行 `git rev-parse HEAD` 为准，避免文档提交 SHA 自引用。
- KVAF 依赖版本：`54b5fd0b4703ed849467f357cfaca9f499236798`
- KVAF 工作树：`/home/z00945955/Fuse/gitcode_proj/worktrees/KVAF-lifetchv2-pinned-54b5fd0`
- KVIP 工作树：`/home/z00945955/Fuse/gitcode_proj/worktrees/KVIP-lifetchv2-prefetch-dualpath-p0`
- 本轮 KVAF 构建目录：`$KVAF/build-npu-aiv-no-pull`
- 本文档性质：阶段状态与交接记录；本提交只增加文档，不修改 Kernel、Host、Runtime 或构建源码。

## 1. 一页结论

当前 Prefetch 研发已完成 **P0 ABI Contract**，并完成 **P1 Queue Cursor 的源码抽取、Host Model 和命名空间修复**。当前仍然没有把 Prefetch WQE 接入生产 Device 路径，也没有完成 CANN Device 编译、A5 Native OFF 回归或端到端 Prefetch。

本轮 KVAF 构建进一步确认：

1. Boost 不是当前 Direct URMA AIV BatchGet / BatchPut 构建配置的必要依赖。
2. 当前 CMake Cache 明确为 AIV BatchGet=ON、AIV BatchPut=ON、CPU Offload=OFF、NPU Pull=OFF。
3. 全量构建没有报 Boost 缺失；构建在约 25% 时被两个 KVAF 测试目标的 C++ 命名空间错误中断。
4. 失败点位于测试源码对设备头文件常量的未限定引用；编译器明确提示这些符号位于 `kvaf_device::` 命名空间。
5. 因为构建命令失败后脚本立即退出，后续产物盘点、CTest inventory、KVIP build.py 和 Patch 依赖检查均未在这次命令中执行。

**当前阶段定位：P1 Device Cursor 源码准备已提交；KVAF 生产 Runtime 定向构建和测试源码问题仍待验证/修复；Prefetch Device WQE 接入尚未开始。**

## 2. 研发背景与架构目标

目标是在 LIFetchV2 当前 URMA AIV Final Miss Fetch 路径上增加 Prefetch，同时避免复制或重写 Generic LI 已有的 WQE / Doorbell / CQ 传输协议。

核心原则：

- 复用 KVAF 提供的 URMA Entity、Queue 和 Lease 生命周期。
- Prefetch 与 Final Miss 必须共享同一条 Jetty 的 SQ/CQ 所有权和单调 Cursor。
- 继续由 Post Group 的 Q0 作为当前 row-wide WQE 的唯一提交者。
- Prefetch 必须保留 Final Fetch 所需的 SQ/CQ 预算，不能挤占最终修复路径。
- Graph Replay 只清理 Prefetch 自己的 Generation / Epoch / Candidate / Slot 状态；不能清零 KVAF Queue 的 SQ Producer / CQ Consumer。
- 先证明 Native + Prefetch OFF 与现有行为等价，再允许发送第一批 Prefetch WQE。
- Prefetch 与 NextGen Planner 分支保持解耦，通过独立扩展 ABI 对接；不在本分支直接修改 Planner 的核心 ABI。

## 3. KVIP 仓库与分支状态

### 3.1 当前分支

`experiment/lifetchv2-prefetch-dualpath-p0`

- 交接快照的代码基线 HEAD：`f1943144b4e78ecc9f6c74ec1816d0ff57a23311`（`docs(prefetch): correct P1 host contract build commands`）
- 快照时与 main 对比：ahead 15 / behind 0；其后增加的提交仅更新本交接文档，不改变功能代码。
- 本分支目前包含 P0 Contract、P1 Queue Ledger / Cursor、Host Model、命名空间回归测试和阶段审计文档。
- 本分支没有修改 main，也没有合并 NextGen Planner 分支。

### 3.2 当前重要文件

| 文件 | 用途 | 状态 |
|---|---|---|
| `csrc/operators/lifetchv2/include/prefetch_contract.h` | Prefetch 独立 ABI Contract | 已提交 |
| `csrc/operators/lifetchv2/op_kernel/urma/queue_ledger.h` | Device Queue Ledger Cursor | 已提交 |
| `csrc/operators/lifetchv2/op_kernel/post_group.h` | RunPost 接入 Cursor | 已提交 |
| `tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp` | P0 ABI 静态契约测试 | 已提交 |
| `tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp` | Queue Ledger Host Model | 已提交 |
| `tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp` | 匿名命名空间 include 回归 | 已提交 |
| `docs/nextgen/prefetch/P0_ABI_AND_WORK_CONTRACT.md` | P0 ABI / Work Contract 说明 | 已提交 |
| `docs/nextgen/prefetch/P1_URMA_QUEUE_LEDGER_AUDIT.md` | P1 Queue / Completion 审计 | 已提交 |
| `docs/nextgen/prefetch/P1B_DEVICE_CURSOR_INTEGRATION_AUDIT_20261204.md` | P1-B Cursor 集成审计 | 已提交 |

### 3.3 P1 相关修复提交

| Commit | 内容 |
|---|---|
| `da519c924f161f66b824d731596c161faa0b2c20` | Queue Ledger 使用独立命名空间 |
| `9b7e8d2bb3949c3b9d183e0568c13136cc25aa01` | Post Group 显式限定 Cursor 类型 |
| `b9661c3fa322327e803232ba60d86adffa0458ed` | Host Model Test 同步新命名空间 |
| `f1943144b4e78ecc9f6c74ec1816d0ff57a23311` | 修正 P1 Host Contract 编译命令 |

## 4. 已完成的 Prefetch 设计与代码工作

### 4.1 P0：独立 ABI Contract

P0 的目标是把 Prefetch 新接口与旧 V2 ABI 隔离，避免 Prefetch 会话与 NextGen 会话同时扩展旧的 `ScoreBindings`。

已定义的主要结构：

- `PrefetchWorkItem`：row / producer 的连续 Score Tile 工作区间。
- `PrefetchProgressRecord`：WorkItem 已完成 Tile 的高水位。
- `PrefetchSlotRecord`：Slot、Victim、Generation、Epoch 状态。
- `PrefetchQueueLedgerRecord`：WQE 批次的 SQ/CQ 单调区间和操作归属。
- `PrefetchBindingsExt`：独立扩展 ABI，承载模式、WorkPlan、Progress、Candidate、Slot 和 Queue Ledger 指针。

关键 ABI 约束：

- Legacy `ScoreBindings` 仍为 224 bytes，不追加字段、不重排。
- Prefetch 使用独立的 `PrefetchBindingsExt*` 扩展入口。
- P0 没有新增 Kernel Entry 或 Host Launch ABI，也没有改变原 V2 Final Miss 路径。

调度与运行模式：

- Scheduler：`Native` 或 `NextGen`，共享同一 Prefetch Engine。
- Prefetch Mode：`Disabled`、`PostScoreChunk`、`ScoreProgress`。
- `PostScoreChunk` 是整段 Score Ready 后的适配模式，不代表与同请求 Score 计算真正重叠。
- `ScoreProgress` 才是目标模式，必须依赖 QLI 内部真实 Tile 完成边界发布进度。

### 4.2 P0 已识别的关键接口边界

- 当前 `score.cpp` 在完整 `ScoreRange()` 返回后才发布 row Ready；不能把整段 Ready 伪造成多个 Tile Progress。
- 当前 `ScoreTopK::Select()` 对外只返回最终 TopK；内部 16K Chunk 不是已公开的稳定增量 Candidate ABI。
- `MissBitmap()` 返回复用 Buffer，不能假定其为持久化增量 Candidate Buffer。
- V2 的 `requestWindow=2` 是 Final Miss SQ/CQ 在途窗口，不等同于 V1 `AdvanceWindow / FastService` 的 Prefetch Epoch。
- Prefetch Slot Reservation / In-flight / CQ Completed 必须有独立状态，不得直接复用 `pendingSlots` 作为多 Epoch 状态表。

### 4.3 P1：Queue Ledger Cursor

P1 已将 RunPost 中原有 SQ/CQ 局部状态抽取为独立 Cursor，主要映射如下：

| 原局部状态 | Cursor 状态 |
|---|---|
| `nextHead` | `nextSq` |
| `retiredHead` | `retiredSq` |
| `completionHeads[2]` | `completionSqEnd[2]` |
| `pendingCompletions` | `pendingCount` |
| `oldestRequest` | `oldestPending` |
| pending 达到 2 | `ShouldStage()` |
| 记录新批次 SQ End | `CommitBatch()` |
| 回收最老批次 | `RetireOldest()` |

当前 Cursor 保留既有两批在途行为：

1. 从 KVAF Queue 的 `sq_producer_index` 读取初始 SQ Head。
2. 初始化本次 Post Group 的局部 Cursor。
3. 最多允许两个已发布且等待 CQE 的 Batch。
4. 第三个 Batch 可以构造 WQE，但先不 Doorbell。
5. 先 Drain 最老 CQE。
6. 成功后 Retire 最老 Batch，再发布 Staged WQE。
7. 最后 Drain 剩余 pending CQE。

重要边界：

- Final Miss 仍调用原 `SubmitTerminalWqes()`。
- Completion 仍调用原 `DrainQueue()`。
- Q0 仍是当前 Post Group 唯一的 row-wide WQE 提交者。
- KVAF `UrmaQueueState` 仍是跨 Invocation / Graph Replay 的权威队列状态。
- Cursor 不清零 KVAF SQ/CQ index。
- 当前 Cursor 还没有完整记录 Operation、Epoch / Generation、Token 范围、Slot 范围及 CQE 后的 Slot 状态更新；P0 虽预留 Queue Ledger Record，但 Device 侧完整 Batch Ledger 尚未接入。

### 4.4 Queue / Completion 协议必须遵守的语义

- `FinalBuild()` 为一批 WQE 的最后一个 WQE 设置 Completion 标记。
- 当前一个 Terminal Batch 对应一个 CQE；SQ 计数单位是 WQE，CQ 计数单位是完成批次，两者不能混用。
- `SubmitTerminalWqes()` 负责构造 / 写入 SQ、发布 SQ Producer 和 Doorbell。
- `DrainQueue()` 负责 CQE 检查、CQ Consumer 更新和完成计数。
- `stageOnly` 的 WQE 已写入 SQ 内存但尚未 Doorbell，必须与 Published / In-flight 状态区分。
- CQ Error / Timeout 必须沿用 KVAF 既有错误语义；Queue Poison 后相关 In-flight Prefetch Slot 不得成为可消费 Hit，队列恢复由 Host / KVAF Lease 生命周期负责。
- Prefetch 必须给 Final Miss 留出显式 SQ / CQ Reserve。

## 5. 命名空间问题与修复结论

P1 曾发现 Queue Ledger 头文件通过 `post_group.h` 在 `score.cpp` 匿名命名空间内部被 include。若头文件再次定义文件全局同名的 `namespace lifetchv2`，会形成匿名命名空间内的嵌套命名空间并遮蔽全局类型查找。

已修复为独立命名空间：

```cpp
namespace lifetchv2_queue_detail {
    struct QueueLedgerCursor {
        // ...
    };
}
```

Post Group 显式使用：

```cpp
lifetchv2_queue_detail::QueueLedgerCursor queueLedger{};
```

并新增 `lifetchv2_queue_ledger_namespace_test.cpp`，模拟匿名命名空间 include，防止回归。该修复不需要改动 `score.cpp`，也避免与 NextGen 会话的 Score Producer 改动产生文件冲突。

## 6. KVAF 依赖与构建审计

### 6.1 依赖版本与工作树

- KVAF 工作树：`/home/z00945955/Fuse/gitcode_proj/worktrees/KVAF-lifetchv2-pinned-54b5fd0`
- KVAF HEAD：`54b5fd0b4703ed849467f357cfaca9f499236798`
- KVIP `scripts/build.py` 中固定的 KVAF `REVISION`：`54b5fd0b4703ed849467f357cfaca9f499236798`

### 6.2 Boost 依赖结论

KVAF CMake 的 Boost Header 查找条件为：

```cmake
if(KVAF_ENABLE_CPU_OFFLOAD OR KVAF_ENABLE_NPU_PULL)
    find_path(KVAF_BOOST_INCLUDE_DIR boost/property_tree/json_parser.hpp ...)
endif()
```

因此：

- `KVAF_ENABLE_CPU_OFFLOAD=ON` 会触发 Boost Header 查找。
- `KVAF_ENABLE_NPU_PULL=ON` 会触发 Boost Header 查找。
- 仅启用 Direct URMA AIV BatchGet / BatchPut 不会单独触发这段 Boost 查找。
- `KVAF_ENABLE_NPU_PULL` 的默认值跟随 `KVAF_ENABLE_AIV_BATCH_GET`；如果只打开 AIV BatchGet 而不显式关闭 NPU_PULL，可能意外启用 Raw Peer-HBM READ 并触发 Boost 查找。
- 当前构建必须显式设置 `KVAF_ENABLE_NPU_PULL=OFF`，不能依赖默认值。

本轮 CMake Cache 实际值：

| 选项 | 当前值 |
|---|---|
| `KVAF_ENABLE_AIV_BATCH_GET` | ON |
| `KVAF_ENABLE_AIV_BATCH_PUT` | ON |
| `KVAF_ENABLE_CPU_OFFLOAD` | OFF |
| `KVAF_ENABLE_NPU_PULL` | OFF |

当前配置不需要为了 Direct URMA AIV BatchGet / BatchPut 而强制安装 Boost。CPU Offload / NPU Pull 是不同的可选路径，不应与普通 AIV BatchGet 混为一谈。

### 6.3 两条 Get 路径的区别

| 路径 | 主要构建内容 | 说明 |
|---|---|---|
| Direct AIV BatchGet | `kvaf_default_access_operator`、`kvaf_execute_batch_get_host`、`algorithms/get/direct` | 当前优先保留的 Direct URMA AIV 路径 |
| Raw Peer-HBM READ / NPU Pull | `hbm_read_client.cc`、`kvaf_execute_batch_get_raw_addr_host`、`algorithms/get/raw_addr/urma_aiv` | 独立可选路径，当前没有证据表明 Prefetch 适配必须依赖它 |

在本轮有限的 KVIP Prefetch API 搜索范围内，没有发现必须启用 RawRead / NPU_PULL 的直接调用证据。该结论是当前扫描范围内的判断，不代表对所有潜在动态调用路径做了穷尽证明。

## 7. 2026-12-05 KVAF 最新编译结果

### 7.1 本轮实际命令

构建目录：

```bash
KVAF=/home/z00945955/Fuse/gitcode_proj/worktrees/KVAF-lifetchv2-pinned-54b5fd0
BUILD=$KVAF/build-npu-aiv-no-pull

cmake --build "$BUILD" --parallel 8
```

### 7.2 已观察结果

- CMake Cache 存在，且上述四个关键选项与预期一致。
- 全量构建推进到约 25%。
- 已成功构建的目标包括：
  - `kvaf_peer_link`
  - `kvaf_meta_manager`
  - `kvaf_aicpu_get_window_test`
  - `kvaf_aicpu_scatter_window_test`
  - `kvaf_aicpu_gather_window_test`
  - `kvaf_execute_batch_put_kernel`
- Bisheng 输出了 `--cce-aicore-input-parameter-size=8192` 已弃用并忽略的 Warning；这不是本次失败原因。
- 本轮没有出现 Boost Header 缺失错误。

### 7.3 阻塞错误

全量构建失败于两个测试目标：

1. `tests/batch_get_window_model_test.cc`
   - `kQueueFull`
   - `kCqTimeout`
   - `kCqError`
   - `kInvalidQueue`
   - `kInvalidArgs`

2. `tests/aiv_model/multi_fe_batch_get.cc`
   - `kEntityMagic`
   - `kEntityVersion`
   - `kSuccess`

编译器提示这些符号定义在 `kvaf_device::` 命名空间下，而测试源码使用了未限定名称。当前证据指向测试源码与设备头文件命名空间使用不一致。

**本轮失败归类：KVAF 测试源码编译错误；不是 Boost 缺失错误，也不是已证明的 URMA / NPU Runtime 运行时错误。**

建议修复方式是先检查对应头文件和测试源码的 namespace 结构，再在测试源码中使用明确的 `kvaf_device::` 限定或局部 using 声明。不要为了迁就测试源码而随意修改生产设备头文件的命名空间/API。

### 7.4 本轮尚未执行的检查

由于构建脚本在 `BUILD_RC != 0` 后立即 `exit 1`，以下步骤没有执行：

- 完整 `.so / .a` 产物盘点；
- `ctest --test-dir "$BUILD" -N`；
- KVIP `scripts/build.py` 内容检查；
- 三个 KVAF Patch 的依赖扫描；
- KVIP 到 KVAF 的完整 Runtime 调用链验证。

因此当前不能宣称 KVAF 全量构建通过，也不能宣称完整 Direct AIV Runtime 已成功链接。

## 8. 为什么之前 KVAF 服务可以启动

之前服务能够启动，与当前全量构建失败并不矛盾，原因需要区分：

1. 服务启动可能使用此前已经成功构建的二进制，而不是本轮重新构建的所有目标。
2. 之前使用的 CMake Cache / 构建选项可能没有启用 CPU Offload 或 NPU Pull。
3. 服务启动只证明当时被加载的路径能够初始化，不证明所有可选功能和所有测试目标均已编译。
4. 当前失败发生在测试目标编译阶段；不能据此推断生产 Runtime 一定无法构建或启动。

目前日志不足以确认此前那次服务启动所使用的精确二进制、CMake Cache 和可选功能配置。后续需要通过进程加载路径、构建目录、CMakeCache 和二进制时间戳交叉确认，不能仅凭“服务曾经启动”推断 Boost 是否安装或 NPU Pull 是否启用。

## 9. 当前状态矩阵

| 工作项 | 状态 | 说明 |
|---|---|---|
| P0 Prefetch ABI Contract | 已提交 | 独立扩展 ABI，不修改 Legacy ScoreBindings |
| P1 Queue Ledger Host Model | 已提交 | 模型覆盖混合批次、Reserve、Ring Wrap、CQ Error 等 |
| P1 Device Queue Cursor 抽取 | 已提交 | 复用原 SQ/CQ 协议，保留 requestWindow=2 |
| Queue Ledger 命名空间修复 | 已提交 | 使用 `lifetchv2_queue_detail` |
| P1 Host Contract 编译命令 | 已修订 | 前一代码提交 f1943144 |
| KVAF Boost 依赖隔离配置 | 已确认 | CPU_OFFLOAD=OFF、NPU_PULL=OFF |
| KVAF 全量构建 | 未通过 | 两个测试目标出现 namespace 编译错误 |
| KVAF 生产 Runtime 定向构建 | 待执行 | 尚未单独构建 `kvaf_npu_runtime` |
| KVIP Host Contract 当前分支复测 | 待执行 | 历史 Model PASS 不等于本轮复测 |
| CANN Device 编译 | 待执行 | 尚无本轮结果 |
| A5 Native OFF 回归 | 待执行 | 尚未验证原路径等价 |
| Prefetch Device WQE | 未接入 | 不得描述为功能完成 |
| Candidate / Tile Progress 接入 | 未接入 | 增量 Candidate API 尚未冻结 |
| NextGen Prefetch 融合 | 未执行 | 等 WorkPlan / Progress ABI 稳定 |

## 10. 下一步执行计划

### P1-A：先隔离 KVAF 生产 Runtime 构建

先在当前构建目录执行定向目标，判断生产 Runtime 及其依赖能否独立编译，不让测试目标失败掩盖生产目标状态：

```bash
set -euo pipefail

KVAF=/home/z00945955/Fuse/gitcode_proj/worktrees/KVAF-lifetchv2-pinned-54b5fd0
BUILD="$KVAF/build-npu-aiv-no-pull"

grep -E 'KVAF_ENABLE_AIV_BATCH_GET:BOOL|KVAF_ENABLE_AIV_BATCH_PUT:BOOL|KVAF_ENABLE_CPU_OFFLOAD:BOOL|KVAF_ENABLE_NPU_PULL:BOOL' "$BUILD/CMakeCache.txt"

cmake --build "$BUILD" --target kvaf_npu_runtime --parallel 8
```

若目标名或依赖图与当前 CMake 实际生成不一致，先通过 `cmake --build "$BUILD" --target help` 核对，不要猜测目标名。

### P1-B：修复 KVAF 测试源码命名空间

- 先核对 `kvaf_batch_get_device.h` 中常量的 namespace 定义。
- 仅修复两个测试源码中的符号引用。
- 不改变生产设备头文件的公开命名空间。
- 执行对应两个测试目标，再执行全量构建。
- 全量构建通过后执行 `ctest --test-dir "$BUILD" --output-on-failure`。

KVAF 如果属于外部依赖仓库，应将修复作为独立、可审查的 KVAF patch 处理；不要把依赖仓库的修复伪装成 KVIP Prefetch 功能提交。

### P1-C：完成 KVIP Host Contract 复测

当前分支的准确编译命令已记录在 P1-B 审计文档中。至少运行：

- `lifetchv2_prefetch_contract_test.cpp`
- `lifetchv2_prefetch_queue_ledger_model_test.cpp`
- `lifetchv2_queue_ledger_namespace_test.cpp`

三个测试全部编译并运行通过后，才能标记当前分支 Host Contract PASS。

### P1-D：CANN Device 编译与 Native OFF 验收

- 在目标 A5 / CANN 环境编译 V2 Kernel。
- Prefetch Disabled 下运行 Native Final Miss。
- 验证 Graph Replay 连续执行时 KVAF SQ/CQ Cursor 不被清零。
- 验证 WQE 数与 CQE 批次数的对应关系。
- 验证 SQ Ring Wrap、CQ Error、Timeout、Queue Poison 和 Host Lease 恢复。
- 对比修改前后的 Native OFF 正确性与性能；未通过前不允许发送 Prefetch WQE。

### P2：Prefetch Device Adapter

P1 Gate 通过后，按最小改动接入：

1. Prefetch 与 Final Miss 共用同一 Queue Cursor。
2. 增加有序 Batch Ledger，记录 Operation、Epoch / Generation、SQ/CQ 区间、Token / Slot 范围和状态。
3. Prefetch WQE 适配层只调用既有 `SubmitTerminalWqes()`。
4. Completion 适配层只调用既有 `DrainQueue()`。
5. CQ 成功后再推进 Prefetch Slot 可见状态；失败则按批次回滚 / 失效。
6. 显式保留 Final Fetch SQ / CQ Reserve。

### P3：Candidate / Progress 接入

- 先审计 `ScoreTopK` / `topk::LITopk` 的内部状态和 UB 生命周期。
- 设计稳定的增量 Snapshot / Export，不能把内部 16K Chunk 直接当作对外 Candidate ABI。
- 真实 Tile Progress 必须在 QLI 内部完成边界发布，不能伪造 Progress。
- Prefetch Slot 状态与现有 `pendingSlots` 分离。

### P4：NextGen 融合

当前 Prefetch Contract 锁定 main 的 Legacy `ScoreBindings=224 bytes`；NextGen 分支曾对 `ScoreBindings` 增加 `scoreTrace`，使结构变为 232 bytes。融合前必须确认扩展 ABI / sidecar 方案和 WorkPlan / Progress ABI。

Prefetch 分支不得自行修改 NextGen 的 `score_bindings.h`、`score.cpp` 或 Planner 核心文件。最终按四种组合分别验收：

- Native + Prefetch OFF
- Native + Prefetch ON
- NextGen + Prefetch OFF
- NextGen + Prefetch ON

## 11. 新会话启动时的首要检查

新会话接手时，不要假设本地工作树与本文档记录的远端 HEAD 一致。先执行：

```bash
KVIP=/home/z00945955/Fuse/gitcode_proj/worktrees/KVIP-lifetchv2-prefetch-dualpath-p0
KVAF=/home/z00945955/Fuse/gitcode_proj/worktrees/KVAF-lifetchv2-pinned-54b5fd0

echo "===== KVIP ====="
git -C "$KVIP" branch --show-current
git -C "$KVIP" rev-parse HEAD
git -C "$KVIP" status --short

echo "===== KVAF ====="
git -C "$KVAF" rev-parse HEAD
git -C "$KVAF" status --short

echo "===== KVAF BUILD CACHE ====="
grep -E 'KVAF_ENABLE_AIV_BATCH_GET:BOOL|KVAF_ENABLE_AIV_BATCH_PUT:BOOL|KVAF_ENABLE_CPU_OFFLOAD:BOOL|KVAF_ENABLE_NPU_PULL:BOOL' "$KVAF/build-npu-aiv-no-pull/CMakeCache.txt"
```

如果本地 HEAD 与远端记录不同，先判断是否需要同步；不要直接 reset、checkout 或覆盖工作树中的未提交修改。

## 12. 交接结论

当前最准确的阶段结论是：

> LIFetchV2 Prefetch P0 ABI Contract 和 P1 Queue Cursor 源码重构已提交到独立分支。P1 保留原 KVAF URMA WQE / CQ 协议和 Q0 单一提交者，尚未提交 Prefetch Device WQE。KVAF 当前使用 AIV Direct、关闭 CPU Offload / NPU Pull 的构建配置，Boost 不构成该配置的必要依赖；本轮全量构建因两个测试目标引用未限定的 `kvaf_device` 符号而失败。下一步先单独验证 KVAF 生产 Runtime，再修复测试源码并完成 Host / Device / A5 Native OFF Gate。Gate 全部通过之前，不接入生产 Prefetch Doorbell。

本文件是交接文档提交，不代表本轮完成了 KVAF 代码修复、Prefetch 生产接入或 A5 真机验收。


## 13. 交接后续更新：main-nextgen 集成分支已建立

2026-12-05 在阶段交接后，已建立独立集成分支：

- 集成分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 目标：`main-nextgen`
- 基线：`main-nextgen @ e04e0e322b9f27af110ddbb590acca60ed2b7e30`
- 当前 Draft PR：[#4](https://github.com/zxdgongjue-spec/KVIP/pull/4)
- 相对目标分支：最后核对为 Ahead 29 / Behind 0。

### 13.1 为什么不能直接合并本源分支

本 Prefetch 源分支从 main 基线分叉，`post_group.h` 仍保留旧的 `ScoreRow / OrderScoreRows / ScoreBoundary`。而 `main-nextgen` 已经采用 `WeightedScoreRow / OrderWeightedScoreRows / WeightedScoreBoundary`。

因此不能把源分支整支或整个 `post_group.h` 覆盖到 main-nextgen。集成分支只选择性移植 Queue Cursor 改动，并静态核对 Weighted Score 调度仍然存在。

### 13.2 已移植和新增的 P2 工作

集成分支目前包含：

- P0 `PrefetchBindingsExt` 独立 ABI Contract；
- P1 `QueueLedgerCursor` 及 Post Group 接入；
- P1 ABI / Queue Ledger / Namespace Host Tests；
- P2 Host-only Policy Oracle：候选去重、已映射 Slot 过滤、预算、FinalMiss SQ/CQ Reserve、Generation/Epoch 状态机和 Queue Poison；
- 统一四项 Host Contract 测试脚本：`tests/operators/lifetch/experiments/run_prefetch_host_contract.sh`；
- main-nextgen 集成审计文档。

已在隔离 C++17 Harness 对 P1/P2 的 source-matched Host 逻辑进行 smoke 验证；P2 结果为 `PREFETCH_P2_POLICY_MODEL_SMOKE_PASS`。这不代表目标分支四项仓库测试已在 A5 工作树复测，也不代表 CANN Device 编译通过。

### 13.3 当前状态与下一步

PR #4 仍为 Draft，未合并。没有 Prefetch Device WQE、真实 ScoreTopK Candidate Export、Tile Progress Producer、Resolver/Mapping Commit 或 Extended Host Launch 接入。

新会话首先进入集成分支工作树，执行：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_host_contract.sh
```

随后完成 KVAF Direct AIV Runtime 定向构建、CANN Device 编译和 A5 Native + Prefetch Disabled / Graph Replay / SQ-CQ 错误回归。全部通过后才进入 Prefetch Device Adapter 实现。最终目标仍是 `main-nextgen`，绝不直接合入 `main`。


## 14. 2026-12-05 最新进展：P0-P2 Host CI 已通过，进入 A5 Device Gate

### 14.1 main-nextgen 集成 PR

- 集成分支：`experiment/lifetchv2-main-nextgen-prefetch-p1`
- 目标：`main-nextgen`
- Draft PR：[PR #4](https://github.com/zxdgongjue-spec/KVIP/pull/4)
- 当前集成内容：P0 ABI Contract、P1 Queue Cursor、P2 Host Policy Oracle、Host Contract runner、A5 CANN Device build gate。
- 关键保护：`post_group.h` 仅选择性移植 Cursor，不回退 NextGen `WeightedScoreRow / OrderWeightedScoreRows / WeightedScoreBoundary`。

### 14.2 Host Contract CI 结果

GitHub Actions 已在集成分支最新相关代码上通过：

- 最新 PR Host CI：`47475140647`（PASS）
- 最新 Push Host CI：`47475137112`（PASS）
- 覆盖四项：P0 ABI、P1 Queue Ledger Model、Namespace include、P2 Policy Model。

第一轮 CI 发现 P2 测试漏传 `slotCapacity` 参数，已修复；后续 CI 全部通过。Host CI 只证明 Ubuntu C++17 Host Contract，不代表 CANN Device 编译或 A5 Runtime 通过。

### 14.3 A5 Gate 脚本

集成分支新增：

`tests/operators/lifetch/experiments/run_prefetch_p1_a5_gate.sh`

执行：

```bash
bash tests/operators/lifetch/experiments/run_prefetch_p1_a5_gate.sh
```

脚本会校验集成分支名，运行四项 Host Contract，并用 CANN 9.2.1 / `Ascend950DT_9582` 配置编译 `lifetchv2` Device Library。脚本显式检查每一步返回码，不启用 errexit/nounset/pipefail。

### 14.4 当前阻塞和功能边界

当前仍没有真实 Prefetch Device WQE。以下仍未实现：

- ScoreTopK 增量 Candidate Export / Tile Progress Producer；
- Prefetch Service lane；
- Candidate / Slot Reservation 与 FinalMiss 的真实共享策略；
- Prefetch WQE → CQ → Resolver → Mapping Commit；
- Extended Host Launch ABI / Workspace / Graph Replay Reset；
- Native / NextGen × Prefetch OFF/ON A5 回归和端到端性能验证。

### 14.5 下一步

先在 A5 使用独立 worktree 同步集成分支，执行 `run_prefetch_p1_a5_gate.sh`。通过后完成 Native + Prefetch Disabled、Graph Replay、SQ/CQ Error / Timeout 回归。P1 Gate 通过后，继续 P3 Candidate Export 与 Prefetch Service 的真实 Device 接入。

**PR #4 保持 Draft；禁止把当前 Host-only + Cursor scaffolding 宣称为完整 Prefetch，也不要在 CANN / A5 Gate 未通过前合入 main-nextgen。**
