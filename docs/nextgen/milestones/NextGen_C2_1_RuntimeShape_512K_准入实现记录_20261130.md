# NextGen C2.1：RuntimeShape 512K 专用准入实现记录

- 日期：2026-11-30
- 仓库：`zxdgongjue-spec/KVIP`
- 分支：`experiment/nextgen-v4-c2.1-varlen-protocol`
- C2 基线：`bea4ec98876d564ae26f7f113b89b358a4d61d6f`
- 本报告对应代码基线：`d8e3cffcfc316b67b6f3b32127fc3274e66247d8`
- SoC：Ascend950DT_9582
- CANN：9.2.1
- 状态：代码已提交；CPU/AscendC 构建待执行；NPU 正确性未验证

## 1. 本阶段目标

在不改变旧 Generic LI 默认准入的前提下，为 opt-in NextGen 增加独立的 B16/Q4 RuntimeShape 准入，使统一 H_cap 能够覆盖到 512K。

本阶段不分配 Mapping、incremental、score、resolver 或输出缓冲区；不接入 Python Forward；不代表 512K NPU 端到端能力已经通过。

## 2. 512K 相关源码审计结论

### 2.1 Finalize 分类按统一 H_cap 寻址

`op_kernel/indexer/staged_topk_classify.h` 中：
- `ClassifyTopkHalf()` 通过 `ctx->mapping + batch * history` 计算每个请求的 Mapping 基址。
- `token == UINT32_MAX` 被识别为 Padding，不访问 Mapping。
- `token >= history` 会写入错误标记。
- 因此 Global TopK 的 -1 sentinel 与 Finalize 分类之间存在明确的 Padding 协议。

`op_kernel/indexer/indexer_vector.h` 中：
- `EmitFinalClassification()` 检查 `resident > 131072`，不是 `history > 131072`。
- NextGen Finalize 固定 `resident=16384`，因此这个检查不会阻止 H_cap=512K。
- 分类的 Mapping 行跨度仍然是 RuntimeShape.history，要求 Host 分配和初始化与 H_cap 匹配的 Mapping 缓冲区。
- `FinalizeExternalTopK()` 要求 `resident=16384`、`topkCount=2048)，消费外部 Global TopK 输出。

### 2.2 Prefetch Bitmap Rank 已有大于 256K 的稀疏读取路径

`op_kernel/indexer/ranked_candidates.h::SelectBitmap()`：
- history <= 131072：直接 DMA 覆盖 Bitmap。
- history <= 262144：分成最多两个 131072 Token 块。
- history > 262144：调用 `GatherCoveredWords()`，只按当前 TopK 的 2048 个 Token ID 稀疏读取 Bitmap，避免将整个 History Bitmap 搬入 UB。

因此，当前文件没有把 Prefetch Bitmap Rank 硬限制在 256K；512K 进入稀疏 Gather 分支。

### 2.3 512K 还有专门的历史长度分支

`op_kernel/indexer/incremental_methods.h::ExportWindowCold()`：
- 当 `runtimeShape_.history >= 1<<18` 时，采用另一种 trace 记录位布局。
- 该条件是 trace 编码分支，不是长度拒绝条件。

### 2.4 Round Prepare 的 H 相关布局

`op_kernel/round_prepare.h`：
- Mapping 按 `batch * history` 作为请求行跨度。
- Full Reset 将 Mapping 分成 4 个 part；每个 part 的 chunk 为 `ceil(history/128)*32` 个 uint32。
- 当 history=512K 时，4 个 part 各覆盖 131072 Token。
- Coverage Bitmap 每个请求占 `ceil(history/256)*32` Bytes。
- `row->addresses` fallback 布局使用：
  - `prefix = 4*2048*6 + 1024 + 4*history*2`
  - `tail = history*8 + 8192*64 + 512`

这些是源码地址布局公式，不是实际 allocator 已经分配成功的证据。

## 3. 512K H_cap 的容量估算

以下按 Batch=16、H_cap=524288、uint32 Mapping、uint16 Score 计算。用于容量规划，不代表当前实现已完成分配。

| 缓冲/布局 | 计算方式 | 估算大小 |
|---|---|---:|
| Context Mapping | 16 × 524288 × 4 | 32 MiB |
| Coverage Bitmap | 16 × ceil(524288/256) × 32 | 1 MiB |
| Query Hits | 64 × 524288 / 8 | 4 MiB |
| Logical Score | 64 × 524288 × 2 | 64 MiB |
| Round Prepare Prefix + Tail | 16 × (prefix + tail) | 约 136.7 MiB |

其中 Prefix/Tail 公式：
- prefix = 4,244,480 Bytes/request
- tail = 4,719,104 Bytes/request
- 16 请求合计 143,417,344 Bytes，约 136.7 MiB。

注意：
- Score/Mapping/Resolver/row address 可能属于不同 workspace 或设备分配，不能简单相加后当作单个连续 Workspace。
- 还需要纳入 Candidate Score/Index、Global TopK 输出、DevicePlan、KVAF staging、Context、对齐和临时 scratch。
- Python/Host allocator 尚未接入，因此当前没有真实的总分配量或 HBM 峰值证据。

## 4. RuntimeShape 修改

文件：`include/runtime_shape.h`

### 4.1 旧路径保持不变

原 `PrepareShape()` 现在委托给共享几何函数，但历史长度上限仍为：

`history <= 210944`

Generic LI 默认准入没有扩大。

### 4.2 新增 NextGen 专用准入

新增：
- `PrepareShapeWithHistoryLimit()`
- `PrepareNextgenShape()`
- Host ABI：`kvip_nextgen_prepare_shape()`

NextGen 专用约束：
- Batch=16
- resident=16384
- indexHeads=32
- aicCount=32
- splitQ=1
- finalWorkers=4
- H_cap <= 524288
- 保留通用对齐、rounds、serviceAics、postGroups 等几何检查

该接口只生成/校验 RuntimeShape 派生字段，不分配任何设备内存。

### 4.3 Finalizer Host Wrapper

`kvip_nextgen_finalize_and_resolve()`：
- 不再要求 history 恰好等于 131072。
- 先复制输入 RuntimeShape，再调用 `PrepareNextgenShape()`。
- 要求重新准备后的完整 80-Byte RuntimeShape 与调用者传入结构逐字节一致。
- 保留 `upstream_validated==1`、workers 约束和 `prefetch_limit==0)。
- Local/Global 仍无 device-visible completion status，因此调用者必须先完成外部同步和结果验证。

这只是扩大 opt-in staged Finalizer 的几何准入，不是完成 HBM 分配或设备正确性验证。

## 5. 新增测试与构建门禁

CPU contract test 新增：
- Legacy PrepareShape 仍拒绝 512K。
- NextGen PrepareNextgenShape 接受 512K。
- NextGen PrepareNextgenShape 接受 128K 兼容配置。
- 拒绝超过 512K。
- 拒绝错误 Batch、Resident、Final Workers。

C2 unified build script 新增：
- 对 `kvip_nextgen_prepare_shape` 的导出符号检查。
- 纳入 runtime_shape.h、launch.cpp、nextgen_launch.cpp、api.h、NextGen Finalize 和 Planner/DevicePlan 源文件的 SHA256 manifest。
- 新 PASS 标记：`C2_1_UNIFIED_BUILD_PASS`。

## 6. 当前代码变化

相对 C2 基线，本分支已包含：
- variable-K_b DevicePlan Pack。
- 5 组 variable-K_b Planner/Pack CPU 场景。
- NextGen 专用 512K RuntimeShape 准入。
- staged Finalizer 对已准备 RuntimeShape 的一致性校验。
- CPU shape admission tests。
- unified build symbol gate。
- 两份阶段报告。

GitHub Compare：
- Base：`bea4ec98876d564ae26f7f113b89b358a4d61d6f`
- Head：`d8e3cffcfc316b67b6f3b32127fc3274e66247d8`
- ahead_by：17
- behind_by：0
- changed paths：12
- 未修改默认 LI Forward。

## 7. 验证状态

已确认：
- 所有上述变更已提交到独立 C2.1 分支。
- RuntimeShape ABI 仍为 80 Bytes。
- 旧 `kvip_prepare_shape` 的 210944 上限保留。
- 新 NextGen API 被 C2 unified build 脚本要求导出。
- H_cap=512K 的 Mapping/Bitmap/Score/row address 计算公式已从源码定位。

尚未验证：
- CPU 回归实际编译/执行结果。
- CANN 9.2.1 unified build。
- 512K Mapping/Score/Resolver 等缓冲真实分配。
- 512K NPU Finalize 分类。
- 512K Streaming Resolve/Fetch。
- Local/Global Completion Status。
- Python Forward 和完整端到端执行。

## 8. 目标机验证顺序

1. 运行 `run_nextgen_v4_b4_device_plan.sh`，确认 variable-K_b Pack 和 NextGen 512K shape CPU contract。
2. 运行 `run_nextgen_v4_c2_unified_build.sh`，确认 AArch64/CANN 9.2.1 编译和 `kvip_nextgen_prepare_shape` 符号。
3. 在 NPU 上先做 RuntimeShape/Context/Mapping 512K allocation smoke。
4. 单独运行 Finalize TopK-only，覆盖 512K、56 Query、Visible=0。
5. 验证 Streaming Resolve Update 的地址表、Mapping、Coverage 和输出缓冲。
6. 最后才连接 Score → Local → Global → Finalize → Resolve 的完整 eager 路径。

在上述验证通过前，不允许将 512K 标注为生产可用。


## 9. 后续测试审查修正（追加记录）

- 最新代码 Commit：`a4ec5f94fbb46b451c981d0e073abd4151833cc6`
- 修正文件：`tests/operators/lifetch/experiments/nextgen_v4_b4_device_plan.cpp`
- 修正原因：当 H_cap 大于所有请求 K_b 时，`H_cap - 256` 仍可能大于最大 K_b，是合法容量，不能无条件把它当作非法 H_cap。
- 当前测试仅在 `max(K_b) > H_cap - 256` 时执行“缩小 H_cap 后应拒绝”的负向用例；其他 H_cap > max(K_b) 场景保留为合法测试。
- 该修正只改变测试判定，不改变 DevicePlan、RuntimeShape 或设备端 ABI。
- 此修正尚未在目标机执行；CPU 回归仍为待验证状态。
