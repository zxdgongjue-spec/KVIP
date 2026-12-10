# LIFetchV2 NextGen — Block Select B1 开发状态与交接报告

> 日期：2026-12-10  
> 当前阶段：**B1 源码审计完成；算法 Patch 尚未开始**  
> 文档性质：阶段性交接记录，不代表代码已修改、已编译或已通过设备验收。

## 1. 执行摘要

本阶段目标是在不改变原有 LIFetchV2 功能和 TopK 语义的前提下，优化 `LiTopKVF` 中 Kth 阈值确定之后的候选索引筛选（Block Select）路径，重点审视 GT / EQ 两条候选压缩路径是否存在可消除的重复输入扫描、重复加载和重复写回开销。

本轮已经完成：

1. 锁定 B1 审计工作树及基线 SHA。
2. 扫描历史实验工作树，区分既有 TopK cutoff / Prefilter 实验与本轮 B1 基线。
3. 从 `LiTopKVF` 还原 Histogram、Kth、GT、EQ、Value gather 的调用顺序。
4. 定位 GT / EQ 两条路径中的重复 Load、Arange、Compare、Squeeze、Unalign Store。
5. 还原 `LITopk<uint16_t>` 的主要 UB Buffer 偏移关系。
6. 从 CANN 9.2.1 头文件定位 `UnalignRegForStore`、`StoreUnAlignPost`、`ClearSpr` 等 API 声明和实现文件位置。
7. 提取 D9-A Prefilter-OFF / BS1 / miss10 的一份真实设备 timeline 数据。

尚未完成：

- 尚未确认 CANN 9.2.1 下 `UnalignRegForStore` 与 AR 特殊寄存器的完整状态语义。
- 尚未确认 `GetGatherTmpBufferSize` 对 `tmpIndexLocal` 的精确可用容量。
- 尚未实现 Single-Load / Dual-Predicate / Stable-Compaction 算法。
- 尚未修改 B1 任何算子源码。
- 尚未执行本轮新 Patch 的编译、正确性验证或设备性能验证。
- 尚未将算法优化合入 `main-nextgen`。

**当前准确状态：源码审计和优化设计准备完成，进入最小算法 Patch 设计前的最后两个约束确认点。**

## 2. 工作目标与边界

### 2.1 目标

优化 `LiTopKVF` 中 Kth 之后的候选索引筛选阶段：

- 降低 GT / EQ 两条路径重复读取输入的成本。
- 尽可能减少重复 `Arange`、Compare 和候选压缩操作。
- 保持 TopK 结果正确，尤其是阈值相等元素较多时的选择正确性。
- 以真实设备上的 Block Select 子阶段和完整 TopK 耗时作为验收依据。

### 2.2 本轮约束

| 约束 | 要求 |
|---|---|
| 原始 LIFetchV2 功能 | 不改变 |
| Histogram High / Low | 本轮不优化、不改动 |
| Find High Target Bin / Find Kth | 本轮不优化、不改动 |
| Prefilter | 本轮基线 OFF，不把既有 Prefilter 实验混入 B1 |
| TopK 语义 | 必须保持，特别是 GT 优先于 EQ 的候选选择语义 |
| Buffer / ABI | 未证明必要前不扩大、不改变既有布局 |
| 代码范围 | 优先限定在 VF Block Select helper，必要时才改调用封装 |
| 集成策略 | 先独立分支验证，再决定是否合入 `main-nextgen` |

不属于本轮：重新开发 Histogram / Kth、NextGen 动态分核、Planner 或 Prefetch；不将 cutoff Prefilter 实验分支直接合入 B1；不因编译环境问题扩大改动范围；不在缺少同条件数据时宣称性能已提升。

## 3. 基线、仓库与工作树

| 项目 | 当前记录 |
|---|---|
| 仓库 | `zxdgongjue-spec/KVIP` |
| 本地工作树 | `/home/z00945955/kvip_dynamic_validation/worktrees/KVIP-main-nextgen-block-select-b1-20261210` |
| 基线 HEAD | `01d85b6c4a59d8105ece591e0faf8c1811a3bdd4` |
| 基线提交说明 | Merge PR #12：PostGroup Second Slot LPT scheduling with RR default and BPR4/BPR8 support |
| 当前源码状态 | 审计记录中 `git status --short` 输出为空 |
| 远端集成基线 | `main-nextgen` |
| 本轮策略 | 不直接修改 `main-nextgen`；先在 B1 独立分支开发 |

B1 基线 SHA 已在远端仓库中确认存在。该 SHA 对应 PostGroup Second Slot LPT 合入提交。本轮 Block Select 优化必须在此基线上独立进行，不能把 PostGroup 或其他并行工作树的未提交改动混入。

此前源码扫描发现：

- `KVIP-main-nextgen-block-select-b0-20261210`
- `KVIP-main-nextgen-topk-cutoff-prefilter-20261209`

两者当时均处于 `a1c102f6c3fd8c4604edcfc2ef1c3109f4833f35`，已有 TopK cutoff / compact-candidate 相关提交；B0 工作树另有未提交修改，Prefilter 工作树也有未提交修改。这些代码属于此前的 cutoff / Prefilter 实验，不是本轮 B1 的干净基线。后续开发必须保持隔离，除非另行完成 Diff Review、正确性验证并明确决定复用。

## 4. 关键源码位置

主审计文件：

```text
csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/
  op_kernel/arch35/vf/common/vf_topk_16_gather.h
```

调用封装：

```text
csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/
  op_kernel/arch35/vf/quant_lightning_indexer_topk.h
```

相关调用入口：

```text
csrc/operators/lifetchv2/op_kernel/score_topk.h
```

本轮主攻 `vf_topk_16_gather.h` 中的 VF 实现。`quant_lightning_indexer_topk.h` 负责初始化 Buffer、调用 `LiTopKVF`，并在多轮 S2 场景下执行索引合并。

## 5. 已还原的调用链

`LiTopKVF` 对一个 `validLen` 输入执行 TopK，当前调用顺序为：

```text
HistogramsHighVFImpl
        |
        v
FindHighTargetBinVFImpl
        |
        v
HistogramsLowVFImpl
        |
        v
FindKthVFImpl
        |
        v
FindIdxGTOutputVFImpl
        |
        v
FindIdxEQOutputVFImpl
        |
        v
FindValueOutputVFImpl（ISOUTVALUE 时）
```

- Histogram High / Low 与 FindKth 用于确定 Kth 阈值。
- GT 路径筛选所有严格大于 Kth 的输入索引。
- EQ 路径筛选所有等于 Kth 的输入索引。
- `ISOUTVALUE` 打开时，再根据筛选出的索引 gather 对应 Value。

`LiTopKVF` 调用封装还存在单轮与多轮差异：

- `s2LoopNum == 1`：调用 `LiTopKVF<false>`，之后将临时索引 Cast 到最终输出。
- `s2LoopNum > 1`：调用 `LiTopKVF<true>`；首轮保存索引，后续轮次通过 `LiTopKGatherVF` 将本轮索引与历史索引合并。

因此，任何 Block Select 改动都必须同时覆盖单轮路径和多轮路径，不能只验证单个 `LiTopKVF` 调用而忽略后续 Gather。

## 6. GT / EQ 现有实现与重复工作

### 6.1 GT 路径

`FindIdxGTOutputVFImpl` 当前主要步骤：

1. 创建 B16 全量 Mask。
2. 清理 AR 特殊寄存器状态。
3. 创建 `UnalignRegForStore`。
4. 加载 Kth 阈值。
5. 对每个 128 元素向量执行 `Arange`。
6. 加载 128 个输入 Value。
7. 执行 `CMPMODE::GT`。
8. `Squeeze` 得到命中索引。
9. `StoreUnAlign` 写入压缩结果。
10. 循环结束后 `StoreUnAlignPost`。

### 6.2 EQ 路径

`FindIdxEQOutputVFImpl` 与 GT 路径结构基本相同，主要区别：

- 比较模式为 `CMPMODE::EQ`。
- 使用独立的 `UnalignRegForStore` 局部对象。
- 当前源码中没有与 GT 相同的 `ClearSpr<AR>()` 调用。
- 循环结束后同样调用 `StoreUnAlignPost`。

### 6.3 重复工作清单

| 操作 | GT | EQ | 是否重复 |
|---|---:|---:|---|
| Load 输入 Value | 1 次 | 1 次 | 是 |
| Arange Index | 1 次 | 1 次 | 是 |
| Compare | GT | EQ | 两种谓词均需计算 |
| Squeeze | 1 次 | 1 次 | 两条压缩路径 |
| StoreUnAlign | 1 条流 | 1 条流 | 两条写入路径 |
| StoreUnAlignPost | 1 次 | 1 次 | 两次收尾 |

这构成了本轮优化的主要机会：GT 和 EQ 对同一份输入分别扫描，产生重复 Load / Arange 和压缩开销。

## 7. 必须保护的 TopK 正确性约束

GT 与 EQ 当前按顺序调用。现有候选构造逻辑具有明确的优先级：

```text
所有 GT 候选
        +
所有 EQ 候选
```

严格大于 Kth 的元素必须优先于等于 Kth 的元素。当候选数量超过 TopK 输出容量时，不能让较早出现的 EQ 候选挤掉后续仍然存在的 GT 候选。

因此，以下简单改法不能直接接受：

```text
逐个 Block：
    写入本 Block 的 GT
    写入本 Block 的 EQ
```

这种方式会产生 `GT(block0), EQ(block0), GT(block1), EQ(block1), ...`，而不是 `GT(all blocks), EQ(all blocks)`。若下游只取前 TopK 个索引，交错写入可能改变实际选出的元素。

**任何融合方案都必须证明其输出顺序或等价选择规则仍能保证 TopK 正确，不能仅凭 GT / EQ 两个谓词互斥就认为可以直接合并。**

## 8. Buffer 布局审计结果

`LITopk<uint16_t>::InitBuffers` 当前可还原出以下偏移关系：

| Buffer | 来源 / 偏移 |
|---|---|
| `hisIndexLocal[0]` | `qliIndicesOut` |
| `hisIndexLocal[1]` | `qliSharedBuffer[0]` |
| `histogramsLocal` | `hisIndexLocal[1] + Align(qliTopKCount, 256)` |
| `idxHighLocal` | `histogramsLocal + 256` 个 uint32 |
| `idxLowLocal` | `idxHighLocal + 256` 个 uint32 |
| `nkValueLocal` | `idxLowLocal + 256` 个 uint32 |
| `tmpIndexLocal` | `nkValueLocal + 64` 个 uint32 后，ReinterpretCast 为 uint16 |

`GetSharedTmpBufferSize()` 通过以下 helper 计算总空间：

```cpp
liV2TopkCommon::GetGatherTmpBufferSize<
    uint16_t, liV2TopkCommon::B16_RADIX_BUFFER_NUM>(
        qliTopKCount, qliTrunkLength);
```

当前类默认值：

```cpp
qliTopKCount = 512U;
qliTrunkLength = 16384;
```

源码注释将 `tmpIndexLocal` 描述为每个 trunkLen + topK 的临时索引区域。

尚未确认：当前审计输出尚未包含 `GetGatherTmpBufferSize` 的完整实现，因此还不能给出 `tmpIndexLocal` 的精确字节容量、对齐余量和可复用空间范围。后续必须打开 helper 完整实现，并按实际参数计算起始地址、可用元素数、末尾对齐、可复用空间及双输出流方案所需空间。在这一步完成前，不允许通过扩大写入范围或假设存在空闲 UB 来实现融合。

## 9. CANN 9.2.1 Unalign / AR 审计

本轮已在以下 CANN 目录定位 API 声明和实现文件：

```text
/usr/local/Ascend/cann-9.2.1/include/ascendc/basic_api/interface/reg_compute/
```

已定位接口：

- `UnalignRegForStore`
- `StoreUnAlign`
- `StoreUnAlignPost`
- `ClearSpr`

头文件中 `UnalignRegForStore` 被定义为 `vector_align`。实现文件定位到：

```text
/usr/local/Ascend/cann-9.2.1/compiler/tikcpp/tikcfw/impl/reg_compute/
  kernel_reg_compute_datacopy_intf_impl.h

/usr/local/Ascend/cann-9.2.1/compiler/tikcpp/tikcfw/impl/reg_compute/dav_3510/
  kernel_reg_compute_datacopy_store_impl.h

/usr/local/Ascend/cann-9.2.1/compiler/tikcpp/tikcfw/impl/reg_compute/dav_3510/
  kernel_reg_compute_gather_mask_impl.h
```

当前源码观察到：

- GT 显式 `ClearSpr<AR>()`。
- EQ 未显式 `ClearSpr<AR>()`。
- GT 与 EQ 各自创建局部 `UnalignRegForStore` 对象。
- 两条路径都执行 `StoreUnAlignPost`。

**仅凭这些调用点还不足以断言 EQ 一定继承 GT 的 AR 状态，也不足以断言两个局部 `UnalignRegForStore` 可以独立维护两条并发压缩流。**

下一步必须查看 CANN 实现的具体函数体，重点确认：

1. `StoreUnAlign` 如何读取、更新 AR。
2. `StoreUnAlignPost` 是否清理或保留 AR。
3. `UnalignRegForStore` 对象本身保存哪些状态。
4. 带 `AddrReg` 的重载是否可以支持两条独立输出流。
5. 两个 `UnalignRegForStore` 对象在同一 VF 函数中交替使用是否安全。

在确认之前，不得把 GT / EQ 的两个 Unalign Store 直接合并或交错执行。

## 10. D9-A 真实设备数据记录

### 10.1 测试定位

```text
/tmp/lifetchv2-d9a-kth-stage-bs1-prefilter-off-20261210-r1/
  20261210_094222_41762_216840/cases/diagnose/miss10/case-b1/
    v2_timeline.json
```

已知测试条件：

| 项目 | 值 |
|---|---|
| 测试类型 | diagnose |
| Batch | BS1 |
| Miss | 10% |
| Prefilter | OFF |
| Visible Query | 4 个 Query 均为 131072 |
| Misses | 265 |
| Round | 1 |
| Timeline 单位 | ticks |

### 10.2 Timeline 阶段数据

| 字段 | ticks |
|---|---:|
| LI | 11086 |
| Dispatch | 7618 |
| TopK | 23646 |
| LIDU | 11661 |
| Post | 4930 |
| Published At | 58941 |

以上是 timeline `rows[0]` 中记录的阶段数据，单位均为 ticks。

### 10.3 TopK Detail 原始数据

`topk_detail_ticks`：

| Query | 分量 1 | 分量 2 | 分量 3 | 分量 4 |
|---|---:|---:|---:|---:|
| Q0 | 268 | 19631 | 1314 | 131 |
| Q1 | 266 | 19520 | 1311 | 132 |
| Q2 | 266 | 19651 | 1318 | 131 |
| Q3 | 270 | 19535 | 1329 | 137 |
| 平均 | 267.50 | 19584.25 | 1318.00 | 132.75 |

`topk_kth_stage_ticks`：

| Query | 分量 1 | 分量 2 | 分量 3 | 分量 4 |
|---|---:|---:|---:|---:|
| Q0 | 33 | 48 | 49 | 52 |
| Q1 | 33 | 48 | 48 | 55 |
| Q2 | 36 | 48 | 48 | 53 |
| Q3 | 32 | 48 | 48 | 55 |

### 10.4 数据解释限制

当前 timeline 输出只提供了数组值，没有提供 `topk_detail_ticks` 四个分量的字段名称或埋点映射。因此：

- `19584.25 ticks` 只能称为 `topk_detail_ticks` 第二分量的平均值。
- 在核对 `v2_bench.py` 埋点定义前，不能把该分量直接命名为 GT、EQ 或 Block Select。
- `topk_kth_stage_ticks` 也应先核对埋点映射，再解释四个分量。
- 当前只有一份 BS1 / miss10 diagnose 记录，不能作为稳定 P50 或完整性能结论。
- `rows[0].topk = 23646 ticks` 是 timeline 记录的 TopK 阶段耗时，不应与某个 detail 分量混为一谈。

**后续第一项数据工作是把 timeline 字段与 `v2_bench.py` 的计时写入位置一一对应，避免错误归因。**

## 11. 优化方向：候选方案与设计门槛

### 11.1 当前优化假设

候选方向为 **Single Input Load + Dual Predicate + Stable Compaction**：

- 尽可能减少 GT / EQ 对输入 Value 的重复加载；
- 同一轮输入处理同时得到 GT 与 EQ 判定；
- 保持 GT 全局优先、EQ 后置的输出语义；
- 不引入不可接受的 UB 临时空间或额外 Copy；
- 最终以完整 TopK 的净耗时判断是否值得采用。

### 11.2 不能直接落地的原因

虽然 GT / EQ 的输入扫描重复，但两条压缩流必须保持独立的全局顺序。当前还没有证明：

- 两条压缩流能否使用独立的 Store 状态；
- 是否需要两套独立的 AR / AddrReg 状态；
- 当前 `tmpIndexLocal` 是否容纳双流暂存；
- 双流写入后的合并是否会增加额外 UB 读写和同步成本。

### 11.3 候选实现路线

| 路线 | 思路 | 主要风险 |
|---|---|---|
| A. 单次 Load + 双 Predicate + 双流写入 | 同一输入向量计算 GT / EQ，再分别写入两个稳定输出流 | AR / Unalign 状态能否独立维护尚未确认 |
| B. 分 Block 暂存 + 稳定重排 | 每个 Block 分别压缩 GT / EQ，再按类别进行全局重排 | 需要额外 UB 空间和搬运 |
| C. `>= Kth` 单流压缩 | 先形成候选集，再处理 GT / EQ 优先级 | 不能直接保持 TopK 截断语义，必须先证明后续选择等价 |
| D. 保留双扫描，优化单条扫描内部开销 | 不改变输出结构，优化 Load / Arange / Squeeze / Store 排布 | 收益可能较小，但正确性风险最低 |

建议先验证 A 的可行性；若硬件状态或 UB 空间不支持，及时转向 D，不为追求“单次扫描”而引入复杂且不划算的重排。

## 12. 下一阶段开发计划

### P0：完成最后两项源码审计

1. 查看 `GetGatherTmpBufferSize` 完整实现，给出实际 Buffer 容量。
2. 查看 CANN 9.2.1 的 `StoreUnAlign` / `StoreUnAlignPost` / `ClearSpr` 实现。
3. 核对 `topk_detail_ticks` 与 `topk_kth_stage_ticks` 的埋点来源。
4. 明确 GT / EQ 全局稳定顺序是否是输出接口的硬约束，以及下游截断位置。

验收：形成明确的 Buffer 容量表、AR 状态说明和埋点映射表。

### P1：设计最小 Patch

1. 只修改 Block Select 相关 VF helper。
2. 不修改 Histogram / Kth。
3. 不修改 Prefetch / Planner / PostGroup。
4. 默认保留原始实现作为 fallback。
5. 如果新实现需要临时 Buffer，必须先给出空间证明。
6. 提交前完成 Patch Diff Review，确认没有修改无关文件。

验收：Patch 范围小、可回退、无 ABI 变化，原始路径可继续使用。

### P2：正确性验证

至少覆盖：

- 全部输入均大于 Kth；
- 全部输入均等于 Kth；
- 没有 GT；
- 没有 EQ；
- GT / EQ 混合；
- EQ 高密度；
- 大量重复值；
- 阈值在最小 / 最大边界；
- `validLen` 为完整 128 向量倍数；
- `validLen` 存在尾部不完整向量；
- 单轮 `s2LoopNum == 1`；
- 多轮 `s2LoopNum > 1`；
- `ISOUTVALUE` 开启和关闭。

验收要求：Value 集合正确、TopK 数量正确、GT 不被 EQ 挤出、索引不越界、多轮 Gather 正确、原始路径回归 PASS。

### P3：同条件性能对比

必须使用同一设备、同一 CANN / torch_npu 环境、同一输入、同一 Prefilter 配置和同一计时方式。

| 维度 | 测试值 |
|---|---|
| Batch | 1 / 2 / 4 / 8 / 16（按当前算子支持范围执行） |
| Miss | 5% / 10% / 20% |
| Prefilter | OFF |
| Visible | 固定同一组输入长度 |
| Warmup / Iterations | 与基线完全一致 |
| 对比项 | 原始 GT+EQ 与 B1 新实现 |

至少记录 GT / EQ 或融合 Block Select 独立耗时、TopK 阶段总耗时、完整算子耗时、P50 / P90、正确性、UB 使用变化，以及额外同步或 Copy。

只有当 Block Select 子阶段有收益，并且完整 TopK / 完整算子没有被额外开销抵消时，才接受 Patch。

### P4：合入决策

满足以下条件后再考虑合入 `main-nextgen`：

1. 正确性矩阵 PASS。
2. 原始 LIFetchV2 回归 PASS。
3. 同条件性能对比有稳定净收益。
4. Patch 只包含必要的 Block Select 改动。
5. Diff Review 通过。
6. 旧路径保留或有明确回退开关。

若收益不稳定或完整 TopK 无净收益，保留实验分支，不合入主干。

## 13. 当前状态总表

| 工作项 | 状态 | 说明 |
|---|---|---|
| B1 基线锁定 | 完成 | HEAD `01d85b6c...` |
| 工作树状态检查 | 完成 | 审计记录中无未提交修改 |
| 历史实验隔离 | 完成 | cutoff / Prefilter 实验不混入 B1 |
| LiTopKVF 调用链 | 完成 | Histogram → Kth → GT → EQ → Value |
| GT / EQ 重复操作定位 | 完成 | 两次 Load / Arange / Compare / Squeeze / Store |
| Buffer 偏移梳理 | 部分完成 | 偏移关系已还原，精确容量待 helper 审计 |
| CANN AR 状态审计 | 部分完成 | API / 实现文件已定位，函数体语义待确认 |
| Timeline 数据提取 | 完成 | D9-A BS1 / miss10 / Prefilter-OFF |
| Timeline 埋点映射 | 待完成 | 四分量尚未命名 |
| B1 算法 Patch | 未开始 | 尚未修改源码 |
| 编译 | 未执行 | 没有新 Patch |
| 设备正确性 | 未执行 | 没有新 Patch |
| 设备性能验收 | 未执行 | 现有一份 diagnose 数据不是新实现对比 |
| 合入 `main-nextgen` | 未开始 | 等待 P1–P3 验收 |

## 14. 下一位开发者接手顺序

请严格按以下顺序继续，避免重新扫描或扩大工作范围：

1. 进入 B1 工作树，确认 HEAD 和 `git status --short`。
2. 打开 `GetGatherTmpBufferSize` 的完整定义，计算 `tmpIndexLocal` 容量。
3. 打开 CANN 9.2.1 中 `kernel_reg_compute_datacopy_intf_impl.h` 和 `dav_3510/kernel_reg_compute_datacopy_store_impl.h` 的相关函数体，确认 AR / Unalign 状态语义。
4. 检查 `v2_bench.py` 中 `topk_detail_ticks`、`topk_kth_stage_ticks` 的写入位置，建立埋点映射。
5. 形成最小 Patch 设计，再进行 Diff Review。
6. 先跑正确性，再跑同条件设备性能，不要反过来。
7. 通过验收后再提交代码并评估合入。

不要重新研究 Histogram / Kth；不要直接合并 cutoff / Prefilter 实验；不要把 19584.25 ticks 未经埋点映射就称为 Block Select 耗时。

## 15. 交接结论

本轮已经把 Block Select 的关键代码路径、GT / EQ 重复操作、主要 Buffer 偏移和 D9-A 原始设备数据整理清楚。当前最大的技术不确定性不再是“优化哪里”，而是：

1. 双压缩流能否在当前 VF / AR 机制下安全且低成本地实现；
2. 现有 UB Buffer 是否足够支持稳定的 GT / EQ 分流；
3. 当前 timeline 的内部计时字段究竟对应哪些实际子阶段。

这三个问题确认后，即可进入最小 Patch 开发。开发策略应坚持：小范围修改、保留旧路径、先正确性后性能、只以同条件真实设备净收益决定是否合入。

---

## 附录 A：关键路径速查

```text
LiTopKVF
 ├─ HistogramsHighVFImpl
 ├─ FindHighTargetBinVFImpl
 ├─ HistogramsLowVFImpl
 ├─ FindKthVFImpl
 ├─ FindIdxGTOutputVFImpl
 ├─ FindIdxEQOutputVFImpl
 └─ FindValueOutputVFImpl [ISOUTVALUE]

LITopk<uint16_t>
 ├─ GetSharedTmpBufferSize
 ├─ Init
 ├─ InitBuffers
 ├─ LiTopKVF<false> [single S2 loop]
 └─ LiTopKVF<true> + LiTopKGatherVF [multi S2 loops]
```

## 附录 B：基线与数据位置

```text
B1 worktree:
/home/z00945955/kvip_dynamic_validation/worktrees/KVIP-main-nextgen-block-select-b1-20261210

Baseline HEAD:
01d85b6c4a59d8105ece591e0faf8c1811a3bdd4

D9-A timeline:
/tmp/lifetchv2-d9a-kth-stage-bs1-prefilter-off-20261210-r1/
  20261210_094222_41762_216840/cases/diagnose/miss10/case-b1/
    v2_timeline.json

CANN:
/usr/local/Ascend/cann-9.2.1

Python:
/usr/local/python3.12.13/bin/python3
```
