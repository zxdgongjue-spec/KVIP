# LIFetchV2 NextGen：TopK Block Select / T1 Cutoff Prefilter 阶段性进展

- 日期：2026-12-09
- 工作流：TopK Block Select 优化（hostIP-20）；T1 Cutoff Prefilter 代码级设计审计
- 独立分工：PostGroup 动态调度由另一会话（hostIP-16）负责
- 仓库：zxdgongjue-spec/KVIP
- 分支：experiment/main-nextgen-topk-cutoff-prefilter-20261209
- 本次提交父版本：a6fdb30b7b24f831b5b8a02db700b5ded3692601
- Worktree：/home/z00945955/kvip_dynamic_validation/worktrees/KVIP-main-nextgen-topk-cutoff-prefilter-20261209
- KVAF：固定 54b5fd0；CANN 9.2.1；Python 3.12.13；NPU device 4；服务端口 28889

> 本文是阶段状态快照。CPU Oracle 的候选量模型不是 NPU latency；worker elapsed 不是 kernel latency；N=1 的 bench 不能作为最终性能结论。

## 1. 目标与约束

针对变长序列优化 TopK Block Select，重点覆盖 Q1–Q4 长度差异、长短混合、Chunk 边界、cutoff tie 和不同候选密度。

约束：
- 不改变原始 row 布局和 Q lane 所有权。
- 不修改 Score 动态分核、PostGroup 调度、URMA/CQ、KVAF 或 ABI。
- 保留原生 TopK / legacy fallback。
- 不影响原有 LIFetchV2 功能。
- 不增加新的 Profiling 工具；使用已有测试入口和已有诊断输出。
- 每轮只改变一个阶段；先 correctness，再性能。

## 2. 当前源码基线

- HEAD：a6fdb30b7b24f831b5b8a02db700b5ded3692601
- 最近一次只读检查：git status --short 为空，git diff --check PASS。
- score_topk.h SHA256：38fdef7f160ac269ea160268b3fd5aac0c0bb8622fa3aa8cb0e9f2c834e2e56f，与 D9-A 备份一致。
- 被误认为 FindKth 实现文件的 quant_lightning_indexer_topk.h SHA256：605a6b9840b5e897790818ab285cc271f2c7a2f50120bb0d751c5eeaae926116，与备份一致。
- D9-A Patch 在断言阶段失败，未写入源码；trap 恢复后工作树 CLEAN。

## 3. 已确认的调用结构

文件：csrc/operators/lifetchv2/op_kernel/score_topk.h

- 单 Chunk：LiTopKVF<false>，随后 Cast 输出索引。
- 多 Chunk 首轮：LiTopKVF<true>，写入 History 双缓冲 Bank。
- 后续 Chunk：LiTopKVF<true> 后调用 LiTopKGatherVF 合并历史 TopK。
- timing[0] 对应 Select，timing[1] 对应 Gather/Merge。
- Prefilter 路径：LiTopKVF<true> → RemapCandidateIndexVFImpl → LiTopKGatherVF。
- 候选产生：CompactGTValueVFImpl、CompactGTOffsetVFImpl；读取 AR 之前存在 V_S 同步。

**低层源码路径校正：**
- score/attention/quant_lightning_indexer/op_kernel/arch35/vf/quant_lightning_indexer_topk.h 是 History bank / selector wrapper。
- 既有 T1.2 审计确认低层 16-bit selector/gather 实现在 csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/op_kernel/arch35/vf/common/vf_topk_16_gather.h，应从此文件追踪 kth threshold、GT/EQ extraction、Gather 和 Remap。
- 不要再将 quant_lightning_indexer_topk.h 当作 FindKth 低层实现文件。具体函数名以当前源码为准。

## 4. T1.2 CPU Oracle

Oracle 共 288 项 PASS：
- boundary lengths 72；
- tie ordering 30；
- random variable lengths 160；
- exact cutoff boundary 1 组（4 chunks，第二块候选数 100）；
- long variable lengths 15；
- mixed Query lengths 4：Q1=2176、Q2=16385、Q3=65537、Q4=131073；
- fallback equivalence 6。

候选量模型（selector elements，不是 cycles/latency）：

| Pattern | Full selector | Prefilter selector | 模型缩减 |
|---|---:|---:|---:|
| full16 | 145408 | 36864 | 74.65% |
| sixteen-values | 145408 | 19456 | 86.62% |
| constant-zero | 145408 | 16384 | 88.73% |
| descending | 34816 | 20480 | 41.18% |
| ascending | 90112 | 75776 | 15.91% |

Oracle 证明 CPU exact-index 模型、稳定顺序及 fallback 等价性；不证明 NPU 正确性或性能。

Cutoff 语义契约：K=2048，Chunk=16384，对齐粒度 256，score 为 unsigned uint16。历史 TopK 的 cutoff 为 c；当前 selector 先按输入顺序输出 GT，再按输入顺序输出 EQ，且 History 在 Current 前。因此候选条件为 score > c；候选保持原 Chunk 顺序；输入为 History[K] + Candidate[M] + zero padding to Align(M,256)。M=0 可保留 History。该证明依赖当前 GT/EQ 顺序和 History-before-Current 契约。

## 5. NPU 实验状态

| 实验 | 配置 | 结果 | 可得结论 |
|---|---|---|---|
| T1.3 build | CANN 9.2.1，仅构建 LIFetchV2 | PASS | 编译通过，不代表设备正确 |
| Prefilter ON BS1 | URMA/basic | FAIL：AIVEC 340，UB address unaligned；correctness 未完成 | 完整新路径不能进入性能评估 |
| Prefilter OFF BS1 | legacy fallback | PASS | 原生 fallback 基线可通过该 correctness |
| D1 | Score compaction ON；Offset/Remap OFF；Legacy TopK ON | Build PASS，BS1 correctness PASS | 局部诊断可运行，无性能结论 |
| D2 | Score + Offset compaction ON；Prefilter selector/Remap OFF；Legacy selector ON | Build PASS；BS4 变长 correctness PASS | 单次 bench fused 2513.90µs vs serial 1398.11µs，N=1，Gain=-79.81%；是性能警报，不是最终结论 |
| D3 | 完整 Prefilter BS1 | FAIL：AICore timeout/trap | 新路径仍不正确/不稳定 |
| D3 remap inactive-lane 变体 | Duplicate 初始化 compactIdx，并改 Sub mask | Build PASS；BS1 仍 AIVEC 340 | 此修改未解决 UB unaligned |
| D6 | Prefilter OFF BS1 复核 | Build PASS，correctness PASS | fallback 复核通过 |
| D7 | 执行 compaction 后强制 legacy fallback | Build PASS，BS1 correctness PASS | 只证明该诊断执行可通过；不证明压缩索引被正确消费 |
| D9-A | 尝试定位 FindKth patch | AssertionError；未写源码；恢复 PASS | Patch 锚点错误，尚未编译或运行 |

D2 输入长度：[131072, 100352, 65536, 24576]。D2 的 N=1 数据不能与其它轮次的 worker elapsed 混用。D7 的 31.4s 是 worker elapsed，不是 kernel latency。

## 6. 当前判断

### Cutoff Prefilter
CPU 语义模型通过，但完整 NPU 路径未通过 correctness，不能作为默认生产路径。D1/D2/D7 是局部或 fallback 诊断，不代表完整 Prefilter 已正确。

### TopK Block Select
需要先完成真实低层 selector 调用链审计，再分阶段隔离优化。必须把 Select 与 Gather/Merge 分开观察，不能混成一个 TopK 总耗时。

## 7. 下一步

### P0：只读完成真实低层调用链
从 vf_topk_16_gather.h 开始，追踪 LiTopKVF 到 kth threshold、GT/EQ extraction、FindValue/Gather、Remap 的真实调用关系、输入输出 index domain、同步和 UB 布局。

只读命令应在当前 WT 执行：先检查 HEAD/status/diff，再对 csrc/operators/lifetchv2/op_kernel 递归搜索 LiTopKVF、LiTopKGatherVF、FindKth、Histogram、FindIdxGT、FindIdxEQ、FindValue、Gather，以及相关 include。

### P1：D9 Select 阶段隔离
- D9-A：Histogram + FindKth；
- D9-B：GT/EQ Extraction；
- D9-C：FindValue/Gather；
- D9-D：Index Remap；
- D9-E：Global Gather/Merge。

每轮只增加一个阶段；保留原生 fallback；出现 AIVEC/AICore 错误立即停止扩展。

### P2：变长正确性与性能
优先 BS1、BS4 变长 [131072,100352,65536,24576]、Q1–Q4 不等长、tie/无候选/少候选/高候选密度、Chunk tail。correctness 通过后，使用既有 bench 入口做同条件、多次迭代对比。

### P3：联合验证
TopK Select 独立通过后，再与 hostIP-16 PostGroup 动态调度结果交叉评估。不要在 Select 诊断期间同时修改 Score、PostGroup、URMA/CQ。

## 8. 新会话接续要求

新会话先阅读本文，并检查 HEAD/status/diff。当前可直接接续任务是：**在 HEAD a6fdb30b7b24f831b5b8a02db700b5ded3692601 上，审计 vf_topk_16_gather.h 中真实 kth threshold 和 GT/EQ extraction 实现，再设计 D9-A。**

不得重放此前失败的 Patch；不得把 CPU Oracle 模型、worker elapsed 或 N=1 bench 当作 NPU 性能结论；不得在 TopK Select 会话修改 hostIP-16 的 PostGroup 调度。


---

## 14. 2026-12-10 Addendum：低层 Selector 审计与 D9-A 计时方案

### 14.1 当前仓库状态

- 仓库：`zxdgongjue-spec/KVIP`
- 分支：`experiment/main-nextgen-topk-cutoff-prefilter-20261209`
- 最近一次已验证的代码树基线（不含后续 docs-only 进展提交）：`564189585864cca4bf954f4ff14d00bcb8756f3d`
- 该代码树基线相对 `a6fdb30b7b24f831b5b8a02db700b5ded3692601` 没有算子源码修改；之后的分支提交仅更新本阶段交接文档。应用 D9-A 前应先 fast-forward 到远端分支最新 tip，再检查工作区和代码文件未被意外修改。
- 用户机器验证：分支已切换并与 origin 同步；`git status --short` 为空；低层 Selector 文件的工作树 hash 与 HEAD blob 一致。
- 环境基线仍为 KVAF `54b5fd0`、CANN 9.2.1、Python 3.12.13、NPU device 4。
- D7 compaction-only / forced-native-fallback / BS1：BUILD_RC=0、NPU_RC=0、RESTORE_RC=0，Correctness PASS。该报告的 serial/fused 样本数均为 0，故没有可用性能数据；31.4s 是 worker elapsed，不是 kernel latency。
- D9-A 先前 Patch 在 Python assertion 阶段失败；trap 恢复 PASS。没有进入编译和设备执行，不能将其记为 Selector 功能失败。

### 14.2 当前确认的真实调用链

低层 16-bit Selector 的实际实现文件是：

`csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/op_kernel/arch35/vf/common/vf_topk_16_gather.h`

调用层次：

1. `score_topk.h::ScoreTopK::Select` 负责 Chunk 读取、Ping-Pong staging、cutoff 判断和 Selector 输入准备。
2. `quant_lightning_indexer_topk.h::LITopk<uint16_t>` 负责 History 双缓冲、Selector 调用和历史 TopK 合并。
3. `vf_topk_16_gather.h::LiTopKVF` 执行 kth threshold 和 Index Extraction。
4. `LiTopKGatherVF` 将本 Chunk 结果映射为历史/全局 Index。

`LiTopKVF` 内部真实阶段顺序：

| 顺序 | 函数 | 职责 |
|---|---|---|
| 1 | `HistogramsHighVFImpl` | 扫描输入，统计高 8 bit Histogram |
| 2 | `FindHighTargetBinVFImpl` | 从高位 Histogram 定位目标桶 |
| 3 | `HistogramsLowVFImpl` | 扫描输入，统计目标高位桶内低 8 bit Histogram |
| 4 | `FindKthVFImpl` | 从低位 Histogram 确定 kth value |
| 5 | `FindIdxGTOutputVFImpl` | 按输入顺序输出 score > kth 的 Index |
| 6 | `FindIdxEQOutputVFImpl` | 按输入顺序追加 score == kth 的 Index |
| 7 | `FindValueOutputVFImpl` | 仅 `ISOUTVALUE=true` 时 gather TopK Value |

GT/EQ 状态契约必须保留：GT 显式 `ClearSpr<AR>()`；EQ 不再清 AR，而是延续 GT 的追加位置。两个阶段都使用 `Squeeze<STORE_REG>`、`StoreUnAlign` 和 `StoreUnAlignPost`。D9-A 不改 GT/EQ，不在二者之间增加 AR 清零，也不改变输出顺序。

### 14.3 现有计时链与发现的问题

当前粗粒度计时已经存在，不需要重建：

- `ScoreTopK::Select` 的 `timing[0]`：Chunk Load / 等待及相关准备。
- 它把 `timing + 1` 传给 `LITopk`。
- `LITopk::operator()` 的内部 `timing[0]`：Selector；内部 `timing[1]`：History Gather/Merge。
- `post_group.h` 将三个外层槽写入 `PostTrace` 的 `topkLoad`、`topkSelect`、`topkMerge`；另有 `topkWrite`。
- `PostTrace` 当前为 16 个 uint64，`alignas(128)`，大小 128 bytes；`topkDetail` 位于 word 15。
- `v2_bench.py` 已有单独 TopK Diagnostic Replay：trace tensor 当前形状为 `(batch, QUERIES, 16))，在单独 replay 前将 word 15 设为 1，读取 word 9:13 作为 Load / Select / Merge / Write。

**重要计时语义差异：**

- 原生路径的粗粒度 `topkMerge` 只包围 `LiTopKGatherVF`。
- Prefilter 路径的粗粒度 `topkMerge` 包围 `RemapCandidateIndexVFImpl + LiTopKGatherVF`。

所以两种路径的 `topkMerge` 不能直接视为同一个纯 History Gather 指标。后续 D9-D/E 必须把 Remap 与 History Gather 分开，但保留原粗粒度字段以便历史数据兼容。

### 14.4 D9-A：只测 Histogram + kth threshold

D9-A 按原阶段计划保持最小范围，只增加以下四个内部计时：

1. `hist_high`：`HistogramsHighVFImpl`
2. `find_high_bin`：`FindHighTargetBinVFImpl`
3. `hist_low`：`HistogramsLowVFImpl`
4. `find_kth`：`FindKthVFImpl`

暂不测 GT/EQ、FindValue、Remap、History Gather，也不修改任何 TopK 算法或候选语义。

建议的数据流：

- 仅在现有 `topkDetail` 开启时传入可选的 detail timing 指针。
- 复用 `LITopk` 已有的 `timing + 1` 传递关系；四个新槽位从外层 `topkTicks[3:7]` 开始。
- `PostTrace` 在原有 16 个字段后增加四个 uint64 字段，依次对应上述四个阶段。
- 因 `PostTrace` 保持 `alignas(128)`，20 个 uint64 字段会使结构体大小向上取整到 256 bytes；因此 Python trace tensor 必须从 16 words 改为 32 words，不能只改成 20 words。
- 保持 word 15 的 `topkDetail` 开关不变；新计时结果位于 word 16:20。
- 保留原 `topk_detail_ticks = q[9:13]`，另增独立的 `topk_kth_stage_ticks = q[16:20]`，不改变既有 JSON 字段含义。
- 更新 `diagnostics.py`，对四个阶段分别输出非零样本的 median / max；没有执行的阶段显示 N/A，不把未执行的 0 当作有效样本。

需要同步审计的文件：

| 文件 | D9-A 修改 |
|---|---|
| `include/score_bindings.h` | PostTrace 增加四个字段，更新 sizeof static_assert |
| `op_kernel/.../vf_topk_16_gather.h` | LiTopKVF 增加可选计时指针，只包围四个目标函数 |
| `op_kernel/.../quant_lightning_indexer_topk.h` | 在 operator 和 Prefilter 两条 Selector 调用路径传递 detail 指针 |
| `op_kernel/post_group.h` | topkTicks 从 3 槽扩为 7 槽，并回填四个 PostTrace 字段 |
| `tests/operators/lifetch/support/v2_bench.py` | trace shape 16 → 32；解析 word 16:20 |
| `tests/operators/lifetch/support/diagnostics.py` | 输出四阶段统计 |

`ScoreBindings` 本身不增加字段，kernel launch 参数布局不变；但可选 PostTrace 的内部记录 stride 和诊断 tensor shape 必须同步扩展。不得只扩大 C++ 结构体而遗漏 Python tensor 分配。

### 14.5 诊断计时的解释边界

VF 函数中的向量操作可能尚未在标量读取 cycle counter 前完成。若要得到阶段完成时间，阶段边界必须使用适当的 pipe synchronization。D9-A 仅在独立 Diagnostic Replay 中启用阶段同步和计时：

- 正式 Graph 的测量和执行路径不启用 detail timing。
- 诊断阶段计时包含阶段完成同步开销。
- 四阶段时间用于识别 Histogram / kth 的相对成本，不应简单相加后当成原始 Selector latency。
- 同一轮仍保留原粗粒度 `topkSelect`，但带阶段屏障的诊断 replay，其粗粒度 Select 不用于与未插桩正式 Graph 做绝对性能比较。
- 必须确认阶段屏障不会改变 AR、GT/EQ 追加状态或 UB 可见性；D9-A 不触碰 GT/EQ，但仍需设备 correctness 回归。

### 14.6 D9-A 验收门

1. 源码 guard：先同步远端分支最新 tip，确认工作树干净；确认六个目标源码/测试文件相对代码树基线 `564189585864cca4bf954f4ff14d00bcb8756f3d` 没有非预期修改。
2. 只修改上表六个文件，不改 Score 分核、PostGroup 调度算法、Prefetch、URMA、KVAF。
3. CANN 9.2.1 仅构建 LIFetchV2。
4. 先跑 BS1、visible length > 2048 的 correctness；再跑 BS4 多 Chunk 变长 correctness。
5. 运行已有 level-3 Diagnostic Replay，确认四个阶段字段有合法值，且不同 Q 的 trace stride 无错位。
6. 对照未插桩正式 Graph，确认正式 timing 数据没有被诊断阶段屏障污染。
7. 任一 AIVEC/AICore/UB/AR 错误立即停止，不进入 D9-B。

D9-A 完成后再依次执行 D9-B（GT/EQ）、D9-C（FindValue）、D9-D（Remap）、D9-E（History Gather）。每一阶段独立 patch、独立 correctness gate。

### 14.7 当前接续点

**当前状态：低层调用链和现有计时通道已确认；D9-A 的目标函数、数据槽和诊断 replay 入口已明确；尚未实施 D9-A 计时 patch。**

下一步不是重试旧的 assertion patch，也不是修改 TopK 算法，而是在同步远端文档提交后、保持代码树基线 `564189585864cca4bf954f4ff14d00bcb8756f3d` 不变的前提下，实施上述四阶段诊断计时，并首先审计 `PostTrace` 结构体扩容与 Python trace stride 的一致性。

本节为 2026-12-10 状态更新；若与前文中的旧 HEAD / “D9-A 尚待低层调用链审计”描述冲突，以本节当前状态为准。
