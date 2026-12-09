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
