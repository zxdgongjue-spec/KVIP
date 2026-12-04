# LIFetchV2 P1-C 阶段总结：迁移策略、动态分核工作量模型与验证计划

- 日期：2026-12-04
- 仓库：zxdgongjue-spec/KVIP
- 分支：experiment/lifetchv2-nextgen-dynamic-integration
- 本轮验证源码 HEAD：655f29a9ad19abbf7ef5b84cd267805913f6c731
- 配套审计文档：docs/nextgen/milestones/NEXTGEN_LIFETCHV2_P1_SCORE_WORKLOAD_AUDIT_20261204.md
- 当前结论：CPU 侧 P1-C 前置检查通过；A5 CANN 环境初始化失败，Q1～Q4 真机 Profiling 尚未形成有效结果。

---

## 1. 本阶段结论

本阶段不是推翻原有动态分核思路，而是把“按工作量分核”从单一 S2 Tile 工作量估计，推进到能够识别 QLI 实际 AIC/AIV 计算差异的工作量建模。

需要严格区分三个层次：

1. **动态分核目标不变**：根据 Batch 中请求的实际计算工作量分配 Score AIC，减少不同请求长度造成的核间长尾。
2. **工作量代理模型升级**：原有 Tile-only 模型不区分 Active Q；新增的 Q-weighted Tile 模型用 activeQ × S2Tiles 估算第一阶工作量。
3. **最终 Cost Model 尚未定型**：QLI 的 AIC 与 AIV 工作量并不随 Q 线性同步变化，必须分别测量 AIC、AIV Lane 0、AIV Lane 1，再校准候选分核策略。

**当前生产调度仍是原有 Tile-only 路径。Q-weighted 调度目前只是 CPU Oracle 中的隔离候选，并未接入生产 Score Producer / Post Consumer。P1-C 新增的是可选诊断计时，不是生产调度切换。**

本轮 CPU Oracle 的 modeled_max_core_work_reduction_pct=33.33 是整数调度模型结果，不是 NPU Kernel 加速率、TPOT 收益或吞吐提升。

---

## 2. 当前验证状态

| 项目 | 本轮结果 | 说明 |
|---|---|---|
| Git 同步 | PASS | git pull --ff-only 成功 |
| 源码 HEAD | PASS | 与预期 655f29a9... 一致 |
| Worktree | PASS | 同步前后无本地未提交修改 |
| Ready ABI 检查 | PASS | kReadyWords=16 |
| C++ 严格编译 | PASS | -std=c++17 -O2 -Wall -Wextra -Werror |
| CPU Weighted Score Oracle | PASS | tests=6、random_cases=2000 |
| Uniform-Q Parity | PASS | uniform_q_cases=512 |
| Producer/Consumer Ready Mask | PASS | ready_mask_cases=2000 |
| Python 语法检查 | PASS | 三个 Python 文件 py_compile 成功 |
| Score Profile Contract | PASS | LIFETCHV2_SCORE_PROFILE_CONTRACT_PASS |
| CANN 环境初始化 | FAIL | source "$CANN/set_env.sh" 实际展开为 /set_env.sh |
| A5 Q1/Q2/Q3/Q4 Profiling | 未完成 | 四个命令均返回 RC=1，不能视为有效设备测试 |

### 2.1 本轮 CPU Oracle 的实际输出

    LIFETCHV2_WEIGHTED_SCORE_ORACLE_PASS

    Model: activeQ * ceil(min(keyLength, history) / 128)
    Alignment: 16 S2 tiles; bias phase: 8, 0, 15
    Geometry: B=16, batchPerRound=16, cubeCores=32, postAivs=16

    current_tile_only:
      total_q_tiles=35024
      max_cumulative_core_work=1728
      mean_per_cube=1094.5
      max/mean=1.579

    candidate_q_weighted:
      total_q_tiles=35024
      max_cumulative_core_work=1152
      mean_per_cube=1094.5
      max/mean=1.053

    modeled_max_core_work_reduction_pct=33.33

    NOTE: This is an integer scheduling oracle, not measured NPU latency.
    PASS tests=6 random_cases=2000 uniform_q_cases=512 ready_mask_cases=2000

解释：

- 两种策略覆盖的总 Q-weighted 工作量相同。
- 在该固定混合 Q 样例中，候选策略的最大累计核工作量从 1728 降至 1152。
- 这说明候选切分在该整数模型中更均衡。
- 这不证明真实 AIC/AIV 耗时按相同比例下降，也不证明端到端性能提升 33.33%。

### 2.2 本轮 A5 失败原因

执行命令：

    source "$CANN/set_env.sh"

报错：

    bash: /set_env.sh: No such file or directory

说明当前 Shell 的 CANN 变量为空。由于脚本使用 set +e，初始化失败后仍继续运行了 Q1～Q4 命令，因此四个 RC=1 不能直接归因于算子实现。

**当前不能下结论说 P1-C Kernel 编译失败、AIC/AIV Trace 失败或 QLI 正确性失败。** 必须先找到本机真实 CANN 9.2.1 安装目录，正确加载环境，再检查四份日志。

---

## 3. 原有 Tile-only 分核策略是什么

### 3.1 原始工作量

每个请求先按 128 Token 计算一个 S2 Tile：

    tiles[i] = ceil(min(keyLength[i], history) / 128)

当前原始调度主要按 tiles[i] 排序和切分：

1. 按请求 S2 Tile 数量稳定升序排列。
2. 将排序后的请求 Tile 拼接成一个全局 Tile 坐标。
3. 按本轮可用 Score AIC 数量均分全局 Tile 坐标。
4. 将全局切分位置映射回请求内的 Tile 边界。
5. 内部边界保持 16 Tile 对齐，即 2048 Token；沿用轮次偏置 8 / 0 / 15。
6. Score Producer 发布 Ready，Post Consumer 根据同一套 Tile-only 规则重建 Producer Mask。

该策略解决了不同 S2 长度造成的部分负载不均衡，但它把不同 Active Q 的请求近似看成相同单位 Tile 工作量。

### 3.2 必须保留的 Round/Core 资源约束

当前 V2 的资源规则不是每轮完全相同：

- 最大 Batch：32。
- Score Tile：128 Token。
- Score 内部切分对齐：16 Tile。
- batchPerRound 将 Batch 划分为连续请求组。
- postAivs 必须至少为 4、能被 4 整除，且小于两倍 Cube Core 数。
- reservedAic = postAivs / 2。
- Round 0：全部 Cube Core 参与 Score。
- 后续 Round：预留 reservedAic 对应的 Score AIC 资源给 Post。
- Post AIV 从 FirstPostVector() 对应位置开始执行。

新的 Planner 必须沿用这些资源约束，不能把所有 Round 都当成相同的 Score AIC 预算。

---

## 4. 动态分核工作量模型发生了什么变化

### 4.1 新增的第一阶工作量代理

候选模型为：

    tiles[i] = ceil(min(keyLength[i], history) / 128)
    work[i] = activeQ[i] * tiles[i]

其中 activeQ 来自 QLI 实际使用的 queryLengths / actualSeqLengthsQ，并按 Q4 上限截断。

这意味着：

- 相同 S2 长度下，Q4 请求的第一阶工作量约为 Q1 请求的 4 倍。
- 长度较短但 Active Q 较多的请求，不应仅凭 S2 Tile 数量被认为工作量很小。
- Q=0 的请求没有 Score 工作，不应被分配 Score Tile，也不应让 Post 等待不存在的 Score Producer。

### 4.2 候选分核流程

1. 对每个请求计算 tiles[i]。
2. 从 queryLengths 取得 activeQ[i]，按 0～4 截断。
3. 计算 work[i] = activeQ[i] × tiles[i]。
4. 按 work[i] 稳定升序排列，相同工作量保持原请求顺序。
5. 将排序后的 Q-weighted 工作量拼成全局坐标。
6. 按本轮 Score AIC 预算均分全局工作量。
7. 将加权切分点映射回请求的 Tile 边界：

    tileOffset = floor((weightedCut - rowStartWork) / activeQ)

8. 应用现有 16 Tile 对齐与轮次偏置 8 / 0 / 15。
9. 将每个请求的 Tile 范围交给对应 Score AIC。

Q=0 或 Tile 数为 0 时，不生成 Score 范围。

### 4.3 这个变化不等于最终 Cost Model 已经确定

activeQ × tiles 只是第一阶工作量代理，不是精确设备耗时。它没有表达：

- AIC MMAD M 维度的对齐台阶；
- AIV 两个 Lane 的不对称分工；
- 每次 ScoreRange 的固定调用和同步成本；
- 16 Tile 边界对齐造成的实际工作量偏差；
- HBM、Key Page、Scale DMA 等访存行为；
- 不同 Core 的关键路径与尾部等待。

因此，不能把 activeQ 直接作为最终 AIC/AIV 的统一线性权重。

---

## 5. 为什么必须分别建立 AIC 和 AIV Cost Model

### 5.1 AIC：Cube MMAD 的实际 M 维度

当前 Arch35 QLI 的几何关系：

- gSize = 32
- 原始 Active M：activeQ × 32
- Cube 路径先按 2 × gSize 做对齐，再按 BLOCK_CUBE=16 做 MMAD M 对齐。

对应关系：

| Active Q | 原始 M | 实际 MMAD M |
|---:|---:|---:|
| Q1 | 32 | 64 |
| Q2 | 64 | 64 |
| Q3 | 96 | 128 |
| Q4 | 128 | 128 |

所以 Q1/Q2 的 AIC 几何规模接近，Q3/Q4 的 AIC 几何规模接近。它不是简单的 Q1:Q2:Q3:Q4 = 1:2:3:4。

### 5.2 AIV：两个 Vector Lane 的实际行分配

AIV 的 Query 行分配为：

| Active Q | AIV Lane 0 | AIV Lane 1 |
|---:|---:|---:|
| Q1 | 1 | 0 |
| Q2 | 1 | 1 |
| Q3 | 2 | 1 |
| Q4 | 2 | 2 |

因此：

- Q1 只有一个 AIV Lane 承担有效 Query 行。
- Q2 两个 Lane 各承担一行。
- Q3 两个 Lane 分别承担两行和一行。
- Q4 两个 Lane 各承担两行。

AIC 的几何台阶与 AIV 的 Lane 工作量分布并不相同。

### 5.3 后续 Cost Model 的方向

必须分别统计：

- AIC：ScoreRange ticks、assigned S2 tile count、ScoreRange call count、per-core P50/P90/P99/max。
- AIV Lane 0：ScoreRange ticks、assigned S2 tile count、per-lane P50/P90/P99/max。
- AIV Lane 1：ScoreRange ticks、assigned S2 tile count、per-lane P50/P90/P99/max。

最终候选成本应以 AIC 与两个 AIV Lane 的实际关键路径为依据，并纳入固定调用开销、同步等待、对齐和访存因素。不能在缺少实测数据时提前指定最终公式。

当前 Trace 区间包含 QLI 内部跨核同步与 Pipeline 等待，不是纯 MMAD 或纯 Vector 指令执行时间。

**当前 JSON 将 clock_alignment_verified 标为 false。** 在确认 AIC/AIV GetSystemCycle 时钟域和频率对齐之前，只比较各自引擎内部的耗时分布，不得通过 HTML 时间轴的绝对位置推断跨引擎重叠。

---

## 6. 迁移策略：双路径并存，不破坏原有功能

### 6.1 目标架构

    LIFetchV2 统一入口
             |
       参数合法性检查
             |
       +-----+------+
       |            |
    NATIVE       NEXTGEN
   Tile-only     Dynamic
       |            |
   原有 Score    新工作量模型/Planner
   原有 Ready    新 Producer 分片
   原有 Post     配套 Consumer Mask
       |            |
       +-----+------+
             |
       统一结果与状态语义

初期默认使用 NATIVE。NEXTGEN 只在显式实验开关下启用。AUTO 只能在两条路径均通过正确性、性能和边界验证后引入。

### 6.2 必须遵守的迁移原则

**原则一：旧路径是回退基线。**

- 保留原有 Tile-only 排序和切分逻辑。
- 不因 NextGen 的诊断需求扩大原 Ready 记录。
- 原路径出现任何正确性或性能回退，都应停止切换。

**原则二：Producer 与 Consumer 必须成对迁移。**

Score Producer 在 score.cpp 中产生 Ready；Post Consumer 在 post_group.h::RunPost 中重建 Producer Mask。

两者必须使用完全相同的请求排序、Round 资源预算、Tile 边界、Q=0 规则和 Ready Producer Mask。

只修改 Producer 会使 Consumer 等待错误的 Ready 标志，造成死等或同步错误。

**原则三：保留原有资源与同步契约。**

- Round 0 全 Cube Core 参与 Score。
- 后续 Round 继续预留 Post 资源。
- 原 Ready 记录仍为 16 个 uint64。
- 原 ReadyWord 步长和 Reset 范围不变。
- 旧路径的 Ready/同步协议不被 NextGen 私自重定义。

**原则四：ABI 变化必须显式审计。**

P1-C 在内部 ScoreBindings 尾部增加可选 scoreTrace 指针：

- 原有字段偏移不变；
- 导出的 lifetch_v2_launch 函数签名不变；
- 正常运行传空指针；
- 诊断运行才分配 Sidecar。

这是内部绑定载荷扩展，不应误称为“完全没有 ABI 变化”。Host 绑定打包与 Kernel 读取必须使用同一布局，并通过严格编译和真机运行验证。

**原则五：诊断代码不能成为生产性能负担。**

- 正常 Graph Replay：postTrace=0、scoreTrace=0。
- 不分配 ScoreTrace Sidecar。
- 不执行 AIC 时间戳读写。
- 仍需与旧基线做相同输入的非诊断 Graph Replay 对比，确认没有可重复的性能回退。

**原则六：Prefetch 与当前 Planner 工作流解耦。**

当前会话聚焦动态分核工作量模型、AIC/AIV Cost Model、General Candidate Ranking、Host Planner 和调度开销审计。

Prefetch Service/CQ/Resolver 协议复用与接入由并行研发会话推进。两条工作流通过明确接口和阶段文档协作，不同时改动同一套调度逻辑、ABI 或同步状态。

---

## 7. P1-C 代码实现边界

本轮 P1-C 增加的是测量能力，不是调度替换：

1. Ready 保持原有 16-word 记录。
2. AIV 计时和 Tile 范围写入原 Ready 的现有字段。
3. AIC 计时和 Tile 范围写入独立 scoreTrace Sidecar。
4. 每个 AIC 使用独立 128-byte Cache Line。
5. Sidecar 仅在诊断 Replay 分配。
6. v2_bench.py 汇总 AIC、AIV Lane 0、AIV Lane 1 的 P50/P90/P99/max 和 ticks-per-tile。
7. Q1/Q2/Q3 增加 Native QLI TopK 分数集合对照；Q4 保留完整 Native 串行参考。

正确性对照使用 TopK 分数集合而不是强制要求 ID 完全相同，避免 TopK 截断位置存在并列分数时误报。

---

## 8. 后续验收路线

### P1-C：完成真机 Cost Model 数据采集

前置：
- CANN 9.2.1 环境正确加载；
- LIFetchV2 CANN 库成功构建；
- Q1/Q2/Q3/Q4 诊断 Replay 成功；
- native_qli_topk_parity=PASS；
- AIC、AIV Lane 0、AIV Lane 1 统计非空。

验收：
- 每类 Q 至少获得有效重复样本；
- 比较 P50/P90/P99/max；
- 统计每 Tile 成本和每次 ScoreRange 固定开销；
- 检查不同 S2 长度与 Tile 对齐边界；
- 不跨未对齐的时钟域推断 AIC/AIV overlap。

### P2：General Candidate Ranking

- Native Tile-only 永远保留为 Candidate 0。
- Q-weighted 作为一个候选，不预设其必然最优。
- 增加对 AIC/AIV 几何、Lane 不均衡、固定调用开销和对齐损失的建模。
- 对多个候选使用校准后的 Cost Model 排序。
- 在 Holdout 数据上验证，防止只对拟合样本有效。

### P3：受控生产接入

- 同时接入 Score Producer 和 Post Consumer。
- 保留 NATIVE / NEXTGEN 两条路径。
- 验证 Q=0、Q1～Q4、混合 Q、短长序列边界和多 Round。
- Eager 正确性、Graph Replay 正确性、BS16 与 BS4 回归。
- 比较 Kernel P50/P90/P99、端到端 TPOT、Host Planner、H2D、HBM 和稳定性。
- 通过后才逐步扩大 NextGen 覆盖范围。

### P4：AUTO 策略

只有在 P3 通过后才考虑：
- 根据输入工作量和合法性选择路径；
- 小序列、低收益场景优先走 Native；
- 动态分核不满足约束时安全回退；
- 明确回退条件并记录选择原因。

---

## 9. 当前 A5 环境阻塞的处理

先不要重复运行 Q1～Q4。先确认 CANN 目录：

    echo "CANN=[$CANN]"
    echo "ASCEND_HOME_PATH=[$ASCEND_HOME_PATH]"

    for p in \
      /usr/local/Ascend/ascend-toolkit/latest \
      /usr/local/Ascend/ascend-toolkit/9.2.1 \
      /usr/local/Ascend/cann/latest \
      /opt/Ascend/ascend-toolkit/latest
    do
      if [ -f "$p/set_env.sh" ]; then
        echo "FOUND_CANN_ENV=$p/set_env.sh"
      fi
    done

如果上述目录均未命中，再按机器实际安装位置查找，不要猜测路径：

    find /usr/local/Ascend /opt/Ascend /home \
      -type f -name set_env.sh 2>/dev/null | head -50

确定实际 CANN 9.2.1 路径后，显式设置并检查：

    CANN=/实际安装目录
    test -f "$CANN/set_env.sh" || exit 10
    source "$CANN/set_env.sh" || exit 11

    echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
    command -v ccec
    command -v bisheng

再检查上一轮日志：

    OUT=/tmp/lifetchv2-p1c-20261204-153006

    for Q in 1 2 3 4
    do
      echo "===== Q$Q ====="
      tail -100 "$OUT/q$Q.log"
    done

确认环境和日志原因后，再重新执行 CANN Build 与 Q1～Q4 Profiling。每个 case 必须独立保存 RC 和完整日志；任何一个 case 失败都不能用其空输出参与 Cost Model 拟合。

---

## 10. 最终决策与交接结论

1. 原动态分核目标没有改变：仍然是按 Batch 实际工作量进行全局负载均衡，而不是按 Query 数量平均分核。
2. 工作量估计发生了变化：从单纯 S2Tiles 扩展为第一阶候选 activeQ × S2Tiles。
3. 这只是候选代理，不是最终硬件 Cost Model。AIC 与 AIV 必须分别测量，且 AIV 两个 Lane 也要分别统计。
4. 当前生产调度没有切换。Q-weighted 仍是隔离的 CPU Oracle 候选。
5. P1-C 只增加可选诊断 Trace，保留原 Ready 16-word 布局；正常 Graph Replay 不分配 Sidecar、不做计时写入。
6. 新旧路径必须双路径并存；Producer/Consumer 成对切换；旧路径作为默认与回退基线。
7. Prefetch 接入由并行会话负责，当前 Planner 工作流不擅自接入或重写 Prefetch 协议。
8. 当前 CPU 验证全部通过；A5 真机 Profiling 因 CANN 环境变量未设置而未完成。下一步先修复环境，再取得 Q1～Q4 的真实 AIC/AIV 数据。

**最终原则：先证明工作量模型符合硬件实际，再证明候选策略优于原方案，最后才允许切换生产路径。不能用 CPU 模型收益代替 NPU 性能证据，也不能以新方案收益为理由牺牲原方案的正确性和回退能力。**