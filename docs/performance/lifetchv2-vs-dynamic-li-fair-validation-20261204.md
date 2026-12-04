# LIFetchV2 vs Dynamic LI：变长序列公平对比阶段记录（2026-12-04）

> 状态：阶段性交接记录，不是最终性能结论。  
> 目标：在相同输入、相同 TopK 需求、相同缓存前态、相同 Fetch 语义下，对比 LIFetchV2 与 NextGen Dynamic LI。  
> 范围：本阶段只处理测试公平性、Harness 和运行环境诊断；没有批准生产算子迁移或生产 Kernel 修改。

## 1. 比较目标与口径边界

当前真正要回答的问题是：在相同变长序列负载下，LIFetchV2 与 NextGen Dynamic LI 谁的端到端执行更快，差异来自哪里？

必须区分两种比较：

1. **LIFetchV2 vs Serial Native Chain**：V2 现有 Harness 的串行参考路径，主要是原生 LI + LIDU + KVAF BatchGet。
2. **LIFetchV2 vs NextGen Dynamic LI**：本阶段真正要建立的算法对比。

V2 对 Serial Native Chain 的收益不能写成 V2 对 Dynamic LI 的收益。

## 2. 仓库、分支与基线

### 2.1 LIFetchV2

| 项目 | 当前记录 |
|---|---|
| 仓库 | zxdgongjue-spec/KVIP |
| 本地工作区 | /home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP |
| 本地分支 | validation/lifetchv2-perf-20261204 |
| 基线 HEAD | 4f2624d87b174312e00cb8306eb0a09da1f9ddeb |
| 当前源码修改 | tests/operators/lifetch/support/v2_bench.py |
| 当前未跟踪文件 | Python 扩展 _C.cpython-312-aarch64-linux-gnu.so |

远端已建立同名验证分支，起点为上述基线提交。本次阶段文档提交在该分支上；本地工作区已有的 Python 修改和未跟踪 SO 不包含在文档提交中。

### 2.2 NextGen Dynamic LI

| 项目 | 当前记录 |
|---|---|
| 仓库 | zxdgongjue-spec/KVIP |
| 本地工作区 | /home/z00945955/Fuse/KVIP-nextgen-dynamic-p2 |
| 分支 | experiment/nextgen-dynamic-planner-opt-p2 |
| HEAD | 25b019be776c98c5465a1c7c6a96e13fcd96382b |
| 上次检查状态 | 工作区干净 |
| 编译产物 | 上次扫描未发现匹配的 NextGen .so/.o 或 build/build-npu 目录 |

P2 的 CMake 存在 KVIP_ENABLE_NEXTGEN_DYNAMIC 选项，默认 OFF；构建脚本中有启用该选项的配置。正式比较前必须明确构建入口、宏定义、产物路径和产物 SHA，不能仅凭源码分支存在就认为 Dynamic LI 已可运行。

## 3. 环境与运行参数

| 项目 | 值/状态 |
|---|---|
| OS | openEuler 24.03 LTS SP4 |
| CPU 架构 | AArch64 |
| CANN | /usr/local/Ascend/cann-9.2.1 |
| Python | /usr/local/python3.12.13/bin/python |
| SoC | 运行时报错指向 ascend950；需用 acl.get_soc_name() 重新确认 |
| NPU | 本轮 V2 测试使用物理 Device 4 |
| KVAF 服务 | 127.0.0.1:28885 |
| KVAF TCP 检查 | 本轮 PASS |

每份结果必须记录 ASCEND_RT_VISIBLE_DEVICES、逻辑 Device、物理 Device 和 SoC。不要混用进程内逻辑 Device ID 与物理 NPU ID。

## 4. 已有 V2 性能基线及边界

2026-12-04 的 V2 R2 结果经过严格文件检查：

- reports：24
- completed timing 文件：24
- 预期 case：24
- 检查错误：0
- 24/24 case 为 COMPLETED 且 correctness PASS

B16 的 P50（单位 µs）：

| Miss 参数 | P50 | Mean | 样本数 |
|---:|---:|---:|---:|
| 5% | 251.9425 | 262.1648 | 50 |
| 10% | 275.3655 | 281.3100 | 50 |
| 20% | 299.1685 | 300.4321 | 50 |

**口径限制：**这些数值来自 V2 当前 Harness 的比较对象，不是 Dynamic LI。V2 现有串行参考是 Serial Native Chain（原生 LI + LIDU + KVAF BatchGet）。这些数值可作为 V2 自身性能基线，不可用于宣称 V2 胜过或落后 Dynamic LI。

此前 All-Miss、Boundary-Regular、Stateful 检查曾返回 correctness PASS；这些属于旧版 Harness 检查，不等同于本轮新增 F1 严格断言通过。

## 5. 公平比较必须统一的条件

此前已明确存在两个主要不匹配，必须在测试前解决。

### 5.1 每个 Query 的可见长度

两条路径必须使用完全相同的：

- Batch 中每个请求的有效 Query 数量；
- 每个 Query 的 visible length；
- Query 有效行、padding 和 causal/alignment 约束；
- Index heads、Key/Query 数据类型、Scale、TopK K；
- history、resident 容量及 Token/Page 映射。

对于变长测试，不能只比较 Batch 最大 history，也不能只比较平均长度。必须逐请求、逐 Query 输出实际 visible length 与有效行 mask，并进行逐项相等校验。

### 5.2 Miss Ratio 与实际 Fetch 工作量

配置参数 miss-percent 不应被当作两条路径已经具有相同 Fetch 工作量的证明。至少分别记录：

1. selected_topk_count：各 Query 的 TopK 数量；
2. selected_unique_demand：跨 Query 去重后的唯一 Token 需求；
3. initial_cold_unique：初始缓存中不存在的唯一需求 Token；
4. actual_fetch_descriptors：实际提交的 Fetch 描述符数量；
5. actual_fetch_unique_tokens：实际传输覆盖的唯一 Token 数；
6. actual_fetch_bytes：实际 KV 传输字节数；
7. prefetch_tokens、useful_prefetch、unused_prefetch、refetched_tokens（适用路径）。

报告中必须同时展示绝对数量与比例，明确分母。不能把初始 cold miss、最终补拉、预取及实际传输混成一个 Miss Ratio。

### 5.3 必须一致的实验条件

| 类别 | 对齐要求 |
|---|---|
| 算法输入 | Query、Key、Weight、Scale、visible length、有效 Q mask 完全一致 |
| TopK | K 值、排序方向、数值精度与平局规则明确 |
| 缓存前态 | 每请求 Resident Token 集合、Slot 映射、有效位、Payload 完全一致 |
| Fetch | KV Page/Token 地址映射、Payload 字节、传输后校验一致 |
| 资源 | 相同物理 NPU、可用 AIC/AIV 预算及并发干扰记录 |
| 执行 | Eager/Graph 分开报告，warmup、iterations、重置策略一致 |
| 计时 | Device span、Host launch、H2D、Fetch、完整 Forward 端到端分开报告 |
| 统计 | 每 case 样本数、P50/P95/P99、失败/未完成样本单独记录 |

## 6. TopK 平局与 Tie-Free Fixture

当前 P2 测试 Fixture 使用少量离散 FP8 band、离散数值和少量 Scale 档位，存在 TopK 截断处大量同分候选的风险。

不同实现可能在分数相同的候选中选择不同 Token。即使两边 TopK 分数正确，Token Membership 也可能不同，继而改变跨 Query 去重、Miss 数量和 Fetch 流量。因此，当前 Fixture 不足以单独证明两条路径的 Fetch 工作量相同。

拟新增独立 Tie-Free Fixture，不覆盖原有回归 Fixture。验收条件：

- 每个 Query 的 TopK 边界无平局；
- 每个 Query 的 TopK Token 集合可确定；
- 两条路径输出的 Token Membership 完全相同；
- 跨 Query 交集/并集完全相同；
- 初始 Resident 集合及最终 Fetch Token 集合可逐项比较。

此前讨论过 B16、2 长 + 14 短、Q4、最大 history 524288 的候选变长场景。每个请求、每个 Query 的实际 visible length 尚需冻结。此前提出的 One-Hot/Scale 构造仅为方案草案，尚未经过当前算子数据类型、量化公式及真实输入接口验证，不得视为已实现或已验证 Fixture。

## 7. F1：V2 All-Hit 映射严格性审计

### 7.1 修改范围

仅修改 V2 测试 Harness：tests/operators/lifetch/support/v2_bench.py。

当前本地 diff：115 insertions、2 deletions。主要内容：

1. 在构造 NativeMtp 前检查 initial_map 和 initial_inverse 的 shape、slot 范围、唯一性及正反向映射一致性；
2. 仅当 history=TOPK、resident=TOPK 且每行 Forward Map 恰好覆盖 0..TOPK-1 时识别 All-Hit；
3. All-Hit 时清零 Native Bitmap；普通 Miss 场景保留原 seed_native_bitmap() 行为；
4. 运行时增加零 Miss、零 Fetch Descriptor、Forward/Reverse Map 不变及 Payload 不变断言。

### 7.2 本地备份及二进制保护

| 项目 | 记录 |
|---|---|
| F1 修改前备份 | /tmp/v2_bench.py.pre-map-invariant.4f2624d.r1 |
| 原始 SO | csrc/operators/lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C.cpython-312-aarch64-linux-gnu.so |
| SO SHA256 | 199655d706d124be66ca4760e7efcda94f70127f559951c9cef864e73883edf5 |
| SO Build ID | dbecc99bd8e662f6f14c472f38721b26908d8716 |
| SO 备份目录 | /tmp/lifetchv2-so-preservation-20261204-r1/ |
| 备份校验 | 原文件与备份 cmp 通过，SHA256 一致 |
| Git 状态 | Python Harness 为 modified；SO 为 untracked |

SO 是 AArch64 ELF Python 扩展，包含 PyInit__C 入口。它此前可被 Python import，但这不代表自定义 Kernel 已成功注册。禁止执行会清理 untracked 文件的操作，禁止覆盖原 SO。

### 7.3 F1 静态验收

已通过：

- 补丁精确匹配并应用；
- Python AST 语法检查；
- git diff --check；
- 原始 SO 与备份 SHA256 一致。

静态检查不能证明运行时断言正确执行。

### 7.4 F1 运行时结果：BLOCKED

运行目录：

/tmp/lifetchv2-f1-allhit-20261204-r3

已知：

- KVAF TCP：127.0.0.1:28885 连接 PASS；
- 测试 Device：4；
- case：boundary/all_hit/miss0/case-b2；
- worker 未到达 checked completion；
- 测试返回码：1；
- 新增的 V2_ALL_HIT_MAP_BIJECTION_PASS 与 V2_ALL_HIT_RUNTIME_INVARIANTS_PASS 均未出现。

核心错误：

    Execution_Error(EZ1009)
    call aclnnA5LiduFusedBatchGetPrepareMtpGetWorkspaceSize failed
    SoC version ascend950 verification failed
    binary_info_config.json ... damaged or does not exist or insufficient permissions
    operator package ... is not installed
    Check nnopExecutor != nullptr failed

因此当前结论是：

**F1 运行时 BLOCKED，不能判为 All-Hit 代码 FAIL，也不能判为 F1 PASS。** 错误发生在 A5 自定义算子 Executor 获取阶段，新增映射/Bitmap 断言尚未获得运行时验证。

## 8. A5 自定义算子注册诊断：待回传输出

已准备只读诊断目录：

/tmp/lifetchv2-opp-registration-audit-20261204-r1

检查项包括：

- CANN 9.2.1 环境变量；
- ASCEND_CUSTOM_OPP_PATH、ASCEND_OPP_PATH；
- V2 私有 _custom_opp/vendors/customize 目录；
- libcust_opapi.so；
- binary_info_config.json 的存在、大小、可读性和 JSON 解析；
- CANN 安装目录中的 OPP 文件；
- OPAPI ELF 动态依赖；
- acl.get_soc_name()；
- Python 扩展 import 与 Torch Op 注册状态；
- 原始 SO SHA256。

**2026-12-04 已收到完整诊断输出。** JSON、Kernel 配置与 .o 文件均存在且可读，OPAPI 依赖无 not found；但 Python 启动前 ASCEND_CUSTOM_OPP_PATH=UNSET，随后在 Torch/Torch-NPU 已导入后才通过 LIDU 包导入逻辑设置。详见第 13 节。

此前已记录 Python 扩展 import PASS，以及 libcust_opapi.so 的 SHA256：

05bdc9755f150f20ea56150fb5587e0c294c677f945cf04f826426b4d6df014d

但 Python import PASS 不等于 A5 Kernel 注册 PASS。

## 9. 当前问题清单

| ID | 问题 | 状态 | 下一步 |
|---|---|---|---|
| B1 | A5 LIDU Executor 注册失败（EZ1009） | BLOCKED | 先修正 Custom OPP 环境变量初始化时序，再复测；若仍失败再查 OpDef/AddConfig 与 OPP 元数据发现链路 |
| B2 | F1 新增映射与运行时断言尚未执行 | BLOCKED | B1 修复后重跑 All-Hit |
| B3 | P2 Dynamic LI 尚无已确认的本机编译产物 | NOT READY | 单独建立 P2 构建和注册检查 |
| B4 | V2 与 Dynamic LI 的 visible length 尚未完全统一 | OPEN | 冻结逐请求/逐 Query Shape Manifest |
| B5 | Miss Ratio/Fetch 口径不同 | OPEN | 同时报告 cold unique、Fetch descriptors、unique tokens、bytes |
| B6 | TopK 平局影响 Membership 与 Fetch | OPEN | 完成 Tie-Free Fixture 并做 Token 集合交叉校验 |
| B7 | 非等长序列组合性能矩阵尚未完成 | NOT STARTED | 先固定同条件输入，再测 Eager/Graph |

## 10. 后续执行顺序

### F1-A：定位自定义算子注册失败

1. 已取得诊断输出；确认 vendor 路径、ascend950 子目录、binary_info_config.json、Kernel .o、文件权限及 OPAPI ELF 依赖均无明显缺失；
2. 在全新进程启动前 source CANN set_env.sh 与 KVIP scripts/env.sh，确认 ASCEND_CUSTOM_OPP_PATH 已包含本地 vendors/customize；
3. 在该环境下重新执行单一 All-Hit case；
4. 若仍出现 EZ1009，再检查 OpDef 的 AddConfig("ascend950")、op_proto 注册产物、binary_info_config.json 中的算子/Kernel 映射及 CANN OPP 搜索日志；
5. 只修复已证实的问题，不盲目重编译整个 KVIP。

### F1-B：All-Hit 正确性

注册问题解决后：

1. 重跑 boundary/all_hit；
2. 检查双向映射断言；
3. 检查零 Miss、零 Fetch；
4. 检查 Forward/Reverse Map 与 Resident Payload 不变；
5. 确认报告完整、worker checked completion、返回码为 0。

### F2：Tie-Free Fixture 与统一输入

1. 先确认 V2 与 Dynamic LI 实际算子输入 dtype、shape、量化和 score 公式；
2. 生成 Tie-Free 输入并分别用两条生产路径计算；
3. 校验逐 Query TopK Token Membership；
4. 校验跨 Query union/intersection；
5. 冻结每请求 visible length、初始 Resident Map、KV Payload 和 Fetch 目标；
6. 输出可复用的 Canonical Shape/State Manifest。

### F3：同条件性能对比

按固定输入逐级执行：

1. 单一固定 Shape、Eager correctness；
2. 单一固定 Shape、Graph Replay；
3. 多 Miss Ratio、Batch 矩阵；
4. 2 长 + 14 短等混合变长场景；
5. 更大 Batch 与目标线上长度分布。

每次同时报告 Device、Host Launch、H2D、Fetch、完整 Forward 的 P50/P95/P99、吞吐和显存/资源占用。正确性未通过或输入不一致的性能数据不得作为算法优劣结论。

## 11. 研发与操作约束

1. **永久禁止使用** set -euo pipefail、set -e。统一使用显式非退出模式：
   
       set +e
       set +u
       set +o pipefail

2. 管道命令使用 PIPESTATUS[0] 单独记录主命令返回码；逐阶段检查，不依赖 Shell 自动退出。
3. 不执行 git clean -fd 或 git clean -fdx；V2 的 untracked SO 必须保留。
4. 未完成 A5 注册诊断前，不重编译整个 KVIP，不覆盖原始 Python SO。
5. V2 和 P2 使用独立工作区；不得把旧机器或另一工作区的 HEAD 当成本机实际状态。
6. 测试失败必须区分 BUILD、IMPORT、REGISTRATION、KERNEL EXECUTION、CORRECTNESS、TIMING 六个阶段，不将上游阻塞误报成算法失败。
7. 不以 V2 对 Serial Native Chain 的收益替代 V2 对 Dynamic LI 的直接对比。
8. 每次性能结果记录仓库 HEAD、dirty diff、编译选项、二进制 SHA、SoC、NPU、KVAF 地址、完整 Shape Manifest、初始状态、结果目录及报告校验。

## 12. 阶段性文档更新机制

本文件作为本轮 LIFetchV2 vs Dynamic LI 公平对比的持续交接文档。每次完成以下任一节点时更新并提交：

- 新的源码审计结论或接口契约；
- 构建/注册阻塞定位与修复；
- F1/F2/F3 等里程碑验收；
- 新的性能矩阵或 profiling 结果；
- 分支、HEAD、依赖、编译产物变化；
- 会话交接或工作流切换。

每次更新必须附：更新时间、变更摘要、对应分支/HEAD、测试命令、结果目录、PASS/FAIL/BLOCKED 状态和下一步。未实际执行的验证必须标记 NOT RUN，不得根据计划或命令文本写成 PASS。

---

**当前总状态：公平对比准备阶段；V2 基线已建立；F1 静态检查通过，运行时 EZ1009 已定位到高度疑似的 Custom OPP 环境初始化时序问题，等待修正启动环境后的复测；Tie-Free Fixture 与 Dynamic LI 同条件性能对比尚未完成。**


## 13. 2026-12-04：A5 OPP 注册失败诊断结论

### 13.1 本轮实际输出

诊断目录：/tmp/lifetchv2-opp-registration-audit-20261204-r1

关键结果：

| 项目 | 实际输出 | 判断 |
|---|---|---|
| SoC | Ascend950DT_9582 | 与 ascend950 Kernel 目录族匹配 |
| CANN | /usr/local/Ascend/cann-9.2.1 | 确认 |
| binary_info_config.json | 存在，5131 bytes，JSON_PARSE_PASS | 文件存在且 JSON 可解析 |
| A5 Kernel 配置 JSON | 存在，7800 bytes | 文件存在 |
| A5 Kernel .o | 存在，53736 bytes | 二进制文件存在 |
| OPAPI | libcust_opapi.so，SHA256 05bdc9755f150f20ea56150fb5587e0c294c677f945cf04f826426b4d6df014d | 文件存在 |
| OPAPI ELF 依赖 | ldd 未显示 not found | 未发现缺失动态依赖 |
| Python 扩展 | PACKAGE_IMPORT_PASS | Python 扩展可导入 |
| Torch Op | LIDU_OP_REGISTERED=True | Torch Op Schema/入口可见，不代表 CANN Kernel 元数据已加载 |
| SoC/OPP 启动环境 | ASCEND_CUSTOM_OPP_PATH=UNSET | 关键异常 |
| CANN 环境 | ASCEND_CANN_PACKAGE_PATH=UNSET | 记录为待核实项，当前不能认定为根因 |
| Kernel Executor | GetWorkspaceSize 失败，EZ1009 | F1 运行时仍 BLOCKED |

CANN 安装目录的 OPP_ROOT 扫描只看到 vendors/batch_invariant 的自定义 OPP 文件，没有看到本项目 customize vendor 被安装到该目录。项目本身的 customize vendor 文件位于 KVIP 工作区私有目录，因此运行时必须通过 ASCEND_CUSTOM_OPP_PATH 正确发现。

### 13.2 已确认的初始化时序问题

代码审计发现：

1. KVIP 的 scripts/env.sh 会在 Python 进程启动前定位本地 vendors/*/op_api/lib/libcust_opapi.so，并导出对应 vendor 根目录到 ASCEND_CUSTOM_OPP_PATH。
2. LIDU Python 包的 __init__.py 也会设置 ASCEND_CUSTOM_OPP_PATH，但它是在包被导入时才执行。
3. V2 测试路径的 measure_v2_case() 先 import torch、torch_npu，之后才通过 kvip.lidu 的调用路径导入 LIDU Python 包。
4. execution.py 的通用 run_worker() 会在初始化 acl/torch/torch_npu 之前设置 ASCEND_CUSTOM_OPP_PATH；但 run_config() 对 operator=lifetchv2 走独立分支，直接进入 v2_bench.run_v2_bench()，没有经过 run_worker() 这段 OPP 环境初始化。
5. 本轮诊断脚本也先 import torch、torch_npu、acl，之后才 import LIDU 包；输出显示包导入后 ASCEND_CUSTOM_OPP_PATH 才变成正确路径。

因此，本轮最有力的根因候选是：

**LIFetchV2 测试进程启动时没有预先导出本地 Custom OPP 路径，CANN/Torch-NPU 初始化或 OPP 扫描发生在该路径设置之前。后续 Python 包虽然修改了环境变量，但不能保证已经初始化的注册/搜索状态会自动刷新。**

这解释了“Python Op 已注册”与“GetWorkspaceSize 找不到可用 A5 Kernel Executor”同时出现的现象。

当前将此项定为 ENV_BOOTSTRAP_ORDER_MISMATCH（高置信度根因候选），但在修正启动环境后成功完成真实 Kernel 调用之前，仍不能标记 ROOT_CAUSE_FIXED。

### 13.3 下一步：只修正运行环境，不改 Kernel

先在全新 Shell 中执行以下初始化：

    set +e
    set +u
    set +o pipefail

    V2=/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP
    CANN=/usr/local/Ascend/cann-9.2.1

    source "$CANN/set_env.sh"
    CANN_SOURCE_RC=$?

    source "$V2/scripts/env.sh"
    KVIP_ENV_RC=$?

    EXPECTED_VENDOR="$V2/csrc/operators/lidu/_custom_opp/vendors/customize"

    echo "CANN_SOURCE_RC=$CANN_SOURCE_RC"
    echo "KVIP_ENV_RC=$KVIP_ENV_RC"
    echo "ASCEND_CUSTOM_OPP_PATH_BEFORE_PYTHON=${ASCEND_CUSTOM_OPP_PATH:-UNSET}"

    case ":${ASCEND_CUSTOM_OPP_PATH:-}:" in
      *":$EXPECTED_VENDOR:"*) echo "CUSTOM_OPP_BOOTSTRAP_PASS" ;;
      *) echo "CUSTOM_OPP_BOOTSTRAP_FAIL";;
    esac

必须先看到 CUSTOM_OPP_BOOTSTRAP_PASS，再启动 Python 测试。测试命令使用此前同一个单一 All-Hit case，唯一变化是启动前 source scripts/env.sh；输出目录改用全新路径，不覆盖 r3 结果。

如果环境修正后仍然 EZ1009，再继续检查 OpDef AddConfig("ascend950")、op_proto 注册库、binary_info_config.json 中算子与 Kernel 名称映射，以及 CANN 实际 OPP 搜索日志。当前没有证据支持直接重编译 Kernel 或修改生产算子。

### 13.4 当前验收状态

- 诊断文件/二进制存在性：PASS
- JSON 解析：PASS
- OPAPI ELF 依赖：PASS
- Python 扩展导入：PASS
- Torch Op Schema 可见：PASS
- Custom OPP 启动前环境：FAIL（UNSET）
- F1 All-Hit Kernel 运行时：BLOCKED
- 环境初始化时序修正：NOT RUN
- 修正后 All-Hit 重测：NOT RUN



## 14. 2026-12-04：F1 All-Hit 在完整环境初始化后通过

### 14.1 执行结果

本次执行目录：

`/tmp/lifetchv2-f1-allhit-20261204-r4/20261204_151603_25020_997080`

执行前明确完成：

- `source /usr/local/Ascend/cann-9.2.1/set_env.sh`，返回码 0；
- `source "$V2/scripts/env.sh"`，返回码 0；
- 检查 `ASCEND_CUSTOM_OPP_PATH` 包含本工作区的 `csrc/operators/lidu/_custom_opp/vendors/customize`；
- 在独立 Python 进程中检查 OPP 环境，再导入 Torch、Torch-NPU、ACL 和 LIDU 包；
- SoC 识别为 `Ascend950DT_9582`；
- Python 包导入成功，`LIDU_OP_REGISTERED=True`。

测试命令仍为单个 boundary/all_hit 用例：

- operator：lifetchv2
- suite：boundary
- cases：all_hit
- transport：urma
- device：4
- KVAF server：127.0.0.1:28885
- shape：BS=2，miss=0
- 测试结果：`PASS: exit_code=0`
- worker stage：`LIFetchV2 miss0/case-b2`
- 汇总：`Completed: 1/1; correctness PASS: 1/1`

### 14.2 根因判断更新

此前 r3 在未显式 source KVIP 环境脚本的启动流程下出现 EZ1009；r4 在启动 Python 进程前 source CANN 和 KVIP 环境脚本后，同一个 All-Hit 用例通过。

该对照强烈支持“测试进程缺少 KVIP 环境初始化”是此前 EZ1009 的主要原因。现在可以把问题从“Kernel/OPAPI 可能损坏”收敛到“启动环境未按 KVIP 约定初始化”。

但本次 source scripts/env.sh 同时设置了 Custom OPP、PYTHONPATH 和 KVAF Kernel 路径等变量，故不能声称已通过单变量实验严格证明仅 ASCEND_CUSTOM_OPP_PATH 导致故障。后续所有 V2 正式测试都应在全新进程启动前加载 CANN 与 KVIP 环境；不再使用未初始化的 Shell 启动 V2 worker。

### 14.3 性能数据边界

本次为 check/all_hit correctness 验证，不是性能测量：

- Serial invocation：N=0；
- Fused invocation：N=0；
- Serial/Fused mean、P50、P90、P99：均无有效样本；
- 不得将本次输出写成性能收益或零耗时。

本次通过只证明该 All-Hit 用例完整执行并通过正确性检查。更广泛的边界矩阵和其他 Miss Ratio 仍待验证。

### 14.4 下一步

1. 读取本次 `report.json`、`checks.json`、`worker.log` 和 `summary.log`，确认 All-Hit 具体断言与报告字段；
2. 在相同启动环境下执行 boundary 剩余用例：all_miss、boundary_regular；
3. 检查每个用例的 correctness、miss count、Fetch descriptor count 和 worker 完成状态；
4. boundary 全部通过后，再进入 basic BS 矩阵；
5. 最后再进行公平性能对比与 Dynamic LI 对比。

### 14.5 当前验收状态

- A5 Custom OPP 完整环境初始化：PASS
- Python / Torch-NPU / LIDU 导入：PASS
- F1 All-Hit BS2：PASS
- F1 All-Hit 详细断言文件审阅：PENDING
- F1 All-Miss：NOT RUN
- F1 Boundary-Regular：NOT RUN
- Boundary suite 全量：NOT RUN
- 性能测量：NOT RUN
- V2 vs Dynamic LI 公平对比：NOT RUN

**阶段结论：A5 环境注册阻塞已解除到可执行 All-Hit 用例的程度；F1 单用例通过，但不能据此宣布整个 F1 boundary suite 或 V2 验收完成。**


## 15. 2026-12-04：F1 Boundary 剩余用例通过

### 15.1 执行环境

执行前在当前 Shell 中完成：

- CANN：`/usr/local/Ascend/cann-9.2.1/set_env.sh`；
- KVIP：`$V2/scripts/env.sh`；
- V2 工作区：`/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP`；
- KVAF server：`127.0.0.1:28885`；
- 物理 Device 参数：4；
- transport：URMA。

### 15.2 测试结果

结果根目录：

`/tmp/lifetchv2-f1-boundary-remaining-20261204-r1/20261204_151839_25186_456140`

| Case | 配置 | Execution | Check | Worker elapsed | 结论 |
|---|---|---|---|---:|---|
| All-Miss | BS2，miss100 | COMPLETED | PASS | 11.6s | PASS |
| Boundary-Regular | BS2，miss10 | COMPLETED | PASS | 17.0s | PASS |

汇总：

`Completed: 2/2; correctness PASS: 2/2`

主命令返回码：`BOUNDARY_REMAINING_RC=0`

对应文件均已生成：

- All-Miss：`checks.json`、`miss100/case-b2/report.json`、`worker.log`、`summary.log`；
- Boundary-Regular：`checks.json`、`miss10/case-b2/report.json`、`worker.log`、`summary.log`。

### 15.3 F1 Boundary 阶段状态合并

结合第 14 节 r4 All-Hit 独立执行结果：

| Case | 结果目录 | Execution | Check | 状态 |
|---|---|---|---|---|
| All-Hit | `/tmp/lifetchv2-f1-allhit-20261204-r4/20261204_151603_25020_997080` | COMPLETED | PASS | PASS |
| All-Miss | `/tmp/lifetchv2-f1-boundary-remaining-20261204-r1/20261204_151839_25186_456140` | COMPLETED | PASS | PASS |
| Boundary-Regular | 同上 | COMPLETED | PASS | PASS |

**F1 Boundary 三个指定 case 已分别执行通过，合计 correctness PASS 3/3。**

注意：All-Hit 与另外两个 case 来自两次独立测试调用，不是同一个 test_lifetch.py 进程/同一个输出目录的一次全量 suite 执行。阶段验收可记录为“三个 case 分别通过”；如需一个统一的自动化回归记录，后续可在全新输出目录中一次性执行三者。

### 15.4 性能数据边界

这三次均是 `check` correctness 流程，不是性能基准：

- All-Hit：Serial N=0，Fused N=0；
- All-Miss：Serial N=0，Fused N=0；
- Boundary-Regular：Serial N=0，Fused N=0。

因此当前不能比较三种场景的时延，也不能据此判断 V2 性能收益。输出中的 `—` 不等于 0 μs。

### 15.5 下一步

1. 审阅 All-Hit、All-Miss、Boundary-Regular 的 `checks.json` 和 `report.json`，确认结构化字段中确实记录了预期的 miss/Fetch 语义及正确性检查；
2. 固化统一的环境启动前置（CANN + KVIP env），避免再次触发 EZ1009；
3. 进入 Basic Batch/Miss Ratio correctness 矩阵；
4. Basic correctness 通过后，再进入独立的性能 bench；
5. Dynamic LI 的比较仍需先解决 Query visible length、Tie-Free TopK Membership、初始缓存状态及实际 Fetch 工作量一致性。

### 15.6 当前验收状态

- A5 环境初始化：PASS
- F1 All-Hit：PASS（独立调用）
- F1 All-Miss：PASS（独立调用）
- F1 Boundary-Regular：PASS（独立调用）
- F1 Boundary 三个 case 分别通过：PASS，3/3
- 单次全量 Boundary suite：NOT RUN
- 三个 case 的结构化报告字段审阅：PENDING
- Basic Batch/Miss Ratio correctness 矩阵：NOT RUN
- V2 性能 bench：NOT RUN
- V2 vs Dynamic LI 公平性能对比：NOT RUN

**阶段结论：F1 Boundary 指定的三个 correctness case 已全部分别通过；当前可以转入 Basic correctness 矩阵准备，但在审阅结构化报告前，不将其扩展解释为完整生产级缓存/Fetch 协议验收。**


## 16. 2026-12-04：F1 结构化报告审计与 Check Timing 语义澄清

### 16.1 All-Hit 运行时断言

用户提供的 `worker.log` 明确包含：

- `V2_ALL_HIT_MAP_BIJECTION_PASS batch=2 slots=2048`
- `V2_ALL_HIT_RUNTIME_INVARIANTS_PASS batch=2 misses=0 fetch=0`（出现两次）

All-Hit `checks.json`、All-Miss `checks.json`、Boundary-Regular `checks.json` 均各包含一个 `correctness=PASS` case。

因此，All-Hit 的新增映射双射和运行时不变量断言确实被执行，不只是测试框架打印 PASS。

### 16.2 三份 report.json 的实际几何与 Miss 计数

| Case | Batch | History | Resident | Miss Ratio | V2 Misses | Serial Misses |
|---|---:|---:|---:|---:|---|---|
| All-Hit | 2 | 2,048 | 2,048 | 0% | [0,0] | [0,0] |
| All-Miss | 2 | 131,072 | 16,384 | 100% | [2648,2702] | [2648,2702] |
| Boundary-Regular | 2 | 131,072 | 16,384 | 10% | [265,270] | [265,270] |

三份报告中的 V2 与 Serial Miss 数组逐项相等。这支持“当前三个 case 的唯一未命中 Token 计数一致”，但不能单独证明两个实现选择了完全相同的 Token 集合、URMA descriptor 序列、传输字节数或完成时序；后续公平对比仍需审计实际 Fetch 工作量。

特别注意：All-Hit 是 history=2048/resident=2048；另外两个 case 是 history=131072/resident=16384。三者不是相同长度的工作负载，不能横向比较时延。

### 16.3 Check 报告中的 Timing 样本：纠正前一轮汇总

用户贴出的三个 `report.json` 均包含：

- `timing.prototype_with_update.samples = 1`
- `timing.native_chain.samples = 1`

因此每个 case 实际保留了两条路径各一个 Timing 样本。此前依据顶层 `summary.log` 的 `N=0` 将其概括为“没有任何 Timing 样本”不准确，现予以纠正。

但这不是有效的正式性能测量。源码 `v2_check_jobs()` 为 Check case 强制设置 `warmup=0`、`iterations=1`。一次采样不具备稳定的统计意义。

顶层汇总显示 `N=0` 的原因也已从源码路径解释：`dispatch()` 发现 worker 生成 `checks.json` 时，使用 `comparison_row(..., None, None, ...)` 生成 Check 汇总，并标记 `timing=NOT_REQUESTED`；它不会把 `report.json` 中的单样本 Timing 纳入正式对比表。因此顶层 Check 汇总与 case report 的用途不同，并非 report 数据缺失。

### 16.4 单样本数值仅作诊断记录

| Case | V2 `prototype_with_update` | `native_chain` | 样本数/路径 |
|---|---:|---:|---:|
| All-Hit | 2199.60 μs | 2369.25 μs | 1 |
| All-Miss | 3346.89 μs | 1862.60 μs | 1 |
| Boundary-Regular | 2229.59 μs | 4175.02 μs | 1 |

这些值来自 Check 的单次 graph replay，warmup=0。方向在三个 case 中不一致，且 All-Hit 与其他 case 的 history/resident 不同。**不得将其用作 V2 优于/劣于 Native Chain 的结论，也不得写入正式性能收益。**

### 16.5 对比路径含义

按该版本源码调用链：

- `prototype_with_update`：LIFetchV2 prototype 路径，通过 `lifetch_v2_launch` 执行；
- `native_chain`：Native LI（`torch_npu.npu_quant_lightning_indexer`）产生 TopK，随后 `NativeMtp.launch()` 执行 `kvip.lidu` 准备/更新，并通过 KVAF `runtime.batch_get()` 获取 KV。

所以 V2 不是与一个“纯 Serial Python 实现”比较，而是与 Native LI + LIDU + KVAF 的 Native Chain 参考路径比较。源码入口：

- `tests/operators/lifetch/support/v2_bench.py`：`measure_v2_case()`、`serial_benchmark()`、`run_v2_bench()`；
- `tests/operators/lifetch/support/execution.py`：`native_li()`、`NativeMtp.launch/prepare/fetch()`；
- `tests/operators/lifetch/support/performance.py`：graph replay 计时。

注意：以上是 Check 路径的计时结构说明，不代表这 1 个样本可作为性能结论。

### 16.6 本轮参数默认值发现

三个 F1 命令均未显式传入 `--batch-per-round` 和 `--post-aiv-count`。报告记录的实际值为：

- `batch_per_round=8`
- `post_aiv_count=8`

这是 CLI 默认值，而不是此前性能计划中讨论的 4/16 配置。后续 Basic 和正式 Bench 若要沿用计划基线，必须显式传入：

`--batch-per-round 4 --post-aiv-count 16`

### 16.7 下一步

进入 F2 Basic correctness 矩阵时，显式固定 `batch_per_round=4`、`post_aiv_count=16`，避免默认参数造成基线漂移。Basic suite 为固定 visible length 的 correctness 基线，不是变长性能测试。

F2 通过后，再构造/选择同一份 Q4 visible-length、TopK 与初始缓存状态的变长输入，确保 V2 和 Dynamic LI 使用相同工作量，并分别审计实际 Fetch Unique Tokens、descriptor 数量和 Fetch Bytes；最后才进入多轮 warmup + 足量 iterations 的性能对比。

### 16.8 当前状态更新

- F1 三个指定 case correctness：PASS（分别执行）
- All-Hit map bijection / runtime invariants：PASS
- 三个 case 的 V2/Serial miss count 数组一致：PASS
- Check Timing report 单样本存在：确认
- Check Timing 可用于性能结论：NO
- F1 三个 case 几何完全一致：NO（All-Hit history/resident 不同）
- 实际 Fetch Token 集合/descriptor/bytes 完全一致：尚未证明
- F1 参数 4/16：未执行；实际为 8/8
- F2 Basic correctness：待执行
- V2 vs Dynamic LI 变长公平性能对比：待执行


## 17. 2026-12-04：F2 Basic Batch Correctness 矩阵通过

### 17.1 执行环境与参数

- KVIP 工作区：`/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP`
- CANN：`/usr/local/Ascend/cann-9.2.1`
- KVAF server：`127.0.0.1:28885`
- Device：4
- Transport：URMA
- 显式参数：`--batch-per-round 4 --post-aiv-count 16`
- Timeout：900 秒
- 输出目录：`/tmp/lifetchv2-f2-basic-20261204-r1/20261204_152526_25425_841230`

CANN 环境初始化、KVIP `scripts/env.sh` 初始化和 KVAF TCP 连通性检查均通过。

### 17.2 Basic 六个 Case 执行结果

| Case | Batch | Miss Ratio | Worker elapsed | Execution | Correctness |
|---|---:|---:|---:|---|---|
| basic_bs1 | 1 | 10% | 13.5s | COMPLETED | PASS |
| basic_bs2 | 2 | 10% | 17.4s | COMPLETED | PASS |
| basic_bs4 | 4 | 10% | 16.8s | COMPLETED | PASS |
| basic_bs8 | 8 | 10% | 16.9s | COMPLETED | PASS |
| basic_bs16 | 16 | 10% | 18.2s | COMPLETED | PASS |
| basic_bs32 | 32 | 5% | 19.0s | COMPLETED | PASS |

主汇总：

`Completed: 6/6; correctness PASS: 6/6`

主命令返回码：`F2_BASIC_RC=0`

六个 case 均生成 `checks.json`、`report.json`、`worker.log` 和 `summary.log`。因此 F2 Basic 的执行和 Check 正确性验收通过。

### 17.3 本轮参数基线

与 F1 使用默认值不同，F2 命令显式传入：

- `batch_per_round=4`
- `post_aiv_count=16`

这与当前 F2 计划参数一致。仍建议通过六份 `report.json` 再次核对实际记录值，并核对每个 case 的 history、resident、miss count、V2/Serial miss count 一致性；在完成该结构化审计前，不将 CLI 参数等同于已经逐份核实的运行时报告字段。

### 17.4 Timing 解释

F2 使用 `check` 模式。根据当前源码 `v2_check_jobs()`，Check case 固定 `warmup=0`、`iterations=1`。因此 report 中可能保留每条路径一个 Timing 样本，但顶层 Check 汇总将 Timing 记为 `NOT_REQUESTED`，并不会输出可用于比较的时延。

**本轮结论仅为 Basic correctness 通过，不是性能 Benchmark，不得将其解释为 V2 的性能收益。**

### 17.5 F1 + F2 当前正确性覆盖

| 阶段 | Case 数 | 结果 | 说明 |
|---|---:|---|---|
| F1 Boundary | 3 | PASS 3/3 | All-Hit、All-Miss、Boundary-Regular，分别执行 |
| F2 Basic | 6 | PASS 6/6 | BS1/2/4/8/16/32 |

合计已有 9 个指定 case 分别通过。F1 三个 case 并非同一个进程中的统一 suite；这里的合计是阶段结果汇总，不代表一次全量自动化运行。

### 17.6 下一步门槛

1. 对 F2 六份 `report.json` 做结构化审计，核对实际参数、执行状态、正确性、miss counts 与 Timing sample 数。
2. 补充 Statefulness correctness（检查同一缓存状态在重复 replay 后是否避免重复 Fetch）和 Contract 输入拒绝测试，确认它们是否属于当前目标版本的必需验收项。
3. 在 correctness 覆盖满足要求后，建立独立 Bench 运行：明确 warmup、iterations、输入种子、相同缓存状态和配对测量次序。
4. 再准备 V2 与 Dynamic LI 的同一变长 workload 比较；必须核对实际 Unique Fetch Token 集合、descriptor 数量和 Fetch Bytes，不能仅凭 Miss Count 相等宣称 Fetch 工作量完全相等。

### 17.7 当前状态

- F1 Boundary 指定三个 case：PASS 3/3
- F2 Basic Batch 矩阵：PASS 6/6
- F2 显式参数 4/16：命令已传入，待逐份 report 核验
- F2 六份 report 的结构化字段审计：PENDING
- Statefulness correctness：PENDING
- Contract correctness：PENDING
- 独立多轮性能 Benchmark：NOT RUN
- 变长序列 V2 vs Dynamic LI 公平对比：NOT RUN

**阶段结论：F2 Basic 六个 Batch 场景全部通过。当前可进入报告结构化审计和剩余协议正确性覆盖；尚不能宣布 LIFetchV2 性能验收完成或超过 Dynamic LI。**


## 18. 2026-12-04：F2 Basic 六份报告结构化审计通过

### 18.1 审计输入

- F2 结果目录：`/tmp/lifetchv2-f2-basic-20261204-r1/20261204_152526_25425_841230`
- 审计方式：直接读取 `config.json`、六份 `report.json` 和对应 `checks.json`；不依赖终端 PASS 字符串。
- 审计脚本最终返回：`AUDIT_RC=0`
- 最终标记：`F2_STRUCTURED_AUDIT_PASS`

### 18.2 配置与几何核验

顶层 `config.json` 确认：

- `batch_per_round=4`
- `post_aiv_count=16`

六份报告逐份确认：

- History 全部为 131072；
- Resident 全部为 16384；
- BS1、BS2、BS4、BS8、BS16 的 Miss Ratio 为 10%；
- BS32 的 Miss Ratio 为 5%；
- 每份报告的 Batch、Miss Ratio 与预期矩阵一致；
- 每个 case 的 `execution=COMPLETED`、`correctness=PASS)；
- 每个 case 的 `checks.json` 恰有一个对应 PASS 记录；
- 每份报告两条 Timing 路径的样本数均为 1。

### 18.3 逐请求 Miss Count 对照

六份报告中，`v2_misses` 与 `serial_misses` 逐元素完全相等：

| Batch | Miss Ratio | V2 / Native Chain Miss Count |
|---:|---:|---|
| 1 | 10% | [265] |
| 2 | 10% | [265, 270] |
| 4 | 10% | [265, 270, 270, 265] |
| 8 | 10% | [265, 270, 270, 265, 266, 264, 260, 267] |
| 16 | 10% | [265, 270, 269, 265, 265, 264, 259, 266, 265, 268, 263, 265, 268, 264, 268, 264] |
| 32 | 5% | [132, 135, 135, 132, 132, 132, 130, 133, 133, 134, 131, 133, 134, 132, 134, 132, 132, 136, 134, 133, 130, 132, 132, 132, 135, 131, 134, 131, 133, 132, 133, 133] |

该结果证明六组用例的逐请求未命中数量一致；它仍不能证明两条路径的实际 Fetch Token 身份集合、URMA Descriptor 数量、传输字节数和完成时序一致。

### 18.4 Timing 边界

六份报告的 `prototype_with_update.samples=1)、`native_chain.samples=1`。这是 Check 模式下的单次诊断样本，不是正式性能测量。不得将这些值用于 P50、P90、P99 或 Gain 结论。

### 18.5 F2 结构化验收结论

**F2 Basic：六个 Batch 场景结构化审计全部 PASS，6/6。**

- 参数基线：PASS；
- 固定几何：PASS；
- Batch/Miss Ratio 覆盖：PASS；
- Execution/Correctness：PASS；
- 每个 case 的 checks 记录：PASS；
- V2/Native Chain 逐请求 Miss Count：PASS；
- 正式性能结论：未形成。

### 18.6 下一步测试语义审计：Statefulness 与 Contract

对当前分支的测试实现进行代码路径核对后，明确以下两项的实际覆盖范围，避免按 suite 名称过度解释。

**Statefulness（`v2_check_jobs` → `measure_v2_case(stateful=True)`）：**

- 使用 BS2、History=131072、Resident=16384、Miss Ratio=100% 的合成用例；
- 首次 graph replay 从初始空缓存状态执行并提交映射；
- 随后不调用 reset，直接对同一个 graph 再 replay；
- 检查第二次 replay 的 Miss Count 全部为 0，否则报错 `V2 fetched tokens again after committing the first replay`。

因此该用例验证的是“同一组 TopK 在首次 Fetch/提交后，重复 replay 能否命中已提交缓存”，并不是多阶段 A→B/C 驱逐→A 重新加载的完整缓存状态机测试。通过后应按这一准确范围记录。

**Contract（`v2_contract_checks`）：**

当前 LIFetchV2 Contract suite 在 Host 侧调用 `validate_v2_geometry`，覆盖四种非法输入拒绝：

1. BS33；
2. Index Heads=64；
3. History 未按 128 对齐；
4. Resident 未按 128 对齐。

这是几何参数校验测试，不是设备 Kernel ABI、非法指针、内存越界或运行时错误恢复测试。Contract operation 在 worker 中先执行纯 Host 检查，不要求 KVAF 服务。

### 18.7 建议执行顺序

先执行 Contract（不使用 NPU/KVAF 数据传输），再执行 Statefulness（需要 A5、CANN、KVIP Custom OPP、KVAF URMA 服务及空闲 Device）。

Contract 命令：

```bash
set +e
set +u
set +o pipefail

V2=/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP
CANN=/usr/local/Ascend/cann-9.2.1
OUT=/tmp/lifetchv2-f3-contract-20261204-r1

source "$CANN/set_env.sh"
CANN_RC=$?
source "$V2/scripts/env.sh"
ENV_RC=$?

if [ "$CANN_RC" -ne 0 ] || [ "$ENV_RC" -ne 0 ]; then
    echo "STOP: ENVIRONMENT_FAILED"
elif [ -e "$OUT" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS"
else
    PYTHONUNBUFFERED=1 python3 \
      "$V2/tests/operators/lifetch/test_lifetch.py" check \
      --operator lifetchv2 \
      --transport urma \
      --device 4 \
      --suite contract \
      --cases contract \
      --timeout-seconds 300 \
      --output "$OUT"

    CONTRACT_RC=$?
    echo "CONTRACT_RC=$CONTRACT_RC"
fi
```

Statefulness 命令：

```bash
set +e
set +u
set +o pipefail

V2=/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP
CANN=/usr/local/Ascend/cann-9.2.1
OUT=/tmp/lifetchv2-f3-stateful-20261204-r1

source "$CANN/set_env.sh"
CANN_RC=$?
source "$V2/scripts/env.sh"
ENV_RC=$?

if [ "$CANN_RC" -ne 0 ] || [ "$ENV_RC" -ne 0 ]; then
    echo "STOP: ENVIRONMENT_FAILED"
elif [ -e "$OUT" ]; then
    echo "STOP: OUTPUT_ALREADY_EXISTS"
else
    python3 - <<'PY'
import socket
s = socket.socket()
s.settimeout(5)
try:
    s.connect(("127.0.0.1", 28885))
    print("KVAF_CONNECT_PASS")
except Exception as e:
    print("KVAF_CONNECT_FAIL", repr(e))
    raise SystemExit(2)
finally:
    s.close()
PY
    CONNECT_RC=$?

    if [ "$CONNECT_RC" -eq 0 ]; then
        PYTHONUNBUFFERED=1 python3 \
          "$V2/tests/operators/lifetch/test_lifetch.py" check \
          --operator lifetchv2 \
          --transport urma \
          --device 4 \
          --kvaf-root "$V2/third_party/KVAF" \
          --kvaf-server 127.0.0.1:28885 \
          --batch-per-round 4 \
          --post-aiv-count 16 \
          --suite stateful \
          --cases stateful \
          --timeout-seconds 900 \
          --output "$OUT"

        STATEFUL_RC=$?
        echo "STATEFUL_RC=$STATEFUL_RC"
    else
        echo "STOP: KVAF_SERVICE_UNAVAILABLE"
    fi
fi
```

注意：以上命令均不使用 `set -euo pipefail`。每次测试使用全新输出目录，不覆盖已有证据。

### 18.8 当前状态

- F1 Boundary：PASS 3/3（分别执行）
- F2 Basic：PASS 6/6
- F2 结构化报告审计：PASS 6/6
- Statefulness（重复 graph replay 后零 miss）：待执行
- Contract（四种几何非法输入拒绝）：待执行
- 多阶段缓存驱逐/重载状态机：当前 V2 suite 未覆盖
- 设备 ABI/内存安全/错误恢复 Contract：当前 V2 suite 未覆盖
- 正式性能 Benchmark：未开始
- V2 vs Dynamic LI 变长序列公平对比：未开始


## 19. 2026-12-04：F3 LIFetchV2 Host Geometry Contract 通过

### 19.1 执行证据

- 输出根目录：`/tmp/lifetchv2-f3-contract-20261204-r1`
- Run：`20261204_153201_25857_827110`
- Worker 目录：`cases/contract`
- Worker Exit Code：0
- 总执行时间：0.3s
- Summary：`Completed: 4/4; correctness PASS: 4/4`
- 证据文件：`checks.json`、`worker-result.json`、`worker.log`、`summary.log` 均已生成
- 最终判定：**F3 Contract PASS 4/4**

### 19.2 通过项目

| Case | 输入 | 结果 |
|---|---|---|
| reject_bs33 | Batch=33 | PASS |
| reject_heads64 | Index Heads=64 | PASS |
| reject_unaligned_history | History=131073 | PASS |
| reject_unaligned_resident | Resident=16385 | PASS |

本阶段验证的是 LIFetchV2 Host Geometry Validator 能拒绝上述四种非法配置。它不覆盖设备 Kernel 的非法 ABI、指针、内存越界或运行时错误恢复。

### 19.3 Shell 输出注意事项

本次执行脚本使用了：

```bash
CONTRACT_RC=$?
echo "CONTRACT_RC=$?"
```

第二行打印的是 `echo` 自身的退出状态，不是变量值。正确写法为：

```bash
CONTRACT_RC=$?
echo "CONTRACT_RC=$CONTRACT_RC"
```

该显示问题不影响本次结果：Worker Summary 已报告 PASS，且 Worker Exit Code 为 0。

### 19.4 当前验收进度

- F1 Boundary：PASS 3/3
- F2 Basic：PASS 6/6
- F2 结构化报告审计：PASS 6/6
- F3 Host Geometry Contract：PASS 4/4
- F4 Statefulness：待执行
- F5 正式性能 Benchmark：未开始
- F6 变长序列公平对比：未开始

### 19.5 下一阶段：F4 Statefulness

当前 V2 Statefulness 实现的检查语义是：首次执行完成 Fetch 并提交映射后，不重置映射，使用同一个已捕获 Graph 再执行一次；第二次执行的 Miss Count 必须全部为 0。该测试是重复请求缓存保留验证，不等同于多阶段缓存驱逐/重载状态机测试。

已确认的验证环境：

- KVIP：`/home/z00945955/Fuse/lifetchv2-validation-20261204/KVIP`
- CANN：`/usr/local/Ascend/cann-9.2.1`
- KVAF Root：`$V2/third_party/KVAF`
- KVAF URMA endpoint：`127.0.0.1:28885`
- Device：4
- `batch_per_round=4`
- `post_aiv_count=16`

建议使用独立输出目录 `/tmp/lifetchv2-f4-stateful-20261204-r1`。先检查 Contract 证据 JSON 和 KVAF TCP 端口，再启动 F4。不得覆盖已有输出目录；命令不得使用 `set -e` 或 `set -euo pipefail`。
