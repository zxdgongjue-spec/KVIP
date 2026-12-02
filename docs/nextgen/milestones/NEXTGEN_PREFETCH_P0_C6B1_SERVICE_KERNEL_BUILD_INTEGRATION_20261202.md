# NextGen Prefetch P0-C6B1：Service Kernel 修正与编译接入

日期：2026-12-02

## 1. 基线与分支

- KVIP Repository：zxdgongjue-spec/KVIP
- 基线分支：experiment/nextgen-v4-prefetch-reuse-p1
- 基线 Commit：d7cb3b4c87d4b28981d6387641582ed442fb5841
- 开发分支：experiment/nextgen-prefetch-c6b1-service-integration
- 研发范围：仅 C6B-1 Service Kernel 源码修正、AscendC 编译注册和静态 Contract

本阶段没有修改旧 Generic LI、FastService、Candidate Kernel、LRU Policy 或 Resolver 主流程。

## 2. 对已有 Service Kernel 的审计结果

基线新增的 nextgen_prefetch_service.cpp 为 586 行，但尚未在 CMake 中注册，也没有 Host Launch API。

源码审计发现以下必须修正的问题：

### 2.1 CandidateIds 被重复偏移

SubmitBatchedJobs 最终调用 BatchBuild，BatchBuild 按下面的规则寻址：

~~~
jobs = jobsBase + request * jobsStride
~~~

原 Service 已经将 CandidateIds 指针偏移到当前 Request：

~~~
workspace + candidate_ids_offset + block * candidate_stride
~~~

随后又将该指针传入 SubmitBatchedJobs，导致 BatchBuild 再次按 Request 编号偏移。

BS16 时 block=0 恰好不暴露问题；block=1..15 会读取错误的 Candidate 行，部分情况下还会越过 CandidateIds 区域。

修复为传入整个 B16 CandidateIds 矩阵的基地址：

~~~
candidate_ids_base = workspace + candidate_ids_offset
jobsStride = candidate_ids_stride_bytes / sizeof(uint32_t)
           = 2048
~~~

由 BatchBuild 自己选择 request 对应的行。

### 2.2 KVAF Entity 校验不足

KVAF Direct-URMA ABI 的 Entity Magic 为 KVAU，即 0x4b564155。

原实现只检查 Magic 非零，不能证明 Entity ABI 正确。

修复为精确校验 Magic，并补齐以下关键字段：

- Entity Version；
- Remote Host DDR 地址和容量；
- Remote Token ID / Value；
- Local Token ID；
- Registered Base 和地址溢出；
- Local HBM 容量；
- WQE Size。

### 2.3 SQ/CQ 几何必须与 KVAF ABI 一致

KVAF Direct-URMA AIV 实现固定使用：

- SQ Depth = 1 << 15 WQEBBs；
- WQE Size = 64 Bytes；
- CQE Probe 至少 32 Bytes。

原 Service 仅要求 SQ Depth 为任意 2 的幂，且 CQE Size 至少 4 Bytes。

这不足以保证与 KVAF 实际 SQ Ring 和 CQ Probe 的地址计算一致。

修复为固定 SQ Depth 校验及 CQE Probe 最小长度校验。

## 3. 编译接入

在 CMake 的 KVIP_ENABLE_NEXTGEN_DYNAMIC 分支中新增独立 AscendC Target：

~~~
nextgen_prefetch_service_kernel
  -> op_kernel/nextgen_prefetch_service.cpp
~~~

编译配置与 Candidate Kernel 保持一致：

- CANN AscendC；
- V9_UBMEM=0；
- KVIP_ENABLE_NEXTGEN_DYNAMIC=1；
- V9_BATCH_POST=2；
- User UB Reservation = 223232 Bytes；
- A5 SOC 由现有构建参数控制。

将 Service Target 加入 v9_bridge 的链接依赖，使现有单根构建目标能够编译该 Kernel。

本阶段尚未增加 Host Launch API，因此不允许将该 Kernel 当作完整 Prefetch Forward 使用。

## 4. 新增静态 Contract

新增：

~~~
tests/operators/lifetch/experiments/nextgen_prefetch_service_contract_test.py
~~~

覆盖：

1. CandidateIds 必须传入整个 B16 矩阵基地址；
2. jobsStride 使用 uint32 元素数；
3. Row.pending 只由 BatchBuild 更新；
4. 不复用旧 windowLimit；
5. KVAF Entity Magic 精确匹配；
6. SQ/CQ 几何与 KVAF 一致；
7. Remote / Local Token 注册字段完整校验；
8. Poisoned Queue 提交前拒绝；
9. CMake 注册 Service Kernel；
10. Host 测试和 A5 Device Build Runner 均覆盖新源码。

同时将该 Contract 接入现有 Host Tests，并要求 A5 Device Build Runner 检查 Service Kernel 构建产物。

## 5. 验证状态

| 验证 | 本阶段状态 |
|---|---|
| 源码替换锚点唯一性 | 已检查 |
| 静态 Contract 代码 | 已新增 |
| Host Tests 接入 | 已修改 |
| CMake Service Target | 已新增 |
| A5 Artifact 检查 | 已修改 |
| Host Tests 实际执行 | 未执行 |
| CANN / AscendC 编译 | 未执行 |
| A5 Eager | 未执行 |
| A5 Graph Replay | 未执行 |
| CQ State Bridge | 未实现 |
| Host Launch API | 未实现 |
| Queue Poison Recovery | 未闭环 |

不能将本阶段描述为 Build PASS 或 Runtime PASS。

## 6. 下一阶段

C6B-2：实现完整 Host Launch 与 CQ State Bridge。

需要完成：

1. 新增完整 NextGen Prefetch Host API；
2. 同一 Stream 串联 Finalize -> Candidate -> Service -> Resolver；
3. 扩展唯一 CompletePrefetch Consumer，回写 completed_batches 和 CQ Consumer Index；
4. 保持旧 Generic LI Resolver ABI 不变；
5. CQ Timeout / CQE Error 时按 KVAF pending 语义处理 Poison；
6. Host Contract、隔离编译、BS16 Eager、Graph Replay 和 BS4 回归。

在 C6B-2 完成之前，不允许独立调用 Service Kernel 后停止，因为 Doorbell 已提交的 WQE 必须由唯一 CQ Consumer 排空。

## 7. A5 构建命令

在 KVIP 仓库根目录执行现有 Runner：

~~~
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_host_tests.sh /tmp/nextgen-prefetch-c6b1-host
~~~

随后执行：

~~~
JOBS=8 OUT=/tmp/nextgen-prefetch-c6b1-device \
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_device_build.sh
~~~

保留当前环境中已验证的 KVAF_INCLUDE、CANN 和 SOC_VERSION，不要猜测或替换 KVAF Include 路径。

## 8. 交付边界

本阶段只完成 Service Kernel 的源码修正和编译注册。

没有修改旧 Forward，没有接入新 Host API，没有执行 NPU 编译或性能测试。所有运行时结论等待 A5 证据。
