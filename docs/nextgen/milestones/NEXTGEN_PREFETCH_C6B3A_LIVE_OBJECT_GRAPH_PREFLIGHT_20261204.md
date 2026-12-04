# C6B-3A.3：B16 Resolver Fixture 生产对象图 Preflight

日期：2026-12-04

## 1. 目标与边界

本阶段在不调用 KVIP/AscendC Kernel 的前提下，使用生产 Python 组件构造 B16/H131072/R16384 的 Host-to-Device 对象图，验证 KVAF Args、Rotating Context、DirectIndexUpdate、Streaming Args 和 NextGen Prefetch Args 的真实指针关系。

本阶段不是 NoWork Resolver Eager，也不是 WQE/CQ 传输验收。

## 2. 固定几何

| 参数 | 值 |
|---|---:|
| Batch | 16 |
| Query / Request | 4 |
| Total Query | 64 |
| History | 131072 |
| Resident | 16384 |
| Index Heads | 32 |
| AIC | 32 |
| Intermediate Windows | 1 |
| FinalWorkers | 4 |
| Fetch Workers / Query | 4 |
| KVAF Workers | 40 |
| KVAF Jettys / Worker | 2 |
| Required Queue Views | 80 |
| Prefetch Limit | 0 |
| Token Bytes | 656 |

生产 LIFetchBinding 的 Queue View 要求：

\[
N_{\text{queue}} =
\max(B \times (FinalWorkers+1), 2B+16)
\]

代入 B16、FinalWorkers=4：

\[
N_{\text{queue}}=\max(80,48)=80
\]

因此 KVAF Runtime 必须配置 40 Workers、每 Worker 2 Jettys。此前 64-view 合成 Fixture 只用于 ABI 图像检查，不能代替生产 QueueView。

## 3. 本阶段使用的生产对象

测试文件：

tests/operators/lifetch/experiments/nextgen_prefetch_resolver_fixture_preflight.py

对象创建顺序：

1. 创建真实 kvaf.NpuRuntime，配置 40 个 URMA Workers。
2. link_to() 指向现有 KVAF Service，初始化 4 个远端 Block。
3. 创建真实 KvafGetLease，注册完整 HBM Output。
4. 创建 KvafQueueView，调用生产 build_device_args()，得到 80×112 字节 Args。
5. 创建 IndexCacheStorage。
6. 创建 LIFetchWorkspace，调用 allocate_rotation()，Status Bytes 使用 Lease 返回值。
7. 创建生产 LIFetchBinding。
8. 创建生产 DirectIndexUpdate，验证 28-word ABI。
9. 创建生产 StreamingLIFetchForward，验证 256-byte Streaming Args 和 16-word Finalize Bindings。
10. 调用 KVIP Host Workspace Layout Helper，构造 NextGen Prefetch Workspace Header 和 Args。

Streaming URMA 路径会创建独立的 Live Context。NextGen Prefetch Args 和 Finalize Bindings 必须指向 StreamingLIFetchForward._context，不能使用原始 rotating.context。

## 4. 内存与别名验收

独立缓冲区重点检查：

- Rows、Mapping、LruSlots 三者不重叠。
- Rotation Scratch 内部各独立分配不重叠。
- Index Storage 内部各独立分配不重叠。
- Streaming Live 与 Completed 缓冲区不重叠。
- KVAF Output、Address Table、Validity、CoreStatus、Descriptors、Args 不重叠。
- Prefix Storage 与 Window TopK Storage 不重叠。
- 所有关键 Tensor 的 Device、Contiguous、容量和对齐满足 ABI 要求。

明确允许的别名：

- rotating.final_posts 是 Owners 中的子区域。
- rotating.incremental 是 Window TopK Storage 的视图。
- Context.hits、Context.rowAddressBase 是 Prefix Storage 内部指针。
- rotating.prefetch_status 是 KVAF CoreStatus 的前 B×2 个记录。
- rotating.hot_valid 与 IndexCacheStorage.hot_valid 相同。
- rotating.query_ends 与 QueryInputs.query_ends 相同。
- rotating.row_owners 与 QueryInputs.row_owners 相同。
- Streaming Context 是单独的 Context Clone；其中 Rows/Mapping/Events/Journal 指向 Streaming Live 缓冲区，Completed 缓冲区通过 Streaming Args 单独传递。

FinalStatus 容量直接使用 lease.sizes["status"]，不得在 Fixture 中硬编码替代。

## 5. KVAF 真实对象与占位数据边界

本阶段使用真实 KVAF Runtime、Get Lease、Output Registration、Entity/QueueState 地址和 QueueView CoreStatus。

Address Table/Validity 使用与生产形状一致的全零占位数据。其原因是本阶段只验证对象图，不执行 Service；后续 NoWork Eager 必须先由 Candidate 产生 candidate_count=0，Service 才会在地址表读取前进入 NoWork 分支。

本阶段不调用 KVIP/AscendC Operator Kernel EntryPoint。注意：生产 Python 构造器中的 Tensor 初始化、zero/fill、copy 和 QueryInputs 准备可能触发 PyTorch NPU Runtime Kernel；本阶段的零 Kernel 统计仅指 KVIP/AscendC Operator EntryPoint，不代表设备上完全没有 NPU Runtime Kernel。

本阶段不调用：

- Finalize
- Candidate
- Prefetch Service
- Resolver
- BatchGet / WQE Submission
- CQ Consumption

因此不能将本阶段 PASS 解释为 Resolver 已运行或真实 URMA 传输通过。

## 6. 环境要求

- Ascend A5 / Ascend950DT_9582。
- 逻辑可见 NPU 数量为 1。
- CANN、torch_npu 环境已加载。
- KVIP libv9_bridge.so 已编译，包含 NextGen Prefetch Host ABI 与 Streaming ABI。
- KVAF build-npu 包含 Python Runtime、GET/PUT Kernel。
- KVAF Service 可连接。
- KVAF ABI manifest 与 batch_get_abi.h 必须对应已审计的 ABI Commit。

## 7. 执行命令

先拉取分支：

~~~bash
WT=/path/to/KVIP

git -C "$WT" fetch origin experiment/nextgen-prefetch-c6b3a-abi-preflight
git -C "$WT" checkout experiment/nextgen-prefetch-c6b3a-abi-preflight
git -C "$WT" pull --ff-only origin experiment/nextgen-prefetch-c6b3a-abi-preflight

git -C "$WT" rev-parse HEAD
git -C "$WT" status --short
~~~

执行前设置本机实际路径：

~~~bash
WT=/path/to/KVIP
KVAF_ROOT=/path/to/KVAF
KVAF_INCLUDE=/path/to/KVAF/include-containing-batch_get_abi.h
ABI_MANIFEST_DIR=/path/to/accepted-kvaf-abi-manifest
LIBRARY=/path/to/libv9_bridge.so
OUT=/tmp/nextgen-prefetch-c6b3a3-live-object-graph
mkdir -p "$OUT"

python3 -m py_compile \
  "$WT/tests/operators/lifetch/experiments/nextgen_prefetch_resolver_fixture_preflight.py"

python3 -u \
  "$WT/tests/operators/lifetch/experiments/nextgen_prefetch_resolver_fixture_preflight.py" \
  --library "$LIBRARY" \
  --kvaf-root "$KVAF_ROOT" \
  --kvaf-include "$KVAF_INCLUDE" \
  --abi-manifest-dir "$ABI_MANIFEST_DIR" \
  --kvaf-server 127.0.0.1:28999 \
  --device 0 \
  --output "$OUT/fixture.json"
~~~

不要在该流程中执行 Kernel 编译或启动 Resolver。

## 8. 通过标记

必须同时出现：

- C6B3A_LIVE_KVAF_OWNER_PASS
- C6B3A_PRODUCTION_LIFETCH_BINDING_PASS
- C6B3A_STREAMING_WORKSPACE_POINTER_PASS
- C6B3A_CONTEXT_ALIAS_AUDIT_PASS
- C6B3A_NO_KVIP_KERNEL_ENTRYPOINT=1
- NEXTGEN_PREFETCH_C6B3A3_LIVE_OBJECT_GRAPH_PASS

同时检查 JSON 报告：

- kvaf.actual_queue_views == 80
- kvaf.required_queue_views == 80
- kvaf.queue_args_pointer_images_checked == 320
- abi.update_binding_words == 28
- abi.finalize_binding_words == 16
- kvip_operator_kernel_launches == 0
- torch_npu_tensor_ops_may_launch_runtime_kernels == true
- wqe_submissions == 0
- cq_consumptions == 0

## 9. 下一阶段

C6B-3A.3 通过后，再进入 C6B-3B NoWork Resolver Eager：

- 16 个 Request、64 个 Query 全部 Empty。
- visible_lengths 全零。
- Candidate Kernel 完成并发布 candidate_count=0。
- Service 发布 NoWork。
- Generic LI Resolver 执行 Completion Bridge。
- 验证 Completed、completed_batches=0。
- 验证 SQ Producer Index 与 CQ Consumer Index 不变。

随后再进入 C6B-3C，使用真实非空候选验证 WQE 提交、唯一 CQ Consumer 和完成状态回写。
