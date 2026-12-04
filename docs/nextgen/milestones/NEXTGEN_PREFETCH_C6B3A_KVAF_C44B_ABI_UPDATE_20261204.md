# C6B-3A：KVAF main c44b0d15 接入与 ABI 更新

Date: 2026-12-04

KVIP branch: `experiment/nextgen-prefetch-kvaf-main-c44b-preflight`

KVAF base: `c44b0d15f79114f8f7f7855f28d78836b9fbda87`

KVIP integration branch base: `64f07c992e39aec1d60d56a39ecb0baa3741cf49`

## 1. 本轮决策

- 不向 KVAF main 提交任何修改。
- KVAF 固定使用 main 的 `c44b0d15`。
- 由 KVIP 仓库维护构建期兼容 overlay，供 KVIP 的 Direct URMA Service/Resolver 借用 KVAF 已注册的 Graph Get 资源。
- 不改变 KVAF 的 WQE、Jetty、CQ、Direct-HCCP 传输实现。
- 不将 KVAF 内部资源指针当作无生命周期约束的裸指针；仍通过 Graph Get lease 建立、释放资源。

说明：当前 KVAF main 原生没有导出 `get_graph_urma_resources()`。KVIP 现有高性能路径依赖该资源视图，以便 NextGen Service 提交 WQE、Resolver 完成 CQ。当前做法是 KVIP 构建时对隔离的 KVAF checkout 应用兼容 overlay；这不是对 KVAF main 分支的提交。如果禁止对 KVAF checkout 应用任何构建期 overlay，则必须重新设计 KVIP 的异步提交/完成路径，不能直接删除 getter 后继续运行现有 Service。

## 2. KVAF 版本与构建调整

KVIP `scripts/build.py` 已更新：

- `REVISION = c44b0d15f79114f8f7f7855f28d78836b9fbda87`
- 默认 SoC 改为 `Ascend950DT_9582`。
- 保留 KVIP 维护的三个必要 overlay：
  - `kvaf-main-fused-device.patch`
  - `kvaf-main-fused-resources.patch`
  - `kvaf-prepared-get-lease.patch`
- 移除 `kvaf-ddr-create-timeout.patch` 的自动应用。

移除原因：KVAF c44b0d15 的 `runtime/peer/execution_protocol.cc` 已将 Exchange 默认超时设为 300 秒，并支持 `KVAF_EXECUTION_TIMEOUT_SECONDS`。旧 patch 的目标上下文已变化，继续应用既会失败，也会重复覆盖现有实现。

## 3. 自动化兼容性验证

验证工作流：

`.github/workflows/kvaf-main-c44b-overlay-preflight.yml`

最新成功运行：

- Workflow run: `47256256577`
- Run number: `11`
- 验证提交: `d17bed8f99c28e333cda31a6895e9ab0549611c1`
- 结果：PASS

该运行覆盖了当前 KVIP Adapter 的 `get_execution_resources()` 接入、per-QueueView READ 预算分配、KVAF Args budget offset=108 和更新后的 Python 语法检查。此前 run 4 的结果已被本次 run 11 覆盖。

通过项目：

1. 精确检出 KVAF `c44b0d15`。
2. KVIP fused device overlay 可应用。
3. KVIP fused resource lease overlay 可应用。
4. Prepared Get lease 生命周期补丁可应用。
5. KVAF Entity V2 ABI 可识别。
6. KVIP Host ABI Probe 使用当前 KVAF 头文件编译成功。
7. Python preflight 脚本语法检查通过。
8. KVIP Adapter 使用 KVAF public `get_execution_resources()`。
9. 全局 READ 预算按 80 个 QueueView 分配；Host ABI Probe 确认 Args budget 字段 offset=108。

该 CI 只执行源码补丁、Host C++ ABI Probe 和 Python 语法检查；不包含 CANN 编译、不分配 A5 NPU 内存、不建立真实 URMA、不提交 WQE、不消费 CQ，也不代表设备运行时 PASS。

## 4. KVAF c44b0d15 ABI 基线

精确头文件：

`access_operator/algorithms/get/direct/urma_aiv/include/batch_get_abi.h`

SHA256：

`be1a368e764f19679b5a0b9725bbb64c46b02523f180ea5b5ed9c142f3cc06b8`

Host ABI Probe 实测：

| Type | Size | Alignment |
|---|---:|---:|
| `KvafExecuteBatchGetKernelArgs` | 112 B | 8 B |
| `KvafBatchGetQueueState` | 64 B | 8 B |
| `KvafBatchGetCoreStatus` | 1216 B | 8 B |
| `KvafBatchGetDirectUrmaEntity` | 192 B | 8 B |

Entity V2 关键字段偏移：

| Field | Offset |
|---|---:|
| `local_hbm_address` | 32 |
| `local_hbm_size` | 40 |
| `registered_base` | 136 |
| `reserved[6]` | 144 |

Args V2 budget 字段偏移：

| Field | Offset |
|---|---:|
| `batch_get_max_inflight_total` | 108 |

必须注意：历史 KVAF `1c131038` 的 Entity 尾部是 `reserved[7]`，没有 `registered_base`。不能继续使用旧 R11 ABI Manifest、旧 Header SHA 或旧 Entity 解释来验证 c44b0d15。

KVIP 已更新：
- `nextgen_prefetch_resolver_abi_probe.cpp`：输出 Entity V2 的 `registered_base` 和 Args 的 `batch_get_max_inflight_total` offset。
- `nextgen_prefetch_resolver_allocation_preflight.py`：固定 KVAF commit/header SHA，并校验 Entity V2 offsets 与 Args budget offset=108。
- `run_nextgen_prefetch_resolver_abi_preflight.sh`：将实际重建的 `libv9_bridge.so` 路径和 SHA256 写入 source identity 与 evidence 文件；不再绑定旧 R11 library SHA。

## 5. KVAF 新资源预算的接入检查

KVAF c44b0d15 新增/调整的 Direct AIV 默认资源策略包含拓扑相关的 AIV 核数、Jetty 数和总在途 READ 预算。

当前 C6B-3A 生产对象图要求：
- `KVAF_WORKERS = 40`
- `jettys = 2`
- B16 需要 80 个 QueueView。

KVIP fixture 使用显式 `cores=40, jettys=2`，以满足现有 Resolver 的 QueueView ABI；不应让 KVAF 的 3/1 或 4/1 默认并行度覆盖这个硬性布局要求。

Fixture 已增加 `runtime.get_execution_resources(execution)` 检查，并记录：
- effective cores；
- effective jettys；
- effective `max_inflight_total`；
- request capacity。

KVIP 已在 `python/kvip/adapters/kvaf.py` 接入该预算：
- 通过 KVAF 正式 API `runtime.get_execution_resources(execution)` 读取有效 `max_inflight_total`。
- 校验 Runtime 返回的 cores/jettys 与 Graph Resource Lease 的 worker_count/jettys_per_core 一致。
- 对 80 个单核、单 Jetty QueueView 按 `per_view = floor(global_budget / queue_view_count)` 分配预算。
- 当前 B16/80 views：本机默认 1280 → 每 view 16；远端默认 2432 → 每 view 30。
- `prepare_get()` 不再硬编码旧的 2048，而是默认使用 KVAF main 返回的有效预算。

不能把 1280/2432 直接复制到每个 QueueView，否则会把全局预算乘以 80。C6B-3A.3 fixture 已增加对每个 QueueView Args 的 budget 字段检查；该运行时检查仍待 A5 执行。

## 6. A5 设备端下一步

以下步骤必须在 A5 / Ascend950DT_9582 上执行。KVAF checkout 应使用独立目录，不要在其他工作流正在使用的 KVAF worktree 上打 overlay。

### 6.1 同步 KVIP 与 KVAF 源码

```bash
WT=/tmp/KVIP-prefetch-c44b
KVAF_ROOT=/tmp/KVAF-prefetch-c44b

git clone https://github.com/zxdgongjue-spec/KVIP.git "$WT"
git -C "$WT" fetch origin experiment/nextgen-prefetch-kvaf-main-c44b-preflight
git -C "$WT" checkout -B experiment/nextgen-prefetch-kvaf-main-c44b-preflight \
  origin/experiment/nextgen-prefetch-kvaf-main-c44b-preflight

git clone https://github.com/zxdgongjue-spec/KVAF.git "$KVAF_ROOT"
git -C "$KVAF_ROOT" checkout --detach c44b0d15f79114f8f7f7855f28d78836b9fbda87

test "$(git -C "$KVAF_ROOT" rev-parse HEAD)" = \
  c44b0d15f79114f8f7f7855f28d78836b9fbda87
git -C "$KVAF_ROOT" status --short
```

### 6.2 先执行无编译的依赖准备

```bash
python3 "$WT/scripts/build.py" \
  --kvaf-root "$KVAF_ROOT" \
  --prepare-only \
  --transport urma

git -C "$KVAF_ROOT" diff --check
git -C "$KVAF_ROOT" status --short
```

预期只出现上述 KVIP overlay 对应的 KVAF 本地工作树修改。不要提交这些修改到 KVAF main。

### 6.3 完整构建

使用服务实际运行的 Python、CANN 9.2.1 环境：

```bash
python3 "$WT/scripts/build.py" \
  --kvaf-root "$KVAF_ROOT" \
  --cann /usr/local/Ascend/cann-9.2.1 \
  --soc Ascend950DT_9582 \
  --jobs 2 \
  --transport urma \
  --enable-nextgen-dynamic
```

不要使用 `--skip-kvaf-build`，本轮需要实际构建 KVAF c44b0d15 的 NPU Runtime、Python Binding 和 Direct AIV Kernel。

构建成功后，从输出的 `READY: paths` 取得准确的 `libv9_bridge.so` 路径，设置：

```bash
LIB=/实际构建目录/libv9_bridge.so
OUT=/tmp/nextgen-prefetch-c6b3a-c44b-abi
```

### 6.4 重新生成当前版本 ABI 证据

```bash
bash "$WT/tests/operators/lifetch/experiments/run_nextgen_prefetch_resolver_abi_preflight.sh" \
  "$LIB" "$OUT"
```

预期标记：

`NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS`

随后执行 B16/H131072 的真实 NPU Allocation Preflight：

```bash
KVAF_INCLUDE="$KVAF_ROOT/access_operator/algorithms/get/direct/urma_aiv/include"

python3 "$WT/tests/operators/lifetch/experiments/nextgen_prefetch_resolver_allocation_preflight.py" \
  --library "$LIB" \
  --abi-manifest-dir "$OUT" \
  --kvaf-include "$KVAF_INCLUDE" \
  --output "$OUT/allocation-report.json" \
  --device 0
```

### 6.5 C6B-3A.3 真实生产对象图 Preflight

确保 KVAF CPU service 已在 `127.0.0.1:28999` 运行，再执行：

```bash
python3 "$WT/tests/operators/lifetch/experiments/nextgen_prefetch_resolver_fixture_preflight.py" \
  --library "$LIB" \
  --kvaf-root "$KVAF_ROOT" \
  --kvaf-include "$KVAF_INCLUDE" \
  --abi-manifest-dir "$OUT" \
  --kvaf-server 127.0.0.1:28999 \
  --device 0 \
  --output "$OUT/live-object-graph.json"
```

预期标记：

`NEXTGEN_PREFETCH_C6B3A3_LIVE_OBJECT_GRAPH_PASS`

该步骤创建真实 KVAF Runtime、Get Graph Lease、80 个 QueueView、LIFetchBinding、DirectIndexUpdate 和 Streaming Workspace，但仍不执行 KVIP 算子 Kernel、不提交 WQE、不消费 CQ。

## 7. 后续验收顺序

| 阶段 | 目标 | 验收 |
|---|---|---|
| C6B-3A.3 | 真实生产对象图 | Live Object Graph PASS |
| C6B-3B | Resolver NoWork Eager | 完整 Resolver 成功、零 WQE、零 CQ |
| C6B-3C | 非空 Candidate / WQE | 真实 WQE 提交、CQ 完成、数据校验 |
| C6B-4 | Graph Capture / Replay | 多轮回放、Lease 生命周期与状态正确 |
| C6B-5 | BS4 / BS16 回归 | 正确性、异常恢复、资源释放 |
| C6B-6 | 性能验证 | Prefetch 与 Resolver 重叠收益、Host 开销、P50/P99 |

**当前结论：** KVAF c44b0d15 的 KVIP 构建 overlay 和 Host ABI 已经通过 GitHub CI；A5 真实 Runtime 对象图、非空 WQE/CQ 和 Graph Replay 尚未验证。不能把当前 CI PASS 写成 Prefetch 生产接入完成。
