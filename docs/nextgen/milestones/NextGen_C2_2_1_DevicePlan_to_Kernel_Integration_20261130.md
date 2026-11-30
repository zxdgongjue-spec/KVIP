# NextGen V4-C2.2.1：DevicePlan 直连 Score / Local / Global

- 日期：2026-11-30
- 仓库：`zxdgongjue-spec/KVIP`
- 开发分支：`experiment/nextgen-v4-c22-deviceplan-kernel-integration`
- 基线：`09e77c21540d505c61694b0d8cd9c657081ccb09`
- 实现提交链（报告创建前）：`5a3019a909582d56aa2ff1c8a55d250f1e9f85c7` → `3bfb0f2e13bb5ed545a708397aa5b6ff7e9f4320` → `3db6546c1e75ad6f22c51bbb946ea5fced50a845` → `37fd2b4f1f60f03e7fe5e82f4cd13f563cdfec24` → `cfba81e6723e114fd9f1c291a333fd39d4be57ca`
- 目标 SoC：`Ascend950DT_9582`
- CANN：9.2.1
- 状态：**代码已提交；C2.2.1 NPU 端到端 staging + Kernel 验证待执行**
- 生产接入：未启用；Generic LI 默认路径不变

## 1. 本阶段目的

C2.2 已分别验证：

1. MTP Planner 可以将 Host DevicePlan 打包为 6688 Bytes 固定 ABI image。
2. `kvip_nextgen_stage_device_plan` 可以通过 `aclrtMemcpyAsync` 将 image 搬运到设备端，并逐字节校验。
3. Score、Local TopK、Global TopK 可以独立执行，完成状态、Exact TopK 和 Graph Replay 检查通过。

但此前两条验证路径没有真正合并：TopK 测试仍然在 Python 中分别构造 QueueOffsets、Tasks、Score/Local/Global Control、RowOffsets 和 RowIds。Kernel 实际消费的不是刚刚 H2D 的 DevicePlan。

C2.2.1 的唯一目标是消除这份重复设备元数据：**Score、Local、Global 的 Binding 直接引用同一份 DevicePlan 设备地址及其字段偏移。**

本阶段不修改三个 Kernel 的算法，不修改生产 LI 默认路径，不新增完整 Forward。

## 2. 新的验证执行链

```text
MTP Planner
    |
    +--> Count DevicePlan ---- Host Pack ---- H2D ----+
    |                                                 |
    +--> Adaptive DevicePlan - Host Pack ---- H2D ----+--> DevicePlan
                                                      |
                       +------------------------------+------------------+
                       |                              |                  |
                    Score                           Local              Global
                       |                              |                  |
                 Exact Score                    Exact Local TopK    Exact Global TopK
                       |                              |                  |
                       +------------------------------+------------------+
                                                      |
                                                Graph Replay
```

Count 和 Adaptive 各自生成一份 DevicePlan；每份 Plan 均先做 Host ABI 检查，再执行 H2D，随后直接供三个 Kernel 使用。

H2D 完成后，测试通过设备端回读逐字节比对 Host image。只有比对成功才会构造 Kernel Binding 并发起执行。

## 3. DevicePlan ABI 与 Kernel Binding

DevicePlan 固定为 6688 Bytes，设备端基地址记为 `P`。

| 字段 | Offset | Score | Local | Global |
|---|---:|---|---|---|
| Score Control | 0 | 直接引用 | — | — |
| Local Control | 32 | — | 直接引用 | — |
| Global Control | 64 | — | — | 直接引用 |
| QueueOffsets[33] | 96 | 直接引用 | 直接引用 | — |
| Tasks[256][4] | 256 | 直接引用 | 直接引用 | 直接引用 |
| RowOffsets[65] | 4352 | — | — | 直接引用 |
| RowIds[512] | 4640 | — | — | 直接引用 |

Binding 使用的地址必须是同一个设备端 Plan：

- Score：`P+0`、`P+96`、`P+256`
- Local：`P+32`、`P+96`、`P+256`
- Global：`P+64`、`P+256`、`P+4352`、`P+4640`

Klen、Visible、Score、候选 Score/Index、Final Index、Diagnostic Status 和各阶段 Completion Status 仍由调用方独立持有；它们不属于 DevicePlan image。

## 4. 代码变更

### 4.1 `nextgen_v3b_topk_test.py`

新增可选参数：

```bash
--device-plan
```

启用后：

1. 调用统一 Bridge 的 `kvip_nextgen_pack_device_plan`，分别生成 Count 和 Adaptive Host Plan。该接口内部执行一次 `mtp_plan` 再执行 `PackDevicePlan`。
2. 校验 Score/Local/Global Control、QueueOffsets、Tasks、RowOffsets、RowIds 与现有 MTP geometry oracle 完全一致。
3. 将 Score Control 的 trace 位设置为 1，以保留原有 Eager Diagnostic Status 检查。
4. 调用 `kvip_nextgen_stage_device_plan`，把 6688 Bytes Plan H2D 到设备端。
5. 同步并回读设备端 image，逐字节比较。
6. Score、Local、Global Binding 改为引用 `P+offset`，不再为上述 Plan 字段创建独立设备 Tensor。
7. Eager 完成后清零 DevicePlan 中的 trace 位，再进行 Graph Capture / Replay；Completion Status 仍保持开启。
8. 保留原有 Score 校验、Local/Global TopK membership/order 检查、Guard 检查和 Graph Replay 验证。

新增日志标记：

- `V3B_DEVICE_PLAN_H2D_PASS count|adaptive`
- `V3B_DEVICE_PLAN_BINDING_PASS count|adaptive`

JSON 结果记录 `device_plan_staged`、每种策略的 DevicePlan SHA256，以及 `device_plan_pack_once_us` 和 `device_plan_h2d_submit_sync_once_us`。

测试中的 `geometry()` 仍会先调用一次 `mtp_plan` 生成独立 Host Oracle；随后 Pack API 再调用一次 Planner，逐字段比对两份结果。这是测试校验成本，不是目标生产调用链。生产 Host 路径应只调用一次 Planner，并将同一份 `MtpPacked` 结果直接交给 `PackDevicePlan`，避免重复规划。

不带 `--device-plan` 时，保留原独立 Tensor 测试路径，便于回归对照。

### 4.2 `run_nextgen_v4_c2_status_npu.sh`

Runner 增加 `--device-plan`，并将两种策略的 H2D 和 Binding 标记纳入最终 Gate。

只有 Count / Adaptive 两份 Plan 均完成 H2D 且三个阶段的 Binding 均通过，才输出：

```text
C2_2_1_DEVICEPLAN_KERNEL_PASS
C2_2_STATUS_NPU_PASS
```

Runner 继续记录测试 Commit、物理 NPU、库和脚本 SHA256、JSON 与日志证据。

### 4.3 构建影响

本轮只修改 Python 测试与 Runner，没有修改 C++、AscendC Kernel 或 CMake。

因此可复用 C2.2 已经构建的统一 `libv9_bridge.so`，前提是该库确实包含以下接口：

- `kvip_nextgen_pack_device_plan`
- `kvip_nextgen_stage_device_plan`
- `kvip_nextgen_score_queue`
- `kvip_nextgen_local_topk`
- `kvip_nextgen_global_topk`

如果库不是来自已验证的 C2.2 unified build，必须先核对符号与 SHA256，不能仅凭文件名复用。

## 5. C2.2 既有 NPU 证据（不是 C2.2.1 证据）

用户在 2026-11-30 提供的 C2.2 日志已证明 V07～V10 的旧测试路径通过。其 Graph Replay Three-stage P50 如下：

| 场景 | Count P50 (μs) | Adaptive P50 (μs) | 耗时降低 |
|---|---:|---:|---:|
| V07 | 882.43 | 260.40 | 70.49% |
| V08 | 875.36 | 153.34 | 82.48% |
| V09 | 895.64 | 590.13 | 34.11% |
| V10 | 885.89 | 263.06 | 70.31% |

四个场景均有 Score、Eager TopK、Graph Replay 和 Exact order 检查通过；H2D staging 单测也通过。

**以上性能数据只能作为 C2.2 的历史基线。它们不能证明 C2.2.1 的 Kernel 已直接消费 DevicePlan。** C2.2.1 必须在新路径上重新跑 NPU 验证，不能把旧日志标记为本阶段 PASS。

## 6. C2.2.1 验收门槛

| 验收项 | 必须满足 |
|---|---|
| Count Host Pack | 控制字段、QueueOffsets、Tasks、RowOffsets、RowIds 与 oracle 完全一致 |
| Adaptive Host Pack | 同上 |
| Count H2D | 6688 Bytes 设备回读与 Host image 逐字节相同 |
| Adaptive H2D | 同上 |
| Binding | 所有 Plan 字段直接引用同一设备端 `P` 的规定偏移 |
| Score | Eager / Graph Replay 均正确，Completion Status 全部有效 |
| Local TopK | Membership、候选值/索引配对、Padding、Completion 均正确 |
| Global TopK | Final Membership / Order、空 Query 行、Completion 均正确 |
| Graph Replay | 每个策略、每个 scope 至少三次正确性 Replay |
| 证据 | Commit、NPU ID、Library SHA256、脚本 SHA256、JSON、日志、Evidence SHA256 齐全 |

建议顺序：先 `smoke`，再 `v07`，然后 `v08/v09/v10`。优先使用 NPU 7；若被占用，按既有资源门控规则选择 NPU 6 或 0。

## 7. 运行方式

在目标 A5 主机创建独立 worktree，避免覆盖现有 C2.2 验证工作区：

```bash
KVIP=/tmp/KVIP-nextgen-v4-b4-plan-bf8665b3
BRANCH=experiment/nextgen-v4-c22-deviceplan-kernel-integration
WT=/tmp/KVIP-nextgen-v4-c221

git -C "$KVIP" fetch origin "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"
SHA=$(git -C "$KVIP" rev-parse "refs/remotes/origin/$BRANCH")
git -C "$KVIP" worktree add --detach "$WT" "$SHA"
test "$(git -C "$WT" rev-parse HEAD)" = "$SHA"
test -z "$(git -C "$WT" status --porcelain)"
```

使用 C2.2 已验证统一库，先执行 smoke：

```bash
CANN=/usr/local/Ascend/cann-9.2.1
LIB=/path/to/verified/c2-unified/libv9_bridge.so
PYTHON=/usr/local/python3.12.13/bin/python3
OUT=/tmp/nextgen-c221-smoke-npu7-20261130

mkdir -p "$OUT"
PYTHON="$PYTHON" bash "$WT/tests/operators/lifetch/experiments/run_nextgen_v4_c2_status_npu.sh" \
  "$CANN" "$LIB" smoke 7 "$OUT" 2>&1 | tee "$OUT/runner.stdout.log"

grep -Fx C2_2_1_DEVICEPLAN_KERNEL_PASS "$OUT/runner.stdout.log"
grep -Fx C2_2_STATUS_NPU_PASS "$OUT/runner.stdout.log"
sha256sum -c "$OUT/evidence-sha256.txt"
```

smoke 通过后，对 `v07`、`v08`、`v09`、`v10` 分别使用独立 OUTPUT_DIR 执行同一 Runner。禁止复用已有输出目录。

## 8. 当前状态与下一阶段

截至本报告：

- C2.2 旧路径 V07～V10：**已通过**。
- C2.2.1 Count / Adaptive DevicePlan Pack + H2D + Kernel Binding：**代码已提交，尚未在目标机执行**。
- C2.2.1 NPU smoke：待执行。
- C2.2.1 V07～V10：待执行。
- Planner 开销与 H2D 开销的端到端净收益：仍需单独测量；当前 Graph P50 不包含 Planner 和 H2D。新增的 `pack_once_us` 是一次 `mtp_plan + PackDevicePlan` Host 调用时间；`h2d_submit_sync_once_us` 是一次 H2D 提交并等待 Stream 完成的时间，不含随后用于证据校验的 D2H 回读。每种策略目前只采一个样本，只能用于成本初判，不能视为稳定 P50/P95。
- Device-side Completion Dependency Guard：尚未实现；当前阶段间仍采用 Host 同步和检查。
- Full Finalize / Resolve / Fetch Forward：尚未接入。

C2.2.1 全部验收通过后，才进入 C2.3：persistent Workspace / Context allocation 与 staged execution 生命周期整合。此时仍不默认启用生产 Forward。
