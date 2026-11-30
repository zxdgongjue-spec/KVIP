# NextGen V4-C2.2.1：DevicePlan 直连 Score / Local / Global

- 日期：2026-11-30
- 仓库：`zxdgongjue-spec/KVIP`
- 开发分支：`experiment/nextgen-v4-c22-deviceplan-kernel-integration`
- 基线：`09e77c21540d505c61694b0d8cd9c657081ccb09`
- 实现提交链（报告创建前）：`5a3019a909582d56aa2ff1c8a55d250f1e9f85c7` → `3bfb0f2e13bb5ed545a708397aa5b6ff7e9f4320` → `3db6546c1e75ad6f22c51bbb946ea5fced50a845` → `37fd2b4f1f60f03e7fe5e82f4cd13f563cdfec24` → `cfba81e6723e114fd9f1c291a333fd39d4be57ca`
- 目标 SoC：`Ascend950DT_9582`
- CANN：9.2.1
- 状态：**C2.2.1 Smoke 与 V07 的 DevicePlan Pack/H2D/Kernel 验证已通过；V08～V10 待执行**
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
- C2.2.1 Count / Adaptive DevicePlan Pack + H2D + Kernel Binding：**Smoke、V07、V08 已在 NPU 7 通过**。
- C2.2.1 NPU smoke：**PASS**，输出目录 `/tmp/nextgen-c221-smoke-npu7-20261130`。
- C2.2.1 V07：**PASS**，输出目录 `/tmp/nextgen-c221-v07-npu7-20261130`。
- C2.2.1 V08：**PASS**，输出目录 `/tmp/nextgen-c221-v08-npu7-20261130`。
- C2.2.1 V09～V10：待执行。
- Planner 开销与 H2D 开销的端到端净收益：仍需单独测量；当前 Graph P50 不包含 Planner 和 H2D。新增的 `pack_once_us` 是一次 `mtp_plan + PackDevicePlan` Host 调用时间；`h2d_submit_sync_once_us` 是一次 H2D 提交并等待 Stream 完成的时间，不含随后用于证据校验的 D2H 回读。每种策略目前只采一个样本，只能用于成本初判，不能视为稳定 P50/P95。
- Device-side Completion Dependency Guard：尚未实现；当前阶段间仍采用 Host 同步和检查。
- Full Finalize / Resolve / Fetch Forward：尚未接入。

C2.2.1 全部验收通过后，才进入 C2.3：persistent Workspace / Context allocation 与 staged execution 生命周期整合。此时仍不默认启用生产 Forward。


## 9. C2.2.1 NPU 实测增补（2026-11-30）

### 9.1 Smoke

目标环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7；统一库复用 C2.2 已验证的 `libv9_bridge.so`。

证据目录：`/tmp/nextgen-c221-smoke-npu7-20261130`。

- Runner Commit：`c5b6cd1a8df57db63c29ce6f6838a29f24243d66`
- 独立 staging 测试：61 Tasks / 6688 Bytes，Host 与 Device image SHA256 一致。
- Kernel Smoke：Count 32 Tasks；Adaptive 32 Tasks。
- 两种策略均通过 DevicePlan H2D、Binding、Score、Eager TopK、Graph Replay、Exact Order。
- Count / Adaptive DevicePlan SHA256 相同：`e8362e6c3d4d93c3aaf8a7faa763f43d683bbce5287978621951eb0e7493bf4e`。该输入下两种策略生成相同任务描述，不代表 Adaptive 功能未生效。

Smoke Graph Replay P50（μs）：

| 策略 | Score | Three-stage | Direct |
|---|---:|---:|---:|
| Count | 33.063 | 55.703 | 44.790 |
| Adaptive | 33.238 | 55.644 | 不适用 |

### 9.2 V07

证据目录：`/tmp/nextgen-c221-v07-npu7-20261130`。

V07 输入：B=16，H=512K，2 个长请求 + 14 个短请求；实际有效 Query=64。

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 44 |
| selected_label | 0（Count） | 2（Split4） |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| Planner model | 837.6257 | 341.3520 |
| Planner oracle 单次调用（μs） | 68.13 | 187.79 |
| Max clipped tiles | 4096 | 1024 |
| DevicePlan Pack（μs） | 27.74 | 170.76 |
| H2D submit + stream synchronize（μs） | 126.61 | 46.98 |
| Score P50（μs） | 734.404 | 206.032 |
| Three-stage P50（μs） | 882.639 | 260.438 |
| Direct P50（μs） | 870.780 | 不适用 |

Adaptive 相对 Count 的 Score P50 降低约 71.95%，Three-stage P50 降低约 70.49%，Three-stage 加速比约 3.39x。

Planner 标签来自 `planner_core.hpp`：`Count=0`、`Split2=1`、`Split4=2`、`Split8=3`。因此 V07 Adaptive 实际选择的是 **Split4 候选**，不是 General/Effective 候选。`selected_mode=0` 是 Planner 内部的 cost/clip mode，不表示退回 Count；Adaptive 外层仍以 `mtp_plan(..., mode=1)` 进入候选选择，且最终 `selected_label=2`、`gate=0`、Tasks=44。

### 9.3 与 C2.2 旧 Binding 路径对照

用户此前提供的 C2.2 V07 旧路径 Three-stage P50 为 Count 882.428 μs、Adaptive 260.404 μs。C2.2.1 DevicePlan 直连路径分别为 882.639 μs、260.438 μs，差异约 +0.024% / +0.013%。

在当前样本与测量方法下，**DevicePlan 直连没有显示可辨识的 Kernel 计算回归**。该对照只说明 Kernel Graph Replay 的计算时间基本保持；不代表 Host Pack/H2D 成本已被抵消。

### 9.4 计时口径与重要限制

1. `planner_one_call_us` 来自 `geometry()` 中独立调用 `mtp_plan` 生成测试 Oracle 的计时。
2. `device_plan_pack_once_us` 来自 `kvip_nextgen_pack_device_plan`；该 API 内部本身执行一次 `mtp_plan`，再执行 `PackDevicePlan`。因此 Pack 计时已经包含 Planner + Pack，**不得将 `planner_one_call_us` 与 `pack_once_us` 相加作为生产路径成本**。测试额外调用 Planner 是为了与独立 Oracle 逐字段比对；生产路径应只规划一次。
3. `h2d_submit_sync_once_us` 包含 H2D 提交和 `stream.synchronize()`，不含随后用于证据校验的 D2H 回读。Planner/Pack/H2D 目前各策略只有单样本，不能视为稳定 P50/P95。
4. 当前测试在 H2D 后立即同步、D2H 回读并逐字节比对，再启动 Kernel。因此它验证了 DevicePlan 内容与 Kernel Binding 的正确性，但**尚未验证不做 Host 同步时 H2D 与后续 Kernel 在同一 Stream 上的异步排队、重叠和 Host Buffer 生命周期**。
5. 61 Tasks 是独立 staging 测试输入；V07 Kernel 执行实际是 Count 32 Tasks、Adaptive 44 Tasks。44 Tasks 已实际走过 Score / Local / Global；61 Tasks 尚未走完整 Kernel 链。

### 9.5 当前验收结论与后续

- Smoke：PASS。
- V07：PASS；44-Task Adaptive Plan 已实际驱动三阶段 Kernel，Exact Local/Final Order 通过。
- C2.2.1 仍未全部完成：V09、V10 待执行。
- 下一步按顺序完成 V09、V10，保持每个场景独立输出目录、NPU 资源门控、Commit/Library/Input SHA256 和 Evidence SHA256。
- 四场景完成后，增加专门的异步链路测试：Host pinned buffer 生命周期、H2D 后不立即 Host synchronize、同一 Stream 上依序 launch Score/Local/Global、最终一次同步并检查 Completion/Guard/Exact TopK。
- 随后再测 Planner+Pack+H2D+三阶段 Kernel 的端到端成本；当前 Graph Replay P50 不含 Host 侧成本。
- C2.3 Persistent Workspace / Context allocation 仍应等待上述验证完成，不提前接入生产 Forward。


### 9.6 V08

证据目录：`/tmp/nextgen-c221-v08-npu7-20261130`。

目标环境与 Smoke/V07 一致：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7。Runner Commit：`c5b6cd1a8df57db63c29ce6f6838a29f24243d66`。

验收标记：

- `C2_2_DEVICE_PLAN_H2D_PASS`：独立 staging 测试通过，61 Tasks / 6688 Bytes。
- Count 与 Adaptive 均输出 `V3B_DEVICE_PLAN_H2D_PASS` 和 `V3B_DEVICE_PLAN_BINDING_PASS`。
- Count / Adaptive 均通过 Score、Eager TopK、Graph Replay。
- `V3B_CASE_PASS v08`：Local Order、Final Order 全部精确。
- `C2_2_1_DEVICEPLAN_KERNEL_PASS`、`C2_2_STATUS_NPU_PASS` 及 Evidence SHA256 校验全部通过。

Planner 选择结果：

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 46 |
| selected_label | 0（Count） | 3（Split8） |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| Planner model | 830.4190 | 239.0185 |
| Planner oracle 单次调用（μs） | 68.88 | 162.13 |
| Max clipped tiles | 4096 | 512 |
| DevicePlan Pack（μs） | 28.35 | 142.82 |
| H2D submit + stream synchronize（μs） | 127.26 | 42.57 |

Planner 标签来自 `planner_core.hpp`：`Count=0`、`Split2=1`、`Split4=2`、`Split8=3`。因此 V08 Adaptive 明确选择 **Split8**，并产生 46 Tasks；不是 General/Effective 候选。该策略的 `gate=0`，表示没有触发 Planner 的收益门控回退。

Graph Replay P50（μs）：

| 指标 | Count | Adaptive | 降幅 |
|---|---:|---:|---:|
| Score | 733.229 | 118.182 | 83.88% |
| Three-stage | 880.539 | 156.259 | 82.25% |
| Direct | 868.192 | — | — |

Three-stage 加速比约 **5.64x**。该结果仅代表 Graph Replay 的 Kernel 执行时间，不包含 Host Planner、Pack、H2D 和同步成本。

DevicePlan / H2D 证据：

| 策略 | DevicePlan Tasks | Pack SHA256 | H2D submit + sync（μs） |
|---|---:|---|---:|
| Count | 32 | `00e6bbfa30eec568ae504a990c40a00425daf9ed866ba8309c1726c43717a38e` | 127.26 |
| Adaptive | 46 | `117fb0b12e1093c38ab37bc4b5f174fd5adc2f71a5523c8c06f7f26804180856` | 42.57 |

字段 Binding 均指向同一份 6688 Bytes DevicePlan 的固定偏移：Score Control=0、Local Control=32、Global Control=64、QueueOffsets=96、Tasks=256、RowOffsets=4352、RowIds=4640。

### 9.7 C2.2 旧路径对照与解释

此前 C2.2 V08 旧 Binding 路径 Three-stage P50：Count 875.36 μs、Adaptive 153.34 μs。C2.2.1 DevicePlan 直连路径分别为 880.539 μs、156.259 μs，当前单次结果分别高约 0.59%、1.90%。

这组差异不足以单独判断为确定性回归或噪声：当前数据没有提供多轮分布、置信区间或配对采样。现阶段可得出的结论是，DevicePlan 直连后 V08 的 Kernel 仍保持相近量级的 Graph Replay 性能，同时完成了真实 DevicePlan Binding 验证；是否存在小幅计算开销，需在统一条件下做重复配对测量。

### 9.8 阶段状态更新

截至本次 V09 结果：

| 验证项 | 状态 |
|---|---|
| C2.2.1 Smoke | PASS |
| C2.2.1 V07 | PASS |
| C2.2.1 V08 | PASS |
| C2.2.1 V09 | PASS |
| C2.2.1 V10 | 待执行 |
| H2D 不立即 Host synchronize 的同流异步链 | 待验证 |
| Planner + Pack + H2D + Kernel 完整端到端成本 | 待测量 |

V08 是第二个通过 DevicePlan 直连 Kernel 的变长场景，并证明 Planner 在该输入下能够从 Count 切换到 Split8，产生 46 Tasks，且三阶段 Exact TopK 检查通过。V09 又验证了 8 长 + 8 短序列结构下的 Fill 配对填充候选，产生 48 Tasks 并通过三阶段 Exact TopK。两者仍不构成完整生产 Forward 或端到端收益验收。


### 9.9 V09

证据目录：`/tmp/nextgen-c221-v09-npu7-20261130`。

目标环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7。Runner Commit：`c5b6cd1a8df57db63c29ce6f6838a29f24243d66`。

V09 测试形状来自 `nextgen_v3b_topk_test.py`：

- B=16，H=512K。
- 前 8 个请求的 key length 为 512K，后 8 个请求为 128K。
- `actual_q` 为 `[3,4]` 交替重复 8 次。
- 可见长度 gap 模式为 `[0,128,129,255]` 重复 4 次。
- 这是明确的 8 长 + 8 短请求混合形态，不是均匀长序列负载。

验收标记：

- 独立 staging：61 Tasks / 6688 Bytes，H2D staging gate 通过。
- Count 与 Adaptive 均通过 DevicePlan H2D 和固定偏移 Binding。
- 两种策略均通过 Score、Eager TopK、Graph Replay。
- `V3B_CASE_PASS v09`：Count Direct、Count Merge、Adaptive Merge 的 Local Order / Final Order 全部精确。
- `C2_2_1_DEVICEPLAN_KERNEL_PASS`、`C2_2_STATUS_NPU_PASS` 和 Evidence SHA256 全部通过。

#### Planner 选择：Fill 配对填充，而不是 Split16 或 General

`planner_core.hpp` 的枚举为：

`Count=0, Split2=1, Split4=2, Split8=3, Fill=4, Equal=5, General=6`。

因此 V09 的 `selected_label=4` 明确表示 **Fill**。不能把它解释为 Split16，也不能解释为 General/Effective。

Fill 候选的准入条件是：输入中恰好有 8 个最短序列和 8 个最长序列，且两者长度不同。V09 正好满足该条件。其配对构造如下：

- 长序列：512K = 4096 个 128-Token Tile。
- 短序列：128K = 1024 个 Tile。
- 目标单队列负载：`(4096 + 1024 + 1) / 2 = 2560` 个 Tile。
- 每个长序列的每个 Query Group 切成两段：前段 2560 Tiles，尾段 1536 Tiles。
- 与其配对的短序列保留为 1024 Tiles 的完整任务。
- 第一组 16 个队列各接收一个长序列前段：2560 Tiles。
- 另一组 16 个队列各接收一个短序列完整任务和一个长序列尾段：1024 + 1536 = 2560 Tiles。

因此 32 个物理队列均被填充，按 Planner 的 Tile-load 计量，每个队列目标负载均为 2560 Tiles；每个 Query Group 形成 3 个 Task，总计 16 × 3 = 48 Tasks。这是 Fill 候选的核心：**把长序列拆出的尾段与短序列配对填入同一队列，减少长短任务造成的队列负载不均。**

该解释对应当前 Planner 的 `eight_eight()`、`paired()` 实现及 V09 的实际输入。它描述的是 Planner 的 Tile 工作量模型，不应等同于对所有运行时访存、有效 Query 或 AIV 执行时间的严格等量保证。

#### Planner 与 DevicePlan 数据

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 48 |
| selected_label | 0（Count） | 4（Fill） |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| Planner model | 862.4762 | 667.9489 |
| Planner oracle 单次调用（μs） | 67.17 | 213.52 |
| Max clipped tiles | 4096 | 2560 |
| DevicePlan Pack（μs） | 30.16 | 186.75 |
| H2D submit + stream synchronize（μs） | 144.32 | 49.39 |

Adaptive 的 Planner model 比 Count 低约 22.55%。这里的 `planner_one_call_us` 是测试 Oracle 单独调用计时；`pack_once_us` 已包含一次 Planner + Pack，不得将两者相加。

DevicePlan SHA256：

| 策略 | Tasks | DevicePlan SHA256 |
|---|---:|---|
| Count | 32 | `af6e7a92a0c89ee7069d49f8283e0a18e29b86a4e855e3cc4596a7bce9d70e85` |
| Adaptive | 48 | `46a3b6643b0f3a07e7f75be7d36830fa014d4bd5f2b702ad7ad519faf970175c` |

#### Kernel Graph Replay P50

| 指标 | Count | Adaptive | 降幅 |
|---|---:|---:|---:|
| Score | 741.502 | 480.519 | 35.20% |
| Three-stage | 892.881 | 587.096 | 34.25% |
| Direct | 880.541 | — | — |

Three-stage 加速比约 **1.52x**，绝对节省约 305.785 μs。V09 的收益低于 V07/V08，但仍有明确正收益；这使 V09 成为检验动态分核收益边界的重要样本。

#### Host 成本初步观察

按当前单次计时直接相加，Count 的 Pack + H2D submit/sync 为 174.48 μs，Adaptive 为 236.14 μs，Adaptive 的观测增量为 61.66 μs；而 Three-stage Graph Replay P50 节省 305.785 μs。

这只能作为成本初判，**不能据此宣称端到端净收益为 244.12 μs**：Pack/H2D 各只有单次测量，H2D 计时包含显式 Stream Synchronize；Graph Replay 的重复执行与生产中每个新 Batch 重新规划/搬运的生命周期尚未对齐。完整端到端结论必须由同一批输入、配对采样、明确每批 Plan 更新频率的完整链路测量得出。

#### 与 C2.2 旧 Binding 路径对照

此前 C2.2 V09 旧路径 Three-stage P50：Count 895.64 μs、Adaptive 590.13 μs。C2.2.1 DevicePlan 直连路径分别为 892.881 μs、587.096 μs，当前单次结果分别低约 0.31%、0.51%。这没有显示可辨识的 Kernel 计算回归，但仍需多轮配对采样确认。

### 9.10 C2.2.1 阶段状态（V09 更新）

| 验证项 | 状态 |
|---|---|
| C2.2.1 Smoke | PASS |
| C2.2.1 V07 | PASS |
| C2.2.1 V08 | PASS |
| C2.2.1 V09 | PASS |
| C2.2.1 V10 | 待执行 |
| H2D 不立即 Host synchronize 的同流异步链 | 待验证 |
| Planner + Pack + H2D + Kernel 完整端到端成本 | 待测量 |

下一步完成 V10，再统一审视 V07～V10 的 Planner 选择、任务数、最大 Tile 负载、Kernel 收益和 Host 成本。随后实现独立的同流异步链验证，不能把当前“Async API + 立即 Synchronize”的测试误认为已经验证了异步流水。
