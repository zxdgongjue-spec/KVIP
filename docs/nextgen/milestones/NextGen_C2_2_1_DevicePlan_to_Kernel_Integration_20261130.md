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
- C2.2.1 Smoke、V07～V10 五组 NPU 验证均已 PASS；剩余工作是异步 H2D 同流链路与完整端到端成本验证。
- V09、V10 已完成，所有场景均保留独立输出目录、NPU 资源门控、Commit/Library/Input SHA256 和 Evidence SHA256。
- 下一阶段增加专门的异步链路测试：Host pinned buffer 生命周期、H2D 后不立即 Host synchronize、同一 Stream 上依序 launch Score/Local/Global、最终一次同步并检查 Completion/Guard/Exact TopK。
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

截至本次 V10 结果：

| 验证项 | 状态 |
|---|---|
| C2.2.1 Smoke | PASS |
| C2.2.1 V07 | PASS |
| C2.2.1 V08 | PASS |
| C2.2.1 V09 | PASS |
| C2.2.1 V10 | PASS |
| H2D 不立即 Host synchronize 的同流异步链 | 待验证 |
| Planner + Pack + H2D + Kernel 完整端到端成本 | 待测量 |

V08 证明 Planner 在该输入下从 Count 切换到 Split8，产生 46 Tasks；V09 验证 8 长 + 8 短序列下的 Fill 配对填充，产生 48 Tasks；V10 验证长短序列与有效 Query/可见长度差异并存时，Planner 选择 Split4，产生 44 Tasks。三者均通过三阶段 Exact TopK。以上仍不构成完整生产 Forward 或端到端收益验收。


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

V10 已通过。下一步统一审视 V07～V10 的 Planner 选择、任务数、最大 Tile 负载、Kernel 收益和 Host 成本；随后实现独立的同流异步链验证。当前测试虽然调用 Async H2D API，但立即执行 Stream Synchronize，因此不能认定已经验证了异步流水。


### 9.11 V10

证据目录：`/tmp/nextgen-c221-v10-npu7-20261130`。

目标环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7。Runner Commit：`c5b6cd1a8df57db63c29ce6f6838a29f24243d66`。

V10 测试形状来自 `nextgen_v3b_topk_test.py`：

- B=16，H=512K。
- Key Length：前 2 个请求 512K，后 14 个请求 64K。
- `actual_q=[3,4,4,4]	imes4)，总计 60 个有效 Query。
- 可见长度 gap：`[0,128,129,255]	imes4`；每个请求的有效 Query 使用连续 causal visible ends，剩余 Query lane 为 padding。
- 与 V07 的 Key Length 分布相同，但 V10 额外引入有效 Query 数量变化和非零 visible gap。

验收标记：

- 独立 DevicePlan staging：61 Tasks / 6688 Bytes，`C2_2_DEVICE_PLAN_H2D_PASS`。
- Count 与 Adaptive 均通过 DevicePlan H2D 和固定偏移 Binding。
- Count / Adaptive 均通过 Score、Eager TopK、Graph Replay。
- `V3B_CASE_PASS v10`：Count Direct、Count Merge、Adaptive Merge 的 Local Order / Final Order 全部精确。
- `C2_2_1_DEVICEPLAN_KERNEL_PASS`、`C2_2_STATUS_NPU_PASS` 和 Evidence SHA256 全部通过。

#### Planner 选择与任务构成

Planner 枚举：`Count=0, Split2=1, Split4=2, Split8=3, Fill=4, Equal=5, General=6`。V10 的 `selected_label=2`，因此实际选择 **Split4**，不是 General/Effective。

Key Length 转换为 128-Token Tile：

- 长请求：512K / 128 = 4096 Tiles，共 2 个请求。
- 短请求：64K / 128 = 512 Tiles，共 14 个请求。
- 原始计划为每个请求两个 Query Group，共 32 个任务。
- Split4 将 2 个长请求的 4 个 Query Group 各切为 4 片：16 个长任务。
- 14 个短请求仍各保留两个 Query Group：28 个短任务。
- 总计 16 + 28 = 44 Tasks；每个长任务为 1024 Tiles，Planner 报告 Max clipped tiles=1024。

这里需要区分两个输入作用：切片的基础边界由 Key Length 决定；Planner 的 Geometry / Feature / Cost 还会读取 64 个 visible ends，识别有效 Query 数量、可见长度和裁剪后的工作量。因此 V10 验证了该 Split4 计划在 60 个有效 Query 与非零 visible gap 下仍正确执行，但不能据此声称 Split4 的分片拓扑是由 `actual_q` 单独驱动的。

#### Planner 与 DevicePlan 数据

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 44 |
| selected_label | 0（Count） | 2（Split4） |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| Planner model | 837.6257 | 341.1582 |
| Planner oracle 单次调用（μs） | 69.43 | 193.53 |
| Max clipped tiles | 4096 | 1024 |
| DevicePlan Pack（μs） | 32.41 | 179.57 |
| H2D submit + stream synchronize（μs） | 141.87 | 44.19 |

Adaptive Planner model 比 Count 低约 59.27%。`planner_one_call_us` 是独立 Oracle 调用时间；`pack_once_us` 已包含一次 `mtp_plan` + Pack，不能将两者相加。

DevicePlan SHA256：

| 策略 | Tasks | SHA256 |
|---|---:|---|
| Count | 32 | `025bf23fc7a841234d55b34d0f869aed4abcd3d8a41c9a9a792926a3da9c17be` |
| Adaptive | 44 | `d3cb3442017f41b3cc02c10ec955958728db39bdef6cd650e4d6353c115af8cb` |

这两个 SHA256 与 V07 相同，说明在当前输入下，虽然有效 Query 和 visible gap 改变，最终 DevicePlan 的任务/队列描述仍与 V07 一致；这不是错误，因为 visible ends 不直接存放在 DevicePlan 中，而是通过独立 Kernel Binding 提供。

#### Kernel Graph Replay P50

| 指标 | Count | Adaptive | 降幅 |
|---|---:|---:|---:|
| Score | 738.062 | 208.755 | 71.72% |
| Three-stage | 886.459 | 263.665 | 70.26% |
| Direct | 874.801 | — | — |

Three-stage 加速比约 **3.36x**，绝对节省约 622.793 μs。该结果是 Graph Replay Kernel P50，不包含 Host Planner、Pack、H2D 和同步成本。

#### Host 成本初步观察

Pack + H2D submit/synchronize 的单次观测值：

- Count：32.41 + 141.87 = 174.28 μs。
- Adaptive：179.57 + 44.19 = 223.76 μs。
- Adaptive 观测增量：49.48 μs。

这些是单次 Host 测量，不是稳定分位数；H2D 计时包含立即 Stream Synchronize。不能把它们与 Graph Replay P50 直接拼接成生产端到端净收益。

#### V07 与 V10 的对照意义

V07 与 V10 的 Key Length 完全相同，均为 2×512K + 14×64K；二者均选择 Split4、44 Tasks，且 DevicePlan SHA256 相同。V07 为 64 个有效 Query、无 gap；V10 为 60 个有效 Query，并引入可见长度 gap。

| 指标 | V07 | V10 |
|---|---:|---:|
| Count Three-stage P50（μs） | 882.639 | 886.459 |
| Adaptive Three-stage P50（μs） | 260.438 | 263.665 |
| Adaptive 降幅 | 70.49% | 70.26% |
| Adaptive Tasks | 44 | 44 |
| Adaptive 策略 | Split4 | Split4 |

两组结果的 Adaptive P50 相差约 1.24%，Count P50 相差约 0.43%。当前单次场景数据表明，在该 Key Length 形状下，减少有效 Query 并引入 visible gap 没有改变 Planner 选择或造成明显 Kernel 性能变化；要判断其统计显著性仍需重复配对采样。

### 9.12 C2.2.1 阶段总验收与边界

#### 五组验证矩阵

| 场景 | Adaptive 策略 | Tasks | Count P50（μs） | Adaptive P50（μs） | 降幅 |
|---|---|---:|---:|---:|---:|
| Smoke | Count / Gate | 32 | 55.703 | 55.644 | 0.11% |
| V07 | Split4 | 44 | 882.639 | 260.438 | 70.49% |
| V08 | Split8 | 46 | 880.539 | 156.259 | 82.25% |
| V09 | Fill | 48 | 892.881 | 587.096 | 34.25% |
| V10 | Split4 | 44 | 886.459 | 263.665 | 70.26% |

说明：Smoke 的 Adaptive 因收益 Gate 选择 Count 等价计划，不能把它解读为动态切分收益场景。表内均为 Graph Replay Three-stage P50；不含 Host 侧成本。

#### 已经证明的内容

1. DevicePlan 固定 ABI（6688 Bytes）及其字段偏移已经通过 Host Pack、H2D 字节比对和 Kernel Binding 验证。
2. Count 与 Adaptive DevicePlan 均能驱动真实 Score / Local TopK / Global TopK Kernel。
3. Smoke、V07、V08、V09、V10 的 Eager 与 Graph Replay 正确性检查通过；Exact Local/Final TopK、Completion 和 Guard 检查通过。
4. Planner 在不同输入下实际选择 Count/Gate、Split4、Split8、Fill 等不同候选；V07～V10 均获得正向 Kernel Graph Replay 收益。

#### 尚未证明、不得提前宣称的内容

1. **同流异步流水尚未验收。** 当前 `aclrtMemcpyAsync` 后立即 `stream.synchronize()`，然后才启动 Score/Local/Global。它证明了异步 API 的 H2D 数据正确性，不证明 H2D → Score → Local → Global 无中间 Host 同步的连续执行。
2. **端到端净收益尚未验收。** 当前 Graph Replay P50 排除了 Planner/Pack/H2D/同步；Host 侧数据是单次样本。
3. **生产 Forward 尚未接入。** 当前是隔离的 C2 DevicePlan/Kernel 验证路径，不等于已完成生产 LI Forward、Fetch、Finalize/Resolve 的完整替换。
4. **生产级稳定性尚未验收。** 仍需多轮配对采样、重复执行、并发/资源压力及异常路径测试。

#### 下一阶段：C2.2.2 Same-Stream Async Chain

建议先保持 Kernel、DevicePlan ABI 和生产 Forward 不变，增加独立测试路径，按以下顺序验证：

1. 在启动任何异步拷贝前，完成输出/Completion Buffer 初始化；生成并校验 pinned Host DevicePlan。
2. 在同一个 NPU Stream 上调用 `kvip_nextgen_stage_device_plan`，不立即调用 Host Synchronize。
3. 紧接着在同一个 Stream 上依次调用 Score、Local TopK、Global TopK；三个 Host Wrapper 均不得隐式同步。
4. 从 H2D 提交到最后一个 Kernel 完成前，持续持有 pinned Host DevicePlan 引用且禁止修改；DevicePlan 的 Device Buffer、Binding 和所有 Kernel 输入也保持存活。
5. 仅在 Global TopK 入队后执行一次 Stream Synchronize；随后回读 DevicePlan、Completion、Guard 和 TopK 结果，逐字节/逐元素校验。
6. Count 与 Adaptive 均执行；至少重复多轮，检查 H2D/Kernel 顺序、Host Buffer 生命周期、Completion epoch、Exact TopK 和错误返回。

该测试通过后，再做 Planner + Pack + H2D + Score + Local + Global 的端到端配对计时，分别报告 Host 规划、Pack、H2D 提交、等待/同步、Kernel 和总延迟。之后再决定是否进入 C2.3 Persistent Workspace / Context allocation；在此之前不接入生产 Forward。


### 9.13 C2.2.2 Same-Stream Async Chain：测试实现已提交，等待 NPU 验证

在 C2.2.1 五组场景完成后，新增了 opt-in 的同流异步验证路径。该改动仅修改实验测试代码和 Runner，不修改 Kernel、DevicePlan ABI、C++ Host Wrapper 或生产 Forward；默认关闭时，原 C2.2.1 测试行为保持不变。

实现文件：

- `tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py`
  - 新增 `prepare_device_plan()`：完成 pinned Host DevicePlan Pack、ABI 字段检查和 Device Buffer 分配，不提交 H2D。
  - 新增 `enqueue_device_plan()`：在调用者指定的 Stream 上提交 `kvip_nextgen_stage_device_plan`；异步模式不立即 Host Synchronize。
  - 新增 `--async-chain`：先完成所有 NPU Tensor / Binding 创建及输出 Buffer 初始化，再提交 H2D；随后在同一 Stream 上依次提交 Score、Local TopK、Global TopK，只在 Global 入队后显式同步一次。
  - pinned Host DevicePlan 由状态对象的 `keep` 持有，直到最终 Stream Synchronize；同步后再回读 DevicePlan 并与 Host 原始 6688 Bytes 逐字节比对。
  - 最终检查 Score、Completion、Guard、Local TopK、Global TopK Exact Order。
- `tests/operators/lifetch/experiments/run_nextgen_v4_c2_status_npu.sh`
  - 新增环境开关 `NEXTGEN_C2_ASYNC_CHAIN=1`。
  - 默认 `0` 时保持 C2.2.1 原路径；设为 `1` 时传递 `--async-chain`，并要求 Count 与 Adaptive 均出现 `V3B_ASYNC_CHAIN_PASS`。
  - 两种模式继续使用相同的输入哈希、Library 哈希和 Evidence SHA256 归档。

实现后的预期 Stream 顺序：

```text
Host: Pack + validate pinned DevicePlan
Host: allocate DevicePlan + all other device buffers / bindings
Stream: reset output / completion buffers
Stream: aclrtMemcpyAsync(DevicePlan H2D)
Stream: Score
Stream: Local TopK
Stream: Global TopK
Host: one explicit stream synchronize
Host: verify DevicePlan bytes + Completion + Guard + Exact TopK
```

关键审计点：

1. H2D 被推迟到所有其他 NPU Tensor 和 Binding 创建完成之后，避免在 H2D 与 Global Kernel 之间再创建可能触发 Host→Device 数据搬运的 Binding Tensor。
2. 输出和 Completion Buffer 初始化在 H2D 之前完成；H2D 后不再插入 reset 操作。
3. H2D 与三个 Kernel 使用同一个 `stream.npu_stream`；三个 C++ Kernel Wrapper 仅调用对应 `aclrtlaunch_*`，不执行隐藏 Stream Synchronize。
4. pinned Host Buffer 保持引用且不被修改，直到最终同步完成。
5. DevicePlan D2H 回读与逐字节校验发生在最终同步之后，不参与 H2D→Global 的异步执行链。

代码提交记录：

- Same-stream test path 初始实现：`239a79d7f5c162dffa49b636297d464183041200`。
- Runner opt-in：`71279adebd1cded218f6cf458a574a0829abbb14`。
- H2D 推迟到 Binding 创建之后：`5264302d3eb3781121d2d204847808776f11c497`。
- Async chain marker 语义修正：`954dec2b4df882604e2ab6e71ca97dc121b1b817`。
- Helper 注释修正：`b2c7bfd9393c55968a8bdad63e2ba2b1669f7da4`。
- 输出 Buffer 初始化提前到 H2D 之前：`471e730fd23786e9697d32a8b564eb8e9408cf1f`。

**状态：测试实现已提交；尚未在 Ascend NPU 上执行。** 不能把代码审计通过等同于异步链路运行通过。首轮先跑 Smoke，再跑 V07～V10，Count / Adaptive 两种计划均必须输出 `V3B_ASYNC_CHAIN_PASS`，Runner 最终输出 `C2_2_2_ASYNC_CHAIN_PASS`，并通过 Evidence SHA256 校验。


### 9.14 C2.2.2 Smoke：NPU 7 同流异步链首次通过

证据目录：`/tmp/nextgen-c222-async-smoke-npu7-20261130`。

执行环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7；测试 Commit：`85f1b2b52999e1c932ef1cd3f76a6f163428f549`；统一 Bridge：`/tmp/nextgen-v4-c21-unified.lnlIwW/on/libv9_bridge.so`。

最终 Gate：

- `C2_2_2_ASYNC_CHAIN_PASS`
- `C2_2_STATUS_NPU_PASS`
- `C2_2_2_ASYNC_SMOKE_PASS`
- Evidence SHA256 与 Input SHA256 全部通过。

Count 与 Adaptive 两种 Host 策略都通过同流链：

`DevicePlan H2D → Score → Local TopK → Global TopK → one explicit stream synchronize`。

两种策略均报告 `same_stream=true`、`host_sync_count_between_h2d_and_global=0`、`chain_sync_count=1`、`tasks=32`。同步后 DevicePlan 6688 Bytes 逐字节回读一致，Score、Completion、Guard、Local/Global Exact TopK 和 Graph Replay 检查通过。

Smoke 的 Planner 数据：

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 32 |
| selected_label | 0 | 0 |
| gate | 0 | 1 |
| model | 38.4951 | 38.4951 |
| planner_one_call_us | 70.94 | 24.30 |
| max_clipped_tiles | 64 | 64 |
| Score P50（μs） | 34.119 | 34.114 |
| Three-stage P50（μs） | 56.016 | 56.021 |

Adaptive 被 Gate 拒绝切分，故该 Smoke 只验证异步执行链和 Count 等价计划；它不验证 Split4 / Split8 / Fill 的异步执行。

#### H2D Host submit 计时观察与测试日志修正

`V3B_DEVICE_PLAN_H2D_ENQUEUED` 记录的 Host submit wall time：

- Count：1331.53 μs。
- Adaptive：24.48 μs。

Count 首次调用明显偏高，可能包含 Runtime / ACL 首次调用开销；这只是 Host API 提交区间的单次墙钟时间，不是 H2D DMA 传输耗时，也不能据此推断链路性能。后续场景应使用配对重复样本，区分首次调用与稳态提交成本。

Smoke 的最终 `V3B_DEVICE_PLAN_H2D_PASS` JSON 曾将 `h2d_submit_us` 打印为 null。审计发现是日志字段引用了未赋值的局部变量，而实际提交时间已经保存在 `st["plan_h2d_elapsed_us"]`，不影响 H2D 提交、Stream 排序、同步后 DevicePlan 比对或 Kernel 正确性。已在提交 `f174924a5bad56bd2ddcc3ee2254f7a0d0066c88` 修正日志取值并增加非空断言；Smoke 证据仍对应原测试 Commit，后续 V07 起使用修正后的版本。

**阶段判断：C2.2.2 的 Smoke 异步链路通过；进入真正的动态切分异步验证。下一场景 V07（Split4，2×512K + 14×64K）是首个关键验收点。**


### 9.15 C2.2.2 V07：Split4 动态切分同流异步通过

证据目录：`/tmp/nextgen-c222-async-v07-npu7-20261130`。

执行环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7；实际运行测试 Commit：`85f1b2b52999e1c932ef1cd3f76a6f163428f549`；统一 Bridge：`/tmp/nextgen-v4-c21-unified.lnlIwW/on/libv9_bridge.so`。

最终 Gate 全部通过：

- `C2_2_2_ASYNC_CHAIN_PASS`
- `C2_2_STATUS_NPU_PASS`
- `C2_2_2_V07_ASYNC_PASS`
- Evidence SHA256 与 Input SHA256 全部通过。

#### Count / Adaptive 结果

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 44 |
| selected_label | 0 | 2 |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| model | 837.6257 | 341.3520 |
| planner_one_call_us | 67.32 | 189.32 |
| max_clipped_tiles | 4096 | 1024 |
| Score P50（μs） | 733.566 | 205.298 |
| Three-stage P50（μs） | 882.158 | 259.954 |

Adaptive Three-stage 相对 Count 的加速比为 `882.158 / 259.954 = 3.394×`，耗时降低约 `70.53%`；Score P50 加速比为 `3.573×`。这属于当前 V07 输入和设备状态下的观测结果，不应外推为所有变长 Batch 的固定收益。

#### 异步链路验收

Count 与 Adaptive 均输出：

- `same_stream=true`
- `host_sync_count_between_h2d_and_global=0`
- `chain_sync_count=1`

Count 为 32 Tasks；Adaptive 为 44 Tasks。两条路径均通过 Score、Eager TopK、Graph Replay、Completion、Guard 和 Exact TopK 顺序检查。最终同步后 DevicePlan 回读校验通过，SHA256 分别为：

- Count：`025bf23fc7a841234d55b34d0f869aed4abcd3d8a41c9a9a792926a3da9c17be`
- Adaptive：`d3cb3442017f41b3cc02c10ec955958728db39bdef6cd650e4d6353c115af8cb`

因此，C2.2.2 已从 Smoke 的 Count 等价路径推进到真实 Split4 动态切分路径；这是异步链正确性的关键进展。

#### H2D Host submit 计时与证据版本说明

本次 `V3B_DEVICE_PLAN_H2D_ENQUEUED` 的 Host submit wall time：

| 路径 | Pack（μs） | H2D API submit wall time（μs） |
|---|---:|---:|
| Count | 31.14 | 1448.19 |
| Adaptive | 190.47 | 29.42 |

Count 的单次提交时间显著偏高，可能包含 ACL / Runtime 首次调用成本；它不是 DMA 传输耗时，不能作为 H2D 性能结论。Adaptive Pack 时间也明显高于 Count，后续应通过重复配对样本拆分首次调用、Host Pack、API submit 和最终 Stream 完成时间。

**日志版本注意：** 本次 V07 实际运行的 `TEST_COMMIT` 仍为 `85f1b2b52999e1c932ef1cd3f76a6f163428f549`，因此最终 `V3B_DEVICE_PLAN_H2D_PASS` 中的 `h2d_submit_us` 仍显示 null。该问题是 PASS 日志引用了未赋值局部变量，不影响本次实际 H2D、同流排序、最终同步后逐字节回读和 Kernel 正确性；日志取值及非空断言已在后续测试代码提交 `f174924a5bad56bd2ddcc3ee2254f7a0d0066c88` 修复。**本次 V07 证据必须保留原始 TEST_COMMIT，不得改标为修复后的版本。**

**阶段判断：C2.2.2 Smoke 与 V07 Split4 均通过。下一步按顺序验证 V08 Split8、V09 Fill、V10 Split4 + 有效 Query 变化；每个场景仍需 Count 与 Adaptive 两条链均通过，并分别归档原始日志、JSON、输入哈希和 Evidence 哈希。**


### 9.16 C2.2.2 V08：Split8 动态切分同流异步通过

证据目录：`/tmp/nextgen-c222-async-v08-npu7-20261130`。

执行环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7；测试 Commit：`fb0137ed6a2cb16cc4f7de257d7bf06bb0cfd008`；统一 Bridge：`/tmp/nextgen-v4-c21-unified.lnlIwW/on/libv9_bridge.so`。

最终 Gate 全部通过：

- `C2_2_2_ASYNC_CHAIN_PASS`
- `C2_2_STATUS_NPU_PASS`
- `C2_2_2_V08_ASYNC_PASS`
- Evidence SHA256 与 Input SHA256 全部通过。

#### Count / Adaptive 结果

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 46 |
| selected_label | 0 | 3 |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| model | 830.4190 | 239.0185 |
| planner_one_call_us | 81.65 | 158.61 |
| max_clipped_tiles | 4096 | 512 |
| Score P50（μs） | 728.831 | 113.256 |
| Three-stage P50（μs） | 875.608 | 151.646 |
| Direct P50（μs，仅 Count） | 864.152 | — |

Adaptive Three-stage 相对 Count 的加速比为 `875.608 / 151.646 = 5.773×`，Kernel P50 耗时降低约 `82.68%`；Score P50 加速比约 `6.434×`，耗时降低约 `84.46%`。Planner Model 预测值下降约 `71.22%`，但 Planner 实际调用时间从 `81.65 μs` 增至 `158.61 μs`。预测成本与实际 Host 规划耗时必须分开评价。

这些是 V08 输入和当前设备状态下的配对 Kernel Graph Replay 观测，不代表端到端 Forward 加速比，也不能直接与不同输入形态的 V07 横向比较。

#### 异步链路验收

Count 与 Adaptive 均输出：

- `same_stream=true`
- `host_sync_count_between_h2d_and_global=0`
- `chain_sync_count=1`

Count 为 32 Tasks；Adaptive 为 46 Tasks。两条路径均通过 Score、Eager TopK、Graph Replay、Completion、Guard 和 Exact TopK 顺序检查。最终同步后 DevicePlan 回读校验通过，SHA256 分别为：

- Count：`00e6bbfa30eec568ae504a990c40a00425daf9ed866ba8309c1726c43717a38e`
- Adaptive：`117fb0b12e1093c38ab37bc4b5f174fd5adc2f71a5523c8c06f7f26804180856`

两种策略的 DevicePlan 均为 6688 Bytes，绑定布局保持一致。

#### Host Pack / H2D 提交观测

| Host 阶段 | Count | Adaptive |
|---|---:|---:|
| DevicePlan Pack（μs） | 30.26 | 145.74 |
| H2D API submit wall time（μs） | 1576.24 | 42.97 |

Count 的单次提交 wall time 明显偏高，不能解释为 DMA 传输耗时；它可能包含 Runtime / ACL 首次调用成本。Adaptive Pack 为 145.74 μs，也应纳入完整链路成本评估。后续需要通过重复配对测量，分别统计首次调用和稳态 Host Pack、API submit、Stream 完成时间。

**阶段判断：C2.2.2 的 Smoke、V07 Split4、V08 Split8 均已通过同流异步验证。V08 证明 46 Tasks 的动态计划能够进入完整 Score → Local → Global 执行链。下一步继续 V09 Fill、V10 有效 Query 变化；随后单独验收 Host Planner + Pack + H2D + Kernel 的完整链路成本。**


### 9.17 C2.2.2 V09：Fill 动态切分同流异步通过

证据目录：`/tmp/nextgen-c222-async-v09-npu7-20261130`。

执行环境：Ascend950DT_9582 / CANN 9.2.1 / 物理 NPU 7；测试 Commit：`49e35584bf53dcc7ce8b7ee93c93feba595b3f6a`；统一 Bridge：`/tmp/nextgen-v4-c21-unified.lnlIwW/on/libv9_bridge.so`。

最终 Gate 全部通过：

- `C2_2_2_ASYNC_CHAIN_PASS`
- `C2_2_STATUS_NPU_PASS`
- `C2_2_2_V09_ASYNC_PASS`
- Evidence SHA256 与 Input SHA256 全部通过。

#### Count / Adaptive 结果

| 指标 | Count | Adaptive |
|---|---:|---:|
| Tasks | 32 | 48 |
| selected_label | 0 | 4 |
| selected_mode | 0 | 0 |
| gate | 0 | 0 |
| model | 862.4762 | 667.9489 |
| planner_one_call_us | 79.89 | 203.61 |
| max_clipped_tiles | 4096 | 2560 |
| Score P50（μs） | 746.269 | 485.032 |
| Three-stage P50（μs） | 897.953 | 592.309 |
| Direct P50（μs，仅 Count） | 885.975 | — |

Adaptive Three-stage 相对 Count 的加速比为 `897.953 / 592.309 = 1.516×`，Kernel P50 耗时降低约 `34.04%`；Score P50 加速比约 `1.539×`，耗时降低约 `35.01%`。Planner Model 预测值下降约 `22.55%`，但 Planner 实际调用时间从 `79.89 μs` 增至 `203.61 μs`，约为 Count 的 `2.55×`。预测成本与实际 Host 规划耗时必须分开评价。

V09 的 Fill 计划为 48 Tasks、max clipped tiles 2560。该结果是 V09 输入和当前设备状态下的配对 Kernel Graph Replay 观测，不代表端到端 Forward 加速比，也不能直接与不同输入形态的 V07/V08 横向比较。

#### 异步链路验收

Count 与 Adaptive 均输出：

- `same_stream=true`
- `host_sync_count_between_h2d_and_global=0`
- `chain_sync_count=1`

Count 为 32 Tasks；Adaptive 为 48 Tasks。两条路径均通过 Score、Eager TopK、Graph Replay、Completion、Guard 和 Exact TopK 顺序检查。最终同步后 DevicePlan 回读校验通过，SHA256 分别为：

- Count：`af6e7a92a0c89ee7069d49f8283e0a18e29b86a4e855e3cc4596a7bce9d70e85`
- Adaptive：`46a3b6643b0f3a07e7f75be7d36830fa014d4bd5f2b702ad7ad519faf970175c`

两种策略的 DevicePlan 均为 6688 Bytes，绑定布局保持一致。

#### Host Planner / Pack / H2D 提交观测

| Host 阶段 | Count | Adaptive |
|---|---:|---:|
| Planner one call（μs） | 79.89 | 203.61 |
| DevicePlan Pack（μs） | 81.90 | 310.64 |
| H2D API submit wall time（μs） | 3003.59 | 38.39 |

Planner + Pack 的观测值分别为 `161.79 μs` 和 `514.25 μs`。Adaptive 比 Count 多出 `352.46 μs`，而本轮 Three-stage Kernel P50 节省 `305.64 μs`。这构成一个明确的 Host 开销风险信号：如果这些阶段在真实 Forward 中按当前测量口径串行发生，Host 新增成本可能抵消甚至超过 Kernel 节省。但目前 Planner/Pack 单次 Host 计时与 Graph Replay P50 并非同一端到端测量，不能直接据此判定净收益为负；必须通过统一的端到端时间线和重复配对样本验证。

Count 的 H2D API submit wall time 为 `3003.59 μs`，Adaptive 为 `38.39 μs`，两者相差悬殊。这是 Host API 提交区间的单次墙钟时间，不是 DMA 传输耗时；很可能混入 Runtime / ACL 首次调用、初始化或系统调度因素。不得将其解释为 Count 的真实 H2D 慢 78 倍，也不得作为传输带宽结论。下一轮需要明确 warm-up、重复次数、配对顺序，并同时记录 API submit 与最终 Stream 完成时间。

**阶段判断：C2.2.2 的 Smoke、V07 Split4、V08 Split8、V09 Fill 均已通过同流异步验证。V09 证明 48 Tasks 的 Fill 计划能够进入完整 Score → Local → Global 执行链。当前最大的待解决问题已经不只是异步正确性，而是 Planner + Pack 的 Host 成本是否会吞噬 Kernel 收益。下一步完成 V10 有效 Query 变化，再进行统一口径的端到端 Host/Device 时间线分析；在这之前不应宣称生产 Forward 已获得净加速。**
