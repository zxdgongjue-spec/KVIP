# NextGen Prefetch P0：Cache 可见性修复与阶段交接

日期：2026-12-01

## 1. 本阶段目标与边界

本阶段针对 NextGen Prefetch P0-B 与原 Streaming 共用数据路径，修复两个 Cache 可见性协议不一致点：

1. 原 Streaming `Producer()` 的 `inputError` 分支对 packed `changeCount` 使用普通 GM 标量写入，并对 4 B 子范围调用 `CleanCacheLines`；正常 Resolver 写者则使用 DCache-bypass 的 SIMT GM 写入。
2. NextGen `StageStatus` 发布者从 Host 每轮准备的 `expected_epoch` 字段使用普通 AICore 标量读取；Graph Replay 重用设备地址时，应避免读取旧 DCache 副本。

本阶段仅统一读写可见性协议，不改变 Candidate 算法、TopK 语义、KVAF WQE/CQ 传输协议、原 LI 默认 Forward 或 Workspace/Context ABI。

**重要边界：** 这是基于源码读写路径的风险修复，不代表已经复现过生产数据覆盖，也不代表 A5 设备验证通过。

## 2. 仓库基线与提交位置

- 仓库：`zxdgongjue-spec/KVIP`
- 分支：`experiment/nextgen-v4-prefetch-p0-a5-runtime-audit`
- 本轮开始时 HEAD：`877636a587655a60cd564d052b2200c5cdbca378`
- 本轮开始时与 `main` 的 merge-base：`df8ad2598e70e4b5e266b15028ab26c601a2bdf2`
- 本轮代码/测试提交前 HEAD：`baeb65d45cbbf10a41e1b82e541f7b0566e3e312`

所有修改均直接提交在上述现有分支，未 force-push，未改写既有提交。由于 GitHub Contents API 按文件提交，本轮保留了逐文件提交历史，具体 Commit 见第 8 节。

## 3. 问题一：changeCount 的写入协议不一致

### 3.1 数据布局与所有权

`python/kvip/operators/lifetch/workspace.py` 中的 `rotation_spec()` 将：

```python
change_count=(batch,),
```

纳入 int32 scratch ABI。Batch=16 时，计数器数据区为 16 × 4 B = 64 B，按 Request 紧密排列。各 Request 的计数器可能落在同一 Cache Line；实际设备地址和对齐仍需在 A5 运行时记录确认。

`streaming.cpp` 的正常 Resolver 路径在 `ResolveCompactBody()` 中使用 `asc_stcg()` 更新 `ctx->changeCount + b`，不会走普通 DCache 标量写入路径。

### 3.2 原异常路径

`Producer()` 检查输入指针、Shape、Resident、Worker 数和 Event 容量等条件。若 `inputError != 0`，会设置 Request 的 `rowStatus`、初始化计数器并发布错误 ready flags，然后提前返回。

原 `changeCount` 写法：

```cpp
count[0] = kLruSlots;
kvaf_device::CleanCacheLines(
    reinterpret_cast<__gm__ uint8_t*>(count), 4);
```

问题不在于 4 B 字段本身，而在于同一 packed 数组的正常写者与异常写者采用不同的 Cache 路径。异常分支将 4 B 子范围交给 Cache-maintenance helper；如果该 helper 按 Cache Line 粒度执行维护，多个并发 Request 的相邻计数器就存在相互影响的风险。当前尚未取得 KVAF helper 的实现级证据，也没有 A5 故障注入结果，因此该风险应标记为**源码推断、待设备验证**，不能写成已复现的数据覆盖故障。

### 3.3 本轮修复

异常路径改为：

```cpp
WriteGmByPassDCache<uint32_t>(count, kLruSlots);
```

删除针对 `count` 的 `CleanCacheLines(..., 4)`，使正常 Resolver 与异常 Producer 都使用绕过 DCache 的 GM 写入语义。

保留 `rowStatus` 原有 Cache clean，并在 ready flags 发布前增加：

```cpp
DataSyncBarrier<MemDsbT::DDR>();
```

顺序为：

1. Bypass 写入 `changeCount`；
2. 写入并 clean 当前 Request 的 `rowStatus`；
3. DDR Barrier；
4. 写入并 clean error-ready flags；
5. Producer 提前返回。

该 Barrier 的目的，是让前置计数器/状态写入先于 ready flags 对消费者可见。它只位于异常分支，不增加正常 Producer 热路径的同步开销。

## 4. 问题二：StageStatus expected_epoch 的读取协议

### 4.1 Host 初始化与 H2D 链路

`op_host/nextgen_launch.cpp` 中：

- `kvip_nextgen_init_stage_status()` 为 64 个 `StageLaneStatus` 写入相同的 `expected_epoch`，并清零其余字段；
- `kvip_nextgen_stage_global_stage_status()` 检查 64 个 Lane 的 Epoch 和初始状态；
- 随后通过 `aclrtMemcpyAsync(..., ACL_MEMCPY_HOST_TO_DEVICE, stream)` 将 Status Image 拷贝到设备端。

Host 必须在同一执行 Stream 上先完成 Status staging，再启动相应 Score/TopK Kernel。

### 4.2 ABI 与设备发布顺序

`StageLaneStatus` 保持：

- 64 个 Lane；
- 每 Lane 16 个 uint32；
- 每 Lane 64 B；
- 64 B 对齐；
- 字段顺序和总大小不变。

原 `PublishStageStatus()` 通过普通标量读取 `p[0]`。本轮改为：

```cpp
const uint32_t epoch = ReadGmByPassDCache<uint32_t>(p);
```

其余发布协议不变：

1. Bypass 写入 code/tasks/tiles/error；
2. `DataSyncBarrier<MemDsbT::DDR>()`；
3. Bypass 写入 `published_epoch`；
4. DDR Barrier。

这使 Host 为新 Invocation / Graph Replay 准备的 Epoch 不依赖 AICore 可能残留的 DCache 副本。

Candidate Kernel 已有跨 SIMT VF 与 AICore 共享状态时使用 `ReadGmByPassDCache` 的实现模式；本轮将同类读取约束用于 StageStatus 的 Host→Device Epoch 输入。

## 5. ABI、算法与兼容性影响

| 项目 | 本轮是否修改 | 说明 |
|---|---|---|
| `change_count` Shape | 否 | 仍为 `(batch,)` int32 |
| Workspace 总体布局 | 否 | 不增加 padding，不改变偏移 |
| `Context` / `Args` | 否 | 指针和结构体 ABI 不变 |
| `StageLaneStatus` | 否 | 仍为 64 B、64 B 对齐 |
| Candidate Bitmap / Prefix Scan | 否 | 算法和输出顺序不变 |
| TopK / Locations 输入协议 | 否 | 不改变 |
| KVAF WQE / SQ / CQ | 否 | P0-C 尚未实现 |
| 原 LI 默认 Forward | 否 | 不改生产默认路径 |

本轮新增 Host 静态契约检查，覆盖 Producer 异常分支写入方式、StageStatus Epoch 读取方式、Host 初始化/H2D 入口以及 ABI 约束。该检查属于源码回归保护，不等价于 CCE 编译或设备运行。

## 6. 测试与验证状态

### 6.1 已纳入仓库的检查

新增：

`tests/operators/lifetch/experiments/nextgen_cache_visibility_contract_test.py`

并将其接入：

`tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_host_tests.sh`

静态检查包括：

- Producer inputError 分支必须通过 `WriteGmByPassDCache` 写入 changeCount；
- 不允许恢复普通 `count[0]` 写入和针对该字段的 DCCI；
- count/status 必须先于 error-ready flags 发布；
- 正常 Resolver 的 changeCount 写入仍使用 `asc_stcg`；
- StageStatus expected_epoch 必须使用 `ReadGmByPassDCache`；
- StageStatus payload / published_epoch 的写入顺序和两个 DDR Barrier 保持；
- Host 仍初始化 Epoch 并执行 H2D staging；
- Workspace change_count Shape 和 StageStatus 64 B ABI 不变。

### 6.2 当前验证状态

| 验证项 | 当前状态 |
|---|---|
| GitHub 源码提交 | 已完成 |
| 源码/测试/报告纳入同一分支历史 | 已完成 |
| 静态契约测试代码接入 Host Runner | 已完成，尚未在 A5 工作区执行 |
| 原 Host ABI / Oracle 测试 | 本轮未执行 |
| CANN 9.2.1 CCE 编译 | 本轮未执行 |
| A5 changeCount 并发故障注入 | 待执行 |
| A5 StageStatus Epoch N→N+1 | 待执行 |
| A5 Graph Replay Epoch 更新 | 待执行 |
| 清理版 Candidate 两个 History、20 个场景 | 当前源码版本尚未重新验收 |
| Prefetch WQE / SQ / CQ 集成 | 未实现 |

现有 P0-B Candidate Runtime Runner 使用 synthetic、epoch-valid Global StageStatus fixture；它验证 Candidate 消费端，不足以单独证明真实 Score/Local/Global 的 `PublishStageStatus()` 写入端正确。StageStatus Publisher 必须通过真实 Score/Local/Global 执行链验证。

此前记录的 Candidate A5 PASS 属于诊断清理前的旧源码版本；清理版重跑曾在 CANN 环境初始化阶段停止。不能把旧 PASS 继承为本轮提交的设备 PASS。

## 7. 下一步执行顺序与验收标准

### P0-A：Host 与 CCE

1. 在最新分支 HEAD 运行 `run_nextgen_prefetch_p0_host_tests.sh`；
2. 要求 Workspace Layout、Candidate Oracle、Epoch Gate 和新增 Cache Visibility Contract 全部 PASS；
3. 在 CANN 9.2.1 / Ascend950DT_9582 环境完成 CCE Build；
4. 记录 Commit、编译命令、日志和产物 SHA256。

### P0-B1：changeCount 并发故障注入

构造 Batch=16：

- 至少一个 Request 进入 Producer inputError 分支；
- 其他 Request 同时走正常 Resolver 更新；
- 另覆盖多个相邻 Request 同时进入 inputError 分支；
- 重复执行并回读全部 16 个计数器；
- 检查 rowStatus、ready flags 与计数器之间的可见性顺序；
- 记录设备地址、对齐、Cache Line 分布和 KVAF CleanCacheLines 实际实现语义。

验收：不得出现邻接 Request 计数器被覆盖、旧值或未发布状态。

### P0-B2：StageStatus Epoch / Graph Replay

使用同一设备 Status 地址：

1. Host 初始化 Epoch=N；
2. 同一 Stream H2D staging；
3. 运行真实 Score / Local / Global；
4. 检查 64 个 Lane 的 `expected_epoch`、`published_epoch`、code 和 error；
5. 更新同一地址为 Epoch=N+1；
6. 进行 Graph Replay；
7. 再次检查所有 Lane 均发布新 Epoch，不接受旧 Epoch。

验收：Epoch=N 与 N+1 均正确；无 stale DCache 读取、无跨轮次误接收。

### P0-B3：Candidate 清理版回归

在 CANN 环境问题修复后，重新执行 History=32K / 512K 两端点的完整 20 个场景。必须检查每个场景的显式 PASS Marker、输出 ID、Count、Phase、Error 和 SHA256。

### P0-C：KVAF Transport

在 SQ Credit、WQE reservation、descriptor bounds、doorbell ordering、CQ completion ownership、request state transition 和错误回滚协议完成审计前，不接入实际 WQE 提交。

## 8. 本轮 Git 提交记录

按实际提交顺序：

| Commit | 内容 |
|---|---|
| `9854c0ccc42acc5b4303b0705f5053b4c230a22f` | Producer changeCount 异常写路径改为 DCache bypass |
| `d664a243474836b60a47ce8746e49518394b390c` | StageStatus expected_epoch 改为 DCache bypass 读取 |
| `763b573d1f9fa33d88e75991cee78e0f61f22c50` | 新增 Cache Visibility 静态契约测试 |
| `8d98e40f1cfd27aa1f47285570405bf08b3ee1d7` | 修正 Producer 源码范围定位 |
| `adbd2784dab6d546893fa254c9414ea6a38c7ad2` | 修正静态测试正则 |
| `34a5ea32caccdbfa7a5772c828347b48eb55d701` | 将静态契约测试接入 Host Runner |
| `396a2a6ae6dc7e0abd30bc1e6eb2bd4ae5230ac2` | 清理 Runner 重复 SHA 输入 |
| `baeb65d45cbbf10a41e1b82e541f7b0566e3e312` | 收紧 packed counter Cache 风险注释 |

### 关键文件 Blob SHA（Git Blob SHA，不是文件 SHA256）

| 文件 | Blob SHA |
|---|---|
| `streaming.cpp` | `95a647e0ef1aff61da50257c8bf602447f2e0419` |
| `nextgen_stage_status.h` | `6e09d487351628a5097efb1e1de6b8769dcb1b26` |
| `nextgen_cache_visibility_contract_test.py` | `2be645b5254441ff0c6454e3847796c5e87d6b78` |
| `run_nextgen_prefetch_p0_host_tests.sh` | `4e867ee3a4791a46806c6799265e62881ca5ecca` |
| `workspace.py`（未修改） | `0c2eead24cd0e0d4d24ccff9ad91e13d3a7750b4` |
| `nextgen_launch.cpp`（未修改） | `1c53b52c1ab16d489260687a323f5c366b262600` |

## 9. 后续阶段交付规则

每完成一个实质性审计阶段、P0 修复、接口/协议变更、设备验证里程碑或交接节点，都在仓库 `docs/nextgen/` 下新增或更新阶段文档。至少记录：

- 背景、目标和方案边界；
- 仓库、分支、Commit 和关键文件 Blob SHA；
- 调用链、数据流、内存布局、读写所有权；
- Cache、Event、Barrier、DMA、URMA/KVAF 同步协议；
- 修改前后逻辑、ABI 影响和设计理由；
- 已确认问题、源码推断、待验证假设；
- 测试矩阵与明确的 PASS / FAIL / NOT RUN；
- 下一阶段任务、风险和验收门槛。

不得将源码推断、Host PASS、CCE Build PASS、A5 Runtime PASS 和端到端性能收益混为一谈。


## 10. P0-A Host CI and A5 build-only gate — 2026-12-01

### 10.1 Host CI workflow

Added:

`.github/workflows/nextgen-prefetch-p0-host.yml`

The workflow is scoped to pushes on this audit branch and supports manual `workflow_dispatch`. It runs on Ubuntu 24.04 with Python 3.12 and the system G++ toolchain.

Checks:
- `bash -n` for the Host test runner, A5 device build runner, and A5 runtime runner;
- Python syntax compilation of the Cache Visibility Contract test;
- the full Host runner: Workspace ABI/Layout, Candidate Oracle, Epoch Gate, kernel compaction model, and Cache Visibility Contract;
- immutable evidence artifact upload with 30-day retention.

The Host runner now records exact commit, branch, UTC timestamp, host uname, compiler version, and Python version. Its SHA256 manifest includes the modified `streaming.cpp`, the StageStatus header, the Workspace source, tests, binaries, logs, and metadata.

The workflow file and its syntax-gate update are committed. **At the time this report was written, the GitHub connector returned no commit status checks and no workflow-run records for the branch commits. Therefore the workflow is configured but its execution result is not yet confirmed; do not mark Host CI PASS until the run log/artifact is available.**

### 10.2 Device-build evidence coverage

The single-root device build runner now includes the modified `streaming.cpp` and Cache Visibility Contract test in its source evidence manifest. It still builds only the `v9_bridge` root target, avoiding duplicate sibling AscendC goals and the previously observed non-idempotent `merge_aiv_obj_text` object rewrite.

### 10.3 A5 build-only mode

The existing A5 runner now supports:

```bash
PREFETCH_P0_BUILD_ONLY=1
```

This mode:
1. validates the selected CANN root, KVAF device header, and target SoC;
2. sources CANN `set_env.sh` while capturing its output and return code;
3. if CANN setup fails, preserves the source log, explicit failure marker, and `environment-failure-sha256.txt`;
4. runs the Host ABI/Oracle/Cache Visibility tests;
5. configures and builds the opt-in NextGen bridge using the single-root `v9_bridge` target;
6. verifies the Candidate diagnostic symbol and all expected build artifacts;
7. records source/dependency/toolchain/build metadata and verifies the complete evidence SHA256 manifest;
8. exits before Python device runtime tests or NPU kernel launches.

The build-only terminal marker is:

`NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS`

The runner still accepts a physical-NPU argument for a consistent invocation record, but build-only mode does not launch a kernel or claim NPU runtime validation.

### 10.4 A5 invocation for the current environment

Use a clean checkout/worktree of this branch at its latest HEAD. Do not reset or overwrite an existing worktree with local modifications.

```bash
PREFETCH_P0_BUILD_ONLY=1 JOBS=8 \
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_a5_runtime.sh \
  /usr/local/Ascend/cann-9.2.1 \
  /home/z00945955/Fuse/gitcode_proj/scripts/third_party/KVAF/access_operator/demo/aiv_batch_get/include \
  6 \
  /tmp/nextgen-prefetch-p0-a5-buildonly-20261201-1904
```

The output directory must not already exist. The script records the exact source Commit and branch. The expected successful evidence includes:

- `CANN_ENV_SETUP_PASS`;
- Host terminal marker `NEXTGEN_PREFETCH_P0_HOST_TESTS_PASS`;
- CMake configure/build logs;
- Candidate and Finalize build artifacts;
- exported Candidate symbol;
- `NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS`;
- `evidence-sha256.txt` with successful `sha256sum -c`.

This invocation is a build gate only. It does not replace the subsequent A5 Candidate runtime suite, real Score/Local/Global StageStatus Epoch test, or Graph Replay validation.

### 10.5 Current acceptance state

| Gate | State |
|---|---|
| Code and audit changes committed | PASS — GitHub commit confirmed |
| Host CI workflow definition | PASS — committed |
| Host CI execution result | NOT CONFIRMED — no status/run record returned |
| A5 CANN environment setup | NOT RUN on the new HEAD |
| Host ABI/Oracle/Cache Visibility tests on the new HEAD | NOT RUN |
| CANN 9.2.1 CCE build on the new HEAD | NOT RUN |
| A5 Candidate runtime on the new HEAD | NOT RUN |
| Real StageStatus Epoch N→N+1 / Graph Replay | NOT RUN |

No new Host, CCE, or A5 Runtime PASS is inferred from source submission alone.


### 10.6 P0-A source checkpoint

The following blobs were re-fetched from the audit branch after the runner changes:

| File | Git Blob SHA |
|---|---|
| `.github/workflows/nextgen-prefetch-p0-host.yml` | `6151f90160cd072bba39f00a74490588e9215864` |
| `run_nextgen_prefetch_p0_host_tests.sh` | `9e6801fd8e4b6d36196bb080575e5469a183a378` |
| `run_nextgen_prefetch_p0_device_build.sh` | `2f3f02ebefda899f67cb41190dc2e4bd95c60e63` |
| `run_nextgen_prefetch_p0_a5_runtime.sh` | `695bced79e50a5b1cc84e7a6158dc9bdb016adf7` |
| `nextgen_cache_visibility_contract_test.py` | `2be645b5254441ff0c6454e3847796c5e87d6b78` |

The source checkpoint immediately before this report update was:

`5a8a09b8d0956cf7443a9e15abffd14286d55b9c`

These are Git Blob SHAs for file identity, not SHA256 checksums of the built binaries. The A5 runner produces a separate runtime `evidence-sha256.txt` for actual build artifacts and logs.


## 11. A5 Build-Only runner preflight failure — 2026-12-01

### 11.1 Confirmed root cause

The first Build-Only invocation returned `RC=1` before creating its output directory or printing the first CANN-stage marker.

The user-side diagnostic established:
- CANN `set_env.sh`: present;
- AscendC `ascendc.cmake`: present;
- KVAF `kvaf_batch_get_device.h`: present;
- Git worktree: clean;
- output directory: absent;
- external dependency SHA256 commands: successful;
- inherited environment: `SOC_VERSION=ascend950dt_9582`.

The runner previously used:

```bash
SOC_VERSION="${SOC_VERSION:-Ascend950DT_9582}"
[[ "$SOC_VERSION" == Ascend950DT_9582 ]]
```

Because the lower-case variable was already defined, the default was not selected. The strict, case-sensitive comparison returned false under `set -e`, terminating the script before `mkdir -p "$OUT"` and before the first log marker. This exactly explains the empty output directory and silent `RC=1`.

This was a runner preflight defect, not a CANN, KVAF, Host ABI, CCE, or device-kernel failure.

### 11.2 Committed correction

The A5 runner now:
- captures the incoming value as `SOC_VERSION_INPUT`;
- accepts the case-insensitive spelling `ascend950dt_9582`;
- canonicalizes it to `Ascend950DT_9582` before exporting it to CMake/CANN;
- explicitly reports unsupported SoC values and other preflight failures;
- prints a `PREFLIGHT_PASS` marker with the original and canonical SoC values;
- records both `soc_version_input.txt` and canonical `soc_version.txt` in build/runtime evidence and CANN setup failure evidence.

Commits:
- `ed870ca253eaa9a8d72bf6210bf0bb5a48a9e51f` — normalize SoC and make preflight failures explicit;
- `6a9bd3edb6b7155e8e861cb3cf125a412b4af6e6` — include original SoC spelling in CANN failure evidence.

### 11.3 Verification boundary

The correction is committed to the audit branch. It has not yet been executed on the A5 host. The next invocation must use a clean worktree at the new branch HEAD. Expected first marker:

`PREFLIGHT_PASS soc_version_input=ascend950dt_9582 soc_version=Ascend950DT_9582 physical_npu=6 jobs=8 build_only=1`

Only after this marker and `CANN_ENV_SETUP_PASS` can we claim the runner has passed preflight and CANN environment loading. Host tests and CCE build remain separate gates.

### 11.4 Updated acceptance state

| Gate | State |
|---|---|
| Root cause of silent RC=1 | CONFIRMED — SOC_VERSION case-sensitive preflight |
| Runner normalization and diagnostics committed | PASS — commits above |
| Runner shell syntax / workflow execution on new HEAD | NOT YET VERIFIED |
| A5 preflight on new HEAD | NOT RUN |
| CANN environment loading | NOT RUN |
| Host ABI / Oracle / Cache Visibility tests | NOT RUN on new HEAD |
| CANN 9.2.1 CCE build | NOT RUN |
| A5 Candidate runtime / Epoch / Graph Replay | NOT RUN |


## 12. A5 Build-Only execution result — 2026-12-01

### 12.1 Run identity and observed markers

User-provided output directory:

`/tmp/nextgen-prefetch-p0-a5-buildonly-fix1-20261201-192642`

The run produced both terminal markers:

- `NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS`
- `NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS`

The output then printed the output directory and a trailing shell diagnostic:

`bash: USER: unbound variable`

The A5 runner source at this branch explicitly sets a child-process fallback:

`export USER="${USER:-$(id -un)}"`

and, in Build-Only mode, prints `NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS`, prints `OUTPUT_DIR`, then executes `exit 0`. Therefore the trailing `USER` error occurs after the runner's Build-Only success path, in the invoking/wrapper shell or a subsequent command; it is not evidence of a CANN/CCE compile failure. The exact caller line cannot be identified from the uploaded output because the caller command itself was not included. In a wrapper using `set -u`, use `${USER:-$(id -un)}` or initialize/export `USER` in that parent shell before referencing it.

### 12.2 What the Build-Only PASS proves

The device-build script runs the Host ABI/Oracle/Cache Visibility test runner first, under `set -Eeuo pipefail`, then configures and builds the single root target `v9_bridge`. It only prints `NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS` after:
- Host runner success, including its explicit Workspace Layout, Candidate Oracle, Epoch Gate, kernel compaction model and Cache Visibility Contract marker checks;
- CMake configure and `v9_bridge` build success;
- Candidate and Finalize artifact inventory checks;
- artifact SHA256 generation and `sha256sum -c` success;
- source/log evidence manifest generation and verification.

The outer A5 Build-Only runner additionally checks that `libv9_bridge.so` exists and that the exported symbol `kvip_nextgen_prefetch_candidates_only` is present before it prints `NEXTGEN_PREFETCH_P0_A5_BUILD_ONLY_PASS`.

The uploaded output shows the artifact and source/log evidence checks returning `OK`, including Candidate and Finalize AIC/AIV/Host/Precompile/Preprocess build records, the two static libraries, and `libv9_bridge.so`.

### 12.3 Correct interpretation of the trailing USER diagnostic

| Layer | Result |
|---|---|
| SoC preflight / CANN environment setup | Passed sufficiently to enter the build path |
| Host ABI / Oracle / Cache Visibility runner | Passed by control-flow implication: device-build runner proceeded past the Host runner and emitted its final PASS |
| CMake single-root `v9_bridge` build | Passed |
| Candidate exported-symbol check | Passed by control-flow implication: outer runner emitted Build-Only PASS |
| Build-Only evidence SHA256 verification | Passed; uploaded output lists the checks as `OK` |
| A5 Build-Only runner exit | Script explicitly executes `exit 0` after the success marker |
| Trailing `USER: unbound variable` | Caller/wrapper shell issue after the runner's success path; exact caller line not present in the supplied excerpt |
| NPU Candidate runtime | NOT RUN |

The uploaded excerpt does not include the contents of `test_commit.txt`, the full Host log, or the full CMake logs; these should be inspected from the output directory if a detailed compiler/test audit is required. The checksum manifest confirms integrity of the listed files, not their semantic contents.

### 12.4 Runtime validation boundary

The next device test is specifically the isolated Candidate AIV runtime test. Its source-level contract states that it uses epoch-valid synthetic Global TopK status and Finalize query-error records. It validates Candidate AIV execution, workspace state, stable compaction, error isolation and repeated invocation. It does **not** execute Score/Local/Global, `FinalizeExternalTopK`, KVAF WQE submission, Resolver or CQ.

The full A5 runtime runner checks two history sizes (32K and 512K) across ten Candidate scenarios each, plus the two device-input preflight markers, and requires the terminal marker `NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS`. The top-level success marker is `NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS`.

### 12.5 Updated acceptance state

| Gate | State |
|---|---|
| SOC_VERSION lowercase normalization | PASS — Build-Only run reached CANN/build |
| CANN environment setup | PASS — build proceeded |
| Host ABI / Oracle / Cache Visibility | PASS — required by device-build runner before its PASS |
| CANN 9.2.1 CCE build, single `v9_bridge` root | PASS — device-build terminal marker |
| Candidate/Finalize artifacts and shared library | PASS — inventory and checksum checks |
| Candidate exported symbol | PASS — required before outer Build-Only PASS |
| Build-Only evidence SHA256 | PASS — uploaded output shows `OK` |
| Trailing caller `USER` expansion | FOLLOW-UP — wrapper hygiene only; runner Build-Only success marker already emitted |
| Candidate A5 device runtime | NOT RUN |
| Real Score/Local/Global StageStatus Epoch N→N+1 / Graph Replay | NOT RUN |
| KVAF WQE/SQ/CQ transport integration | NOT RUN |

No Candidate runtime correctness, real pipeline Epoch publication, Graph Replay correctness, KVAF transport correctness, or end-to-end Prefetch performance claim is inferred from this Build-Only result.


## 13. A5 Candidate-only Runtime result — 2026-12-01

### 13.1 Run identity

| Field | Observed value |
|---|---|
| Test commit | `41b400164bd581c75a5909d129bfae50ac9a51af` |
| Checkout mode | Detached HEAD at the test commit |
| Recorded `TEST_BRANCH` | Empty, expected from `git branch --show-current` in detached-HEAD mode; commit SHA remains authoritative |
| Physical NPU | 6 |
| SoC | `Ascend950DT_9582` |
| Input `SOC_VERSION` | `ascend950dt_9582`, normalized by runner to `Ascend950DT_9582` |
| CANN | `/usr/local/Ascend/cann-9.2.1` |
| KVAF include | `/home/z00945955/Fuse/gitcode_proj/scripts/third_party/KVAF/access_operator/demo/aiv_batch_get/include` |
| Build parallelism | JOBS=8 |
| Build-Only | 0; full Candidate runtime path executed |
| Output | `/tmp/nextgen-prefetch-p0-a5-runtime-fix1-20261201-195804` |
| Final runner exit | `RUNNER_RC=0` |

### 13.2 Overall result

The run emitted all required terminal markers:

- `NEXTGEN_PREFETCH_P0_HOST_TESTS_PASS`
- `NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS`
- `NEXTGEN_PREFETCH_P0_CANDIDATE_A5_RUNTIME_PASS`
- `NEXTGEN_PREFETCH_P0_A5_RUNTIME_AUDIT_PASS`

The runtime log contains both device-input preflight markers and all 20 required Candidate scenario markers. The runner then verified the evidence manifest, including `runtime.log`, `runtime.json`, the shared library, exported symbols, environment records and the pre/post `npu-smi` snapshots. The supplied terminal output shows all listed SHA256 checks returning `OK`.

### 13.3 Runtime matrix and observed workspace sizes

The runtime test uses Batch=16, four queries per request, TopK=2048, Resident=16384 and two History sizes:

| History | Bitmap stride/request | Workspace total |
|---:|---:|---:|
| 32K (32768) | 4096 B | 198784 B |
| 512K (524288) | 65536 B | 1181824 B |

Each History executes ten Candidate scenarios. Each invocation launches 16 request blocks and verifies the state and candidate output for every request. Therefore the observed matrix is 20 scenario invocations and 320 request-state checks (20 × 16), not 320 distinct scenario definitions.

| Scenario | Expected behavior verified by the test | 32K | 512K |
|---|---|---|---|
| `cross_query_dedup` | Request-local dedup across Q0–Q3; first Q/rank occurrence wins | PASS | PASS |
| `cross_request_isolation` | Equal token IDs in different requests remain independent | PASS | PASS |
| `resolved_and_padding` | Resolved locations and -1 padding are excluded; remaining IDs retain order | PASS | PASS |
| `all_resolved` | Empty candidate set completes successfully | PASS | PASS |
| `budget_zero` | Zero budget completes successfully with no candidates | PASS | PASS |
| `q0_budget_priority` | Q0 consumes the two-entry budget before later queries | PASS | PASS |
| `capacity_2048` | Exact per-request output-capacity boundary | PASS | PASS |
| `invalid_after_budget` | Invalid token after the budget is full still fails only its owning request | PASS | PASS |
| `stale_global_epoch` | Stale Global StageStatus fails only the owning request | PASS | PASS |
| `stale_finalize_epoch` | Stale Finalize epoch fails only the owning request | PASS | PASS |

### 13.4 What was actually verified

The device-input preflight ran at both History sizes and checked:
- Device TopK first row was `[16391, 16392, 16393, -1]`;
- Device Locations first row was `[-1, -1, -1, -1]`;
- `Context.locations` pointed to the expected device Locations buffer;
- Finalize binding slots 9, 14 and 15 pointed to TopK, Context and StreamingArgs respectively;
- `StreamingArgs.queryErrors` pointed to the expected device query-error buffer.

After each Candidate launch and stream synchronization, the host-side verifier checked:
- Workspace validation status and all workspace offsets/strides against the Host-computed layout;
- per-request generation equals the scenario epoch;
- accepted-count, submitted-WQE, submitted-batch and completed-batch counters remain zero;
- reserved request-state tail remains zero;
- exact phase, error bits and candidate count;
- exact ordered Candidate IDs, with count bounded by the configured budget and TopK capacity.

The test reuses the same device Workspace across the ten scenarios at each History size while incrementing the epoch. This exercises Candidate state reinitialization and repeated invocation on that Workspace.

### 13.5 Resource-isolation and evidence qualifications

The pre-test `npu-smi info` pasted with the run shows that NPU 6 was not exclusively reserved:
- NPU 6 health was `OK`, instantaneous utilization was 0% in that snapshot, and HBM usage was 84488/98304 MB;
- process PID 4080086 (`VLLM::Worker_DP`) held 79385 MB on NPU 6;
- NPU 7 and the other devices also had resident VLLM worker processes.

The Candidate runtime nevertheless completed successfully on physical NPU 6. This is a valid observed functional PASS for this run, but it is **not** a clean-device or exclusive-resource run. The snapshot does not prove that VLLM was actively issuing kernels during every Candidate invocation; it does prove that the device was shared and heavily occupied in HBM terms. Do not derive latency, throughput, contention-free scheduling, or performance claims from this run. Before performance profiling or a strict isolated-device acceptance, reserve an idle NPU and rerun.

The runner recorded an empty `TEST_BRANCH` because the checkout was detached. This does not invalidate the run: the exact test commit SHA is present in `test_commit.txt` and the console output. For future evidence hygiene, record the checkout state explicitly (for example, `DETACHED@<commit>`) rather than leaving the branch field empty.

### 13.6 Updated acceptance boundary

| Gate | State |
|---|---|
| SOC_VERSION normalization / CANN environment | PASS |
| Host ABI, Workspace Layout, Candidate Oracle and Cache Visibility contract | PASS |
| A5 CCE build through single `v9_bridge` root | PASS |
| Candidate/Finalize build artifacts, shared library and exported Candidate symbol | PASS |
| Candidate AIV runtime at History 32K | PASS — 10/10 scenarios |
| Candidate AIV runtime at History 512K | PASS — 10/10 scenarios |
| Per-request compaction, ordering, budget, resolved/padding and dedup | PASS within the tested matrix |
| Request-local stale Global/Finalize epoch isolation | PASS within the tested matrix |
| Exclusive/idle-NPU rerun | NOT YET RUN |
| Real Score/Local/Global producer and StageStatus publication | NOT RUN |
| Real `FinalizeExternalTopK` producer / query-error publication | NOT RUN |
| Real Producer→Candidate cache-visibility and ordering integration | NOT RUN |
| KVAF WQE/SQ submission, Resolver and CQ completion | NOT RUN |
| Graph Replay / repeated end-to-end LI Forward | NOT RUN |
| Prefetch latency, throughput and end-to-end performance | NOT MEASURED |

### 13.7 Next engineering gate

Freeze the current Candidate-only implementation as the P0-B functional baseline; do not make speculative Candidate algorithm changes based solely on this successful run.

The next gate should integrate real upstream producers:
1. Run the actual Global TopK path and consume its real StageStatus publication for the same invocation epoch.
2. Run the actual Finalize path and consume its real per-query error/epoch records.
3. Launch Candidate with the production ordering and cache-visibility protocol; compare per-request Candidate IDs, order, errors and epochs against the CPU oracle.
4. Reuse Workspace across consecutive epochs and Graph Replay to expose stale-state and publication-order defects.

Only after this Producer→Candidate gate passes should the work move to the separate transport gate for KVAF WQE/SQ submission, Resolver and CQ completion. Candidate-only PASS does not certify those transport stages and must not be described as end-to-end Prefetch PASS.


## 14. P0-C source audit — real Global / Finalize → Candidate call chain

Audit baseline: code commit `41b400164bd581c75a5909d129bfae50ac9a51af`; this documentation update does not modify Kernel or Host code.

### 14.1 Actual Host launch chain

The current API is staged, not a single end-to-end orchestrator:

1. `kvip_nextgen_score_queue(stage_bindings, stream)` launches `v9_b16_score_clip_kernel` with blockDim 32.
2. `kvip_nextgen_local_topk(stage_bindings, stream)` launches `v9_b16_local_topk_kernel` with blockDim 32.
3. `kvip_nextgen_global_topk(stage_bindings, stream)` launches `v9_b16_global_topk_kernel` with blockDim 32.
4. `kvip_nextgen_finalize_and_build_prefetch_candidates(bindings, device_prefetch_args, stream, shape, upstream_validated)` launches `v9_nextgen_finalize_prefetch_kernel`, then `v9_nextgen_prefetch_candidate_kernel`, both on the supplied stream.
5. `kvip_nextgen_prefetch_candidates_only(device_prefetch_args, bindings, stream)` launches Candidate alone and explicitly does not launch Finalize or validate the caller's upstream stages.

The three Score/Local/Global APIs each issue one launch and no hidden synchronization. The combined Finalize+Candidate wrapper does not launch Score/Local/Global. Correct ordering therefore depends on the caller launching all five stages on the same stream. The CMake option `KVIP_ENABLE_NEXTGEN_DYNAMIC` defaults to OFF; this is an opt-in NextGen path and is not the default Generic LI execution path.

### 14.2 Producer/consumer pointer graph

| Producer / output | Binding slot | Required consumer alias |
|---|---:|---|
| Score logical output | Score `a[9]` | Local `a[0]` |
| Local candidate scores | Local `a[4]` | Global `a[0]` |
| Local candidate indices | Local `a[5]` | Global `a[1]` |
| Global final TopK IDs | Global `a[7]` | Finalize `bindings[9]` and Prefetch Args `global_topk_ids` |
| Global completion status | Global `a[9]` | Prefetch Args `global_stage_status` |
| Finalize Context | Finalize `bindings[14]` | Prefetch Args `context`; Candidate reads `Context.locations` |
| Finalize Streaming Args | Finalize `bindings[15]` | Prefetch Args `streaming_workspace`; Candidate reads `queryErrors` |
| Finalize binding pointer array | Finalize device binding array | Prefetch Args `finalize_bindings` and Candidate's second kernel argument must be the same device pointer |

The Candidate validates several Finalize-side aliases (slots 9, 14 and 15, and the exact binding-array address). It cannot independently compare the Global binding array with the Finalize binding array because the Global binding array is not passed to Candidate. The Host integration harness must explicitly assert:
- `global_bindings[7] == finalize_bindings[9] == prefetch_args.global_topk_ids`;
- `global_bindings[9] == prefetch_args.global_stage_status`;
- `finalize_bindings[14] == prefetch_args.context`;
- `finalize_bindings[15] == prefetch_args.streaming_workspace`.

### 14.3 StageStatus semantics and important limitation

`StageLaneStatus` is 64 bytes, 64-byte aligned, with 64 records (4096 bytes). Host initializes every lane with the invocation's nonzero `expected_epoch`; the device publisher writes status payload (code/tasks/tiles/error), executes a DDR barrier, writes `published_epoch` last, then executes another DDR barrier.

The three stage kernels publish into different binding slots:
- Score: `a[15]`;
- Local TopK: `a[8]`;
- Global TopK: `a[9]`.

Score and Local lane IDs are AIV lane IDs (0..63); Global lane IDs are logical query rows (0..63). Global status is therefore directly indexed as `request * 4 + query` by Candidate.

**Do not reuse one StageStatus buffer for all three stages in the P0-C audit.** A later stage would overwrite earlier stage records, making it impossible to prove each producer independently completed. Allocate three separate 4096-byte buffers (`score_status`, `local_status`, `global_status`), initialize them with the same invocation epoch, and bind each to its corresponding stage. Candidate receives only `global_status` in the current ABI.

Candidate validates its four Global records per request: expected epoch, published epoch, zero error, and code `Complete` or `Empty`. It does **not** validate Score or Local StageStatus. A Global PASS therefore does not prove that Score and Local completed correctly if their output buffers were stale or partially written.

### 14.4 Planner / Global empty-row compatibility

The current planner/DevicePlan contract is narrower than arbitrary B16/Q4 masks:
- Batch is fixed at 16; there are 32 Q2 groups and 64 logical query rows.
- Each request must have at least two active queries; total active queries must be 56..64.
- Active query lengths form a prefix and satisfy the planner's monotonic visibility constraints.
- History is 256-aligned; each physical key length is at least 2048 and 128-aligned.
- Every logical row must have at least one shard; each row is covered contiguously to its physical key length and has at most eight shards.

This is consistent with Global's `first >= last` rejection and its later `visible == 0` branch: an empty-visible row still needs a valid task/shard mapping, after which Global writes 2048 `-1` entries and publishes `kStageEmpty`. The current `mtp_plan` / `PackDevicePlan` path constructs and validates nonempty row mappings, including zero-visible Q2 groups. The integration test must use a DevicePlan accepted by these exact constraints; arbitrary sparse masks are not valid test inputs for this kernel.

### 14.5 Finalize data and epoch contract

`RunLiFinalize` uses:
- Finalize binding slot 9 as the externally generated Global TopK row;
- slot 14 as `rotating::Context`;
- slot 15 as `pipeline_ab::Args`;
- `pipeline_ab::Args.queryErrors` as 64 per-query records, each 32 uint32 words (128 bytes).

For a Prefetch invocation, Finalize first clears query-error word 2 (the Finalize epoch) when the descriptor's Context and Streaming Args pointers match. It then validates descriptor/binding consistency and calls `FinalizeExternalTopK(query)`. That function copies the external TopK row into its local indices and invokes the existing final classification. `EmitFinalClassification` writes `Context.locations`, query bitmaps, and query-error words 0 and 1. The existing Resolver reads word 1 as `n = word1 - 1`; word 1 is a count encoding, **not** the Finalize error field. Word 0 is the error field. After Finalize's event retirement, the wrapper publishes word 2 = expected epoch only when word 0 is zero, then cleans the 128-byte query-error record.

Candidate checks word 0 and word 2 for each of the request's four queries. It correctly treats any query error or missing/stale Finalize epoch as a request-level failure. The Candidate-only runtime fixture previously tested this consumer logic with synthetic records; it did not test the real Finalize producer.

### 14.6 Findings and risk classification

| ID | Severity | Finding | Required handling |
|---|---|---|---|
| C1 | P0 | `upstream_validated` is a caller-supplied trust bit. The combined wrapper checks it equals 1 but does not read or validate Score/Local/Global status records. | P0-C test must host-read and validate all three separate status arrays before calling Finalize+Candidate. Do not set the flag from launch return codes alone. |
| C2 | P0 | Candidate validates Global status only; it has no Score or Local status pointers. | Host gate is mandatory for the first integration test. Before an asynchronous production path, add a device-side upstream gate or extend the Prefetch ABI to carry the complete status bundle. |
| C3 | P0 | Global output/status pointer aliasing is a caller contract; Candidate cannot compare the Global binding array with Finalize bindings. | Add host-side pointer-identity assertions before any launch. |
| C4 | P0 | The wrappers do not enforce that Score, Local, Global, Finalize and Candidate use the same stream. | One stream handle must be used for every H2D stage and every Kernel launch. A different-stream execution requires explicit event dependencies and is outside this P0-C test. |
| C5 | P1 / unresolved | Candidate calls `CleanCacheLines` before ordinary scalar reads of Global StageStatus and Finalize queryErrors. Finalize also uses it to publish the cleared and completed query-error records. The exact deployed implementation of `kvaf_device::CleanCacheLines` was not present in the accessible KVIP source snapshot, so this audit cannot certify whether its semantics are sufficient for consumer-side cache invalidation and producer-to-consumer ordering on A5. | Inspect the exact deployed `kvaf_batch_get_device.h` and pin its SHA. Verify Clean/Invalidate semantics and ordering. Add a consumer-side cache-visibility contract test; do not infer it from the existing StageStatus publisher test. |
| C6 | P1 | The existing cache visibility static test checks StageStatus publisher ordering and a Resolver changeCount contract, but does not check Candidate's StageStatus/queryErrors consumer reads or the Finalize epoch commit protocol. | Extend the static contract test and verify it on device with stale-cache/replay cases. |
| C7 | P1 | There is no public Finalize-only Host wrapper; the current convenience API combines Finalize and Candidate. | Add a small opt-in Finalize-only launch API for P0-C diagnosis, or use the combined wrapper for the positive path and Candidate-only for separately prepared negative cases. |

No confirmed data-corruption defect is asserted from C5: it is an unresolved memory-model dependency requiring the exact deployed helper implementation and device evidence.

### 14.7 Minimal P0-C integration test design

**Test goal:** prove real Global TopK → real Finalize classification → real Candidate consumption on A5, without WQE/SQ, Resolver or CQ.

**Fixed geometry:** B=16, Q=4, Resident=16384, TopK=2048; first use History=32768, then History=524288. Use a valid MTP input pattern accepted by `mtp_plan` / `PackDevicePlan` (56..64 active queries, at least two per request, valid prefix visibility and physical key lengths).

**Host/device buffers:**
- one device stream for all H2D copies and all kernels;
- one 6688-byte aligned DevicePlan image and device copy;
- distinct Score, Local and Global StageStatus buffers (4096 bytes each, 64-byte aligned);
- the actual Score/Local/Global input and output buffers;
- Finalize binding array, Context, Streaming Args, locations and queryErrors;
- Prefetch Workspace, 128-byte Workspace header, and 128-byte Prefetch Args.

**Pre-launch pointer assertions:**
- Score output aliases Local input;
- Local candidate score/index buffers alias Global inputs;
- Global output aliases Finalize slot 9 and Prefetch Args `global_topk_ids`;
- Global status aliases Prefetch Args `global_stage_status`;
- Finalize Context/Streaming Args alias Prefetch Args fields;
- Candidate's Finalize binding pointer equals the exact device Finalize binding-array address.

**Positive sequence (debug correctness mode):**
1. Initialize the three StageStatus host images with the same fresh, nonzero epoch E; stage all three to device on the one stream. Stage DevicePlan, Context/Streaming Args, Workspace header and Prefetch Args on that stream.
2. Launch Score. Copy back `score_status`, synchronize, and require all 64 records to have `expected_epoch == published_epoch == E`, zero error, and code Complete/Empty. Abort immediately on any missing or failed lane.
3. Launch Local TopK. Independently validate all 64 `local_status` records with the same rule. Abort on failure.
4. Launch Global TopK. Independently validate all 64 `global_status` records. Copy back Global TopK and compare against a CPU TopK oracle derived from the completed logical Score rows, respecting each query's visible end and -1 padding.
5. Launch real Finalize (prefer a new Finalize-only API for this step). Copy back all 64 `queryErrors` records and `Context.locations`. Require every query to have word 0 == 0 and word 2 == E; check word 1 against the classification miss-count contract. Validate locations against the classification oracle.
6. Launch Candidate-only on the same stream. Copy back Workspace and require exact per-request ordered IDs equal to the CPU oracle: iterate Q0..Q3 and rank order, retain non-padding TopK IDs whose finalized location is `UINT32_MAX`, deduplicate within the request, then apply `prefetch_limit`. Verify generation, phase, error and candidate_count for all 16 requests.

**Negative cases:**
- Skip Global or leave one Global lane unpublished: Candidate must fail only the owning request (or all requests if the entire Global stage is absent).
- Corrupt one Global lane's epoch/code/error: only its request must fail.
- Corrupt one Finalize query's word 0 or word 2: only its owning request must fail.
- Inject a Score or Local status failure: the Host gate must abort before launching downstream stages. Current Candidate cannot detect these failures itself.
- Run epoch E then E+1 on the same Workspace and status allocations. Verify all three status arrays are freshly initialized and no old Finalize epoch can satisfy E+1.
- Mismatch any pointer alias or stream handle: Host preflight must reject before device launch.

**Acceptance:** all 64 lanes of each real stage publish for the same epoch; Global TopK matches the Score-derived oracle; all 64 Finalize records publish the same epoch with zero error; Candidate IDs/count/order match the CPU oracle for all 16 requests; no stale state across E→E+1. This is a correctness test only and must not be used as a performance result.

### 14.8 Production-path recommendation

For the first P0-C correctness run, use host readback/synchronization gates after Score, Local and Global. This is deliberately conservative and is not a performance configuration.

Before removing those host gates for an asynchronous production path, Candidate must have a device-enforced proof that Score, Local and Global all completed for the same epoch. The current `NextgenPrefetchArgs` carries only the Global StageStatus pointer, and the current Candidate checks only Global plus Finalize. A future ABI/gate change should preserve three independent status records (or a validated contiguous status bundle); a single reused buffer cannot prove all three stages after later stages overwrite it.

Do not enter KVAF WQE/SQ, Resolver, CQ or performance profiling until the P0-C producer/consumer gate passes.


## 15. P0-C1 implementation — strict real-device Score / Local / Global validation

### 15.1 Reuse decision

Repository inspection found that `tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py` already contains the real B16 Score → Local TopK → Global TopK device path, DevicePlan packing/H2D, and an independent CPU TopK oracle. It was not necessary to create a second copy of the device fixture or binding construction.

The existing test was extended with `--correctness-only` for P0-C1. This mode is deliberately different from the existing asynchronous-chain/performance mode:
- It requires `--device-plan` and the unified C2 bridge.
- It rejects `--async-chain`.
- It synchronizes and validates after each stage before launching the next stage.
- It skips Graph capture, replay, and performance sampling.
- It runs both Count and Adaptive DevicePlan policies for the selected case.

### 15.2 Strict Host-gated sequence

For each policy, the test now executes:

1. Enqueue DevicePlan H2D on the test stream and verify the copied 6688-byte image.
2. Launch Score; synchronize; compare the entire logical Score output with the deterministic positive-dyadic CPU fixture and verify all 64 Score completion records.
3. Launch Local TopK; synchronize; verify all 64 Local completion records and independently compare every task/lane's candidate membership, score/index pairing, and padding with the CPU oracle. Global is not launched if this gate fails.
4. Launch Global TopK; synchronize; verify all 64 Global completion records and compare each final row's TopK membership with the CPU oracle. Rank-order exactness is recorded separately in `order_exact`; membership PASS must not be misreported as rank-order PASS.

This is a real execution of the compiled A5 Score, Local and Global kernels, but uses the established deterministic kernel fixture rather than captured GLM production tensors. It is a correctness integration test, not a model replay or performance measurement.

### 15.3 StageStatus protocol strengthened in the test

Each policy allocates three distinct device StageStatus buffers:
- Score completion: binding `a[15]`;
- Local completion: binding `a[8]`;
- Global completion: binding `a[9]`.

The test assigns a nonzero invocation epoch derived from the process ID and policy ordinal, clears all 16 words in every record, and writes that epoch to word 0 before launch. The same epoch is used across the three stage buffers for that invocation. Count and Adaptive use different epochs.

The test now validates all of the following for all 64 records of each stage:
- `expected_epoch == invocation_epoch`;
- `published_epoch == invocation_epoch`;
- `code` equals the CPU-derived Complete/Empty expectation;
- `tasks` and `tiles` equal the stage-specific CPU-derived payload;
- `error == 0`;
- reserved words remain zero.

Expected payload semantics are computed independently:
- Score: active task count and clipped tile count per physical AIC queue, repeated for its two AIV lanes;
- Local: number of queued tasks and query-specific clipped tile count per AIV lane;
- Global: number of shards and visible tile count per logical query row.

The test also asserts that all three StageStatus allocations are independently owned and 64-byte aligned, and checks pointer identity at each producer/consumer boundary:
- Score output == Local input;
- Local candidate scores == Global candidate-score input;
- Local candidate indices == Global candidate-index input;
- each stage's completion pointer refers to its own distinct StageStatus allocation.

### 15.4 New runner

Added:
`tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh`

Host preflight:

```bash
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh \
  host "$RUNTIME_MANIFEST"
```

Device execution:

```bash
CONFIRM_NEXTGEN_NPU_IDLE=1 \
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0c_c1.sh \
  device "$RUNTIME_MANIFEST" "$UNIFIED_BUILD_EVIDENCE" \
  "$UNIFIED_LIBRARY" 7 smoke
```

The runtime manifest must define `VENV`, `VPY`, and `CANN`. The build evidence directory must contain `test_commit.txt` and either `binary-sha256.txt` or `evidence-sha256.txt`. The latter is the filename emitted by `run_nextgen_v4_c2_unified_build.sh`; the runner accepts both formats and verifies the exact unified-library path and SHA-256, required C2 symbols, and byte-identical `csrc/operators/lightning_indexer_with_fetch` source tree between the build commit and test checkout. It also runs the read-only physical-NPU resource gate and preserves the logs, JSON result, library hash, planner hash and source commit.

Recommended sequence:
1. Run `host` first.
2. Run device `smoke` on an exclusively allocated A5 device.
3. Only after smoke PASS, run `v07` to exercise the 512K history configuration.
4. Keep these correctness results separate from any Graph P50/P95 performance report.

### 15.5 Scope and current status

This change only modifies the experiment test and runner plus this audit document. It does not modify the Score, Local, Global, Finalize or Candidate Kernel, Host ABI, or production dispatch.

The P0-C1 code and runner are committed, but no A5 device execution is claimed by this commit. Host preflight and device execution must be run in the target A5 environment. P0-C1 does not include FinalizeExternalTopK, Candidate, WQE/SQ, Resolver or CQ; those remain P0-C2/P0-C3.

P0-C1 acceptance is:
- Count and Adaptive both pass the strict Score → Local → Global Host gates;
- all 192 StageStatus records (64 × 3) match their stage-specific epoch and payload oracle for each policy;
- exact Score output, Local candidate membership/padding and Global TopK membership match their CPU oracles;
- rank-order exactness is reported explicitly, not hidden inside membership PASS;
- no downstream stage launches after an upstream gate fails.

## 16. C2.1 unified-build runner: CANN environment source under strict mode — 2026-12-01

### 16.1 Observed failure

The current-source C2.1 build at KVIP commit `8a0f9d0e6d75d4056d2c0a9fd93bece75f90fa46` created its output directory and wrote `test_commit.txt`, but did not create `source-sha256.txt`, either CMake build directory, `libv9_bridge.so`, or `evidence-sha256.txt`. The first build log contained only:

- `OUTPUT_DIR=...`
- the expected source commit

Therefore the runner exited before source hashing and before either CMake configure step. No CCE compile, link, or NPU runtime execution occurred.

### 16.2 Root cause

The runner started with `set -Eeuo pipefail` and previously disabled only nounset around:

```bash
set +u
source "$CANN/set_env.sh"
set -u
```

The A5 CANN 9.2.1 environment script contains an optional driver-install metadata probe:

```bash
driver_install_path_param="$(grep -iw driver_install_path_param $dep_info_file | cut --only-delimited -d"=" -f2-)"
```

The probe is guarded by existence of `/etc/ascend_install.info`. When the optional key is absent, `grep` returns 1; with `pipefail`, the command substitution assignment returns 1. Since the caller still has `errexit` enabled, sourcing the vendor script aborts at this optional probe before the rest of the environment setup completes.

The A5 diagnostic confirmed:
- strict-mode source exits at the optional grep assignment with status 1;
- sourcing with `errexit`, `nounset`, and `pipefail` disabled completes with source return code 0; the committed minimal fix keeps `pipefail` enabled and disables only `errexit`/`nounset`, so that exact combination still requires the A5 confirmation step below;
- `ASCEND_HOME_PATH` is set to `/usr/local/Ascend/cann-9.2.1`;
- `ASCEND_CANN_PACKAGE_PATH` is intentionally exported by the KVIP runner after sourcing, not by this CANN script;
- the parent interactive shell survives when the strict diagnostic is run in a subshell.

This is a shell error-mode interaction, not evidence of a broken CANN installation or a CMake/CCE failure.

### 16.3 Minimal runner fix

Updated `tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh` to:
1. keep `pipefail` enabled;
2. temporarily disable `errexit` and `nounset` only while sourcing the vendor CANN environment script;
3. capture and explicitly check the final `source` return code;
4. validate that `ASCEND_HOME_PATH` is nonempty and points to an existing directory;
5. restore `nounset` and `errexit` immediately after sourcing;
6. explicitly export `ASCEND_HOME_PATH`, `ASCEND_CANN_PACKAGE_PATH`, and `SOC_VERSION` for the build.

The vendor CANN installation is not modified. Strict failure handling remains active for all subsequent source hashing, CMake configuration, compilation, linking, symbol checks, dependency checks and evidence generation.

### 16.4 Current code submission

- Branch: `experiment/nextgen-v4-prefetch-p0c-c1-global-integration`
- Fix commit: `d9c0cedb58bd2eb972eeac5aca47b64f8817b684`
- Updated runner: `tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh`

### 16.5 Validation status and next gate

| Check | Status |
|---|---|
| A5 CANN 9.2.1 strict-source failure reproduced | PASS |
| Same CANN source without errexit completes | PASS |
| Parent interactive shell survives subshell diagnostic | PASS |
| Runner source updated and committed | PASS |
| Runner Bash syntax on A5 | NOT RUN |
| CANN environment gate in updated runner | NOT RUN |
| Source SHA manifest generation | NOT RUN |
| Default-OFF CMake configure/target gate | NOT RUN |
| Opt-in CMake configure / CCE build | NOT RUN |
| Unified shared library / symbols / dependencies | NOT RUN |
| A5 device kernel runtime | NOT RUN |

The next action is to fetch the fix commit, verify the clean worktree and `bash -n`, then rerun the C2.1 build in a child shell that preserves the user's interactive container shell. Do not mark the build PASS until the runner exits zero and the library, manifest, commit, SHA256, symbols and dependency checks all exist and pass.

## 17. CANN source follow-up: errexit must be suppressed for the entire sourced file — 2026-12-01

### 17.1 Evidence that the first fix was insufficient

After commit `d9c0cedb58bd2eb972eeac5aca47b64f8817b684`, the A5 diagnostic was run with:
- `set -Eeuo pipefail`;
- `set +e` and `set +u` before `source`;
- `pipefail` deliberately retained.

The subshell returned `DIAGNOSTIC_RC=1`, but did not print `CANN_SOURCE_RC`, `ASCEND_HOME_PATH`, or the post-source marker. The rebuilt C2.1 runner likewise exited with code 1 after writing only `OUTPUT_DIR` and `test_commit.txt`. No source hash manifest or CMake directory was created.

This proves the earlier temporary `set +e` sequence did not protect the source operation on this host. The evidence is consistent with the sourced vendor script re-enabling `errexit` internally (or otherwise terminating the source operation); the exact internal option mutation has not yet been confirmed from a full trace. Do not describe the earlier fix as validated.

### 17.2 Corrected source invocation

The C2.1 runner was updated again. It now executes the vendor script as the condition of an `if` statement:

```bash
set +u
if source "$CANN/set_env.sh"; then
  CANN_SOURCE_RC=0
else
  CANN_SOURCE_RC=$?
fi
set -Eeuo pipefail
```

Bash suppresses `errexit` throughout a command/function executed in an `if` test context, including a sourced script, even if that script attempts to enable `errexit` internally. The runner then explicitly restores `-E -e -u -o pipefail` after the source returns. `pipefail` remains enabled during sourcing; `nounset` is disabled to tolerate vendor-script optional variables.

The source output is captured in `$OUT/cann-set-env.log`. The runner checks the source return code and verifies that `ASCEND_HOME_PATH` exists before proceeding. All subsequent build commands execute under strict mode.

A local Bash semantic test confirmed that a sourced script containing `set -e`, a failing command, and a later export completes when sourced in an `if` condition; the caller regains strict mode afterward. This validates the shell-control-flow technique, not yet the actual A5 CANN script.

### 17.3 Submission

- Branch: `experiment/nextgen-v4-prefetch-p0c-c1-global-integration`
- Corrective runner commit: `eb4ce1a773eefa6a01618f9ba03549ddd39e6c71`
- File: `tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh`

### 17.4 Remaining validation

| Check | Status |
|---|---|
| First temporary-`set +e` fix shown insufficient on A5 | PASS (failure reproduced) |
| Conditional-source Bash semantics | PASS (isolated shell test) |
| Corrected runner committed | PASS |
| Corrected runner fetched and clean-worktree gate | NOT RUN |
| Corrected runner `bash -n` on A5 | NOT RUN |
| Actual CANN 9.2.1 source returns and prints PASS marker | NOT RUN |
| Source log captured | NOT RUN |
| Source manifest / CMake configure / CCE build | NOT RUN |
| Unified library / symbol / dependency evidence | NOT RUN |
| A5 kernel runtime | NOT RUN |

Next gate: fetch commit `eb4ce1a773eefa6a01618f9ba03549ddd39e6c71`, verify `bash -n`, then rerun the build. If the CANN source gate still fails, inspect the captured `cann-set-env.log` and the vendor script's option/exit statements before making any further changes. Do not proceed to device execution until the complete C2.1 build evidence passes.
