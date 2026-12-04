# LIFetchV2 / KVAF c44b0d15 阶段性迁移总结

- 日期：2026-12-04
- KVIP 分支：`experiment/lifetchv2-nextgen-dynamic-integration`
- KVIP 初始基线 HEAD：`7a1692d9af56deb6dd39b1ae043ff0b42c9d7383`
- KVIP 最新提交（本次 API 预检及 Revision 锁更新后）：`1249130b1f4c6ef9098ad6eb276c25c301efec60`
- KVAF 工作树：`/tmp/KVAF-main-c44b0d15-seq-preflight`
- KVAF 基线 HEAD：`c44b0d15f79114f8f7f7855f28d78836b9fbda87`
- CANN：`/usr/local/Ascend/cann-9.2.1`
- Python：`/usr/local/python3.12.13/bin/python3`，版本 3.12.13
- 当前目标：KVIP 默认 URMA transport 下完成 LIFetchV2 与 NextGen Dynamic Planner 的迁移集成；不将 LIFetchV2 替换成普通 KVAF BatchGet 调用。

## 1. 本阶段结论

KVAF 新基线 `c44b0d15` 已成功应用 KVIP 侧三个迁移补丁，并在 A5/CANN 9.2.1 环境完成最小 NPU 构建：

- CMake configure：PASS
- KVAF C++ / AIV Kernel / Python Extension build：100% PASS
- Python 导入 `kvaf`：PASS
- `kvaf.NpuRuntime` 符号导入：PASS
- `begin_get_graph` / `get_graph_urma_resources` / `end_get_graph`：PASS
- `torch.npu.is_available()`：True
- `torch.npu.device_count()`：8

当前已完成**KVAF 编译、Python 扩展导入、URMA Graph API 符号检查及 NPU Runtime 可用性预检**。`torch` 显示 `2.10.0+cpu`，但 `torch_npu` 加载后 `torch.npu.is_available()` 返回 True 且可见 8 张 NPU；这证明当前 Python 进程的 NPU Runtime 可用性预检通过，不等于 URMA Graph Lease 已经在设备上成功执行。尚未完成 KVAF NPU Graph Lease 真机执行、KVIP LIFetchV2 编译、Eager/Graph 正确性及性能对比。不得把本阶段描述为端到端迁移完成。

## 2. 构建故障根因及修正

首次执行 `build.sh npu --without-aicpu` 时，CMake 在 `runtime/CMakeLists.txt` 找不到：

`boost/property_tree/json_parser.hpp`

该问题不是本次 KVAF 补丁引入的新依赖。KVAF 构建脚本的 NPU 默认配置仍打开 CPU Pull / NPU Pull；`--without-aicpu` 只关闭 AICPU，不关闭这两个 Pull 功能。Runtime 仅在 `KVAF_ENABLE_CPU_OFFLOAD OR KVAF_ENABLE_NPU_PULL` 时查找 Boost。

恢复策略：不安装 Boost、不修改源码，复用之前已验证的最小构建配置，显式关闭 CPU Pull / NPU Pull，保留 AIV Get/Put、Runtime 和 Python Binding。

## 3. 已应用补丁

三个补丁按顺序应用到 KVAF `c44b0d15`：

1. `scripts/patches/kvaf-main-fused-device.patch`
   - 将 URMA AIV Batch Get device 实现抽取为可复用头文件 `kvaf_batch_get_device.h`。
   - 保留原 Kernel wrapper，并增加 `KVIP_KVAF_URMA_REGISTERED_BASE` 相关适配。
2. `scripts/patches/kvaf-main-fused-resources.patch`
   - 增加 Graph Lease 下的 URMA 资源与 UBMem mapped base 暴露接口。
   - URMA Provider 暴露 Channel Entity、Status、Queue State、Worker Count、Jettys/Core。
   - UBMem Provider 暴露映射区域 Base Address。
   - 增加 Python Runtime 对应接口。
3. `scripts/patches/kvaf-prepared-get-lease.patch`
   - 修正 Prepared Graph Lease 资源查询与 Lease 生命周期/转发路径。

应用后 `git diff --check`：PASS。补丁修改范围为 11 个既有文件及 1 个新增头文件。

## 4. 正确的 LIFetchV2 对接路径：URMA，不是 UBMem

KVIP 当前 `scripts/build.py` 定义：

- `--transport` 可选 `urma` / `ubmem`
- 默认值为 `urma`
- `transport=urma` 时检查 `get_graph_urma_resources`，并构建 `lifetch` 与 `lifetchv2`
- `transport=ubmem` 时额外应用 `patches/kvaf-ubmem-device-get.patch)，构建单独的 UBMem LIFetch/Index Update 路径，并检查 `get_graph_mapped_base`

因此，用户此前记得的 UBMem 对应的是另一条 UBMem LIFetch 变体；**当前 LIFetchV2 迁移主路径应保持 `--transport urma`**。

必须区分两件事：

- KVAF URMA AIV Batch Get 是 KVAF 提供的底层 URMA Provider / Runtime 能力及可复用 device helper。
- LIFetchV2 不是简单调用 `kvaf.batch_get()`。其 Kernel 保留自身 Score、WQE 构造、SQ/doorbell 提交、CQ Completion 和 TopK/Post 逻辑；KVAF 通过 Graph Lease 暴露底层 URMA 资源，保证资源生命周期。

代码证据：
- KVIP：`csrc/operators/lifetchv2/op_kernel/urma/post.h` 使用 `UrmaEntity`、`UrmaQueueState`、`JettyBinding`，并更新 SQ Producer Index、Doorbell。
- KVIP：`csrc/operators/lifetchv2/op_kernel/urma/completion.h` 处理 CQE drain / completion。
- KVAF 补丁：`GetPreparedGraphUrmaResources` 返回 Channel Entity、Status、Queue State、Worker Count、Jettys/Core。
- KVAF 补丁：`GetPreparedGraphMappedBase` 属于 UBMem Provider 的另一套接口，不应误作 LIFetchV2 URMA 资源接口。

## 5. 本次 KVAF 构建配置

构建目录：`/tmp/KVAF-main-c44b0d15-seq-preflight/build-npu`

关键配置：

| 选项 | 值 |
|---|---|
| `KVAF_BUILD_PYTHON` | ON |
| `KVAF_ENABLE_AIV_BATCH_GET` | ON |
| `KVAF_ENABLE_AIV_BATCH_PUT` | ON |
| `KVAF_ENABLE_AICPU_URMA` | OFF |
| `KVAF_ENABLE_AICPU_CPU_PUSH` | OFF |
| `KVAF_ENABLE_CPU_OFFLOAD` | OFF |
| `KVAF_ENABLE_NPU_PULL` | OFF |
| `KVAF_BUILD_REMOTE_CPU_SERVICE` | OFF |
| `BUILD_TESTING` | OFF |
| CMake build parallelism | 2 |

构建输出包含以下成功目标：

- `kvaf_execute_batch_get_kernel`
- `kvaf_execute_batch_put_kernel`
- `kvaf_gather_batch_get_kernel`
- `kvaf_scatter_batch_get_kernel`
- `kvaf_execute_batch_get_host`
- `kvaf_execute_batch_put_host`
- `kvaf_default_access_operator`
- `kvaf_npu_runtime`
- `_kvaf.cpython-312-aarch64-linux-gnu.so`

Python 导入输出：
- `torch==2.10.0+cpu`
- `torch_npu` 可导入
- `kvaf` 从当前 build-npu/python 成功导入
- `kvaf.NpuRuntime` 符号存在

注意：`torch` 显示为 CPU wheel，`torch_npu` import 成功不等于 NPU runtime 已完成真机验证。本轮未证明 `torch.npu.is_available()`、设备访问、URMA Graph Lease 调用或实际 DMA 成功。

## 6. 当前阶段状态

| 阶段 | 状态 | 说明 |
|---|---|---|
| KVIP/KVAF 基线锁定 | PASS | KVIP HEAD 7a1692d；KVAF HEAD c44b0d15 |
| 三个 KVAF Patch 应用 | PASS | 顺序应用、diff check 通过 |
| KVAF 最小 CMake 配置 | PASS | CPU Pull/NPU Pull 关闭，未安装 Boost |
| KVAF AIV Get/Put 编译 | PASS | 构建日志显示对应 Kernel/Host targets 完成 |
| KVAF Python Extension 编译 | PASS | `_kvaf.cpython-312-aarch64-linux-gnu.so` 生成 |
| Python 导入 | PASS | `import kvaf` 与 `NpuRuntime` 符号通过 |
| 新增 URMA Lease API 精确断言 | PASS | `begin_get_graph`、`get_graph_urma_resources`、`end_get_graph` 均存在 |
| NPU Runtime 可用性预检 | PASS | `torch.npu.is_available()=True`，设备数 8；尚未执行 URMA Graph Lease |
| KVAF Graph Lease 真机执行 | TODO | 需创建实际 Get Graph Lease 并读取 URMA resources，验证生命周期 |
| KVIP Revision 更新 | PASS | `scripts/build.py` 已固定 KVAF `c44b0d15f79114f8f7f7855f28d78836b9fbda87` |
| KVIP LIFetch/LIFetchV2 编译 | TODO | 应复用现有 KVAF build-npu，避免重新构建 KVAF |
| LIFetchV2 Eager/Graph 正确性 | TODO | 未开始 |
| Dynamic Planner 接入及回归 | TODO | 保留 Native 路径，NextGen 实验路径单独验证 |
| Dynamic LI vs LIFetchV2 同条件性能对比 | TODO | 尚未开始 |

## 7. 下一步执行顺序

1. 用当前 build-npu Python 环境精确检查：
   - `hasattr(kvaf.NpuRuntime, "get_graph_urma_resources")`
   - 若测试 UBMem 变体才检查 `get_graph_mapped_base`。
2. 运行 KVAF `bindings/verify_python_binding.py --require-npu`，检查实际 NPU Runtime，而不只做 Python import。
3. 已将 KVIP `scripts/build.py` 的 KVAF `REVISION` 从旧的 `54b5fd0b...` 更新到 `c44b0d15...`（提交 `1249130b1f4c6ef9098ad6eb276c25c301efec60`）。
4. 使用 `--transport urma --skip-kvaf-build --kvaf-root /tmp/KVAF-main-c44b0d15-seq-preflight` 复用已构建 KVAF，完成 LIDU 依赖及 KVIP LIFetch/LIFetchV2 构建。
5. 在实际 KVAF Graph Lease 生命周期内调用 `get_graph_urma_resources(lease)`，验证资源取用、生命周期与设备可见性。
6. 先验证 LIFetchV2 Native/原有路径，再验证 NextGen Dynamic Planner 路径；保持 Producer/Consumer、Round 资源预算、Ready Mask 与同步契约一致。
7. Eager、Graph Replay、BS4 回归和 BS16 性能测试通过后，再进行 Dynamic LI vs LIFetchV2 同条件对比。

## 8.1 KVIP Build Script 安全审计（新增）

在进入 KVIP 统一构建前，发现两个脚本具有不符合当前现场保护要求的行为：

1. `scripts/build.sh` 第 4 行使用 `set -euo pipefail`。后续本轮不通过该 wrapper 启动构建，而是直接调用指定 Python 解释器执行 `scripts/build.py`。
2. `scripts/build.py` 默认会调用 `csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh`。该脚本：
   - 使用 `set -euo pipefail`；
   - 执行 `rm -rf` 删除 `csrc/operators/lidu/build/custom_op`、`build/op_dev_staging`、`_custom_opp`；
   - 删除 Torch Extension 的 `build` 目录及已有 `_C*.so`；
   - 重新安装本地 OPP 并写入 site-packages 的 `.pth` 文件。

**因此，禁止直接运行默认 KVIP build 流程。** 先检查是否已有唯一、完整的 LIDU vendor library 和 Python extension。如果二者都存在且确认可复用，使用 `--skip-lidu-build`；如果缺少任一产物，先制定隔离构建/备份恢复方案，禁止直接触发上述清理操作。

后续构建命令必须：
- 不调用包含 `set -euo pipefail` 的 `scripts/build.sh` wrapper；
- 不触发未经审计的 LIDU 清理/重建脚本；
- 使用 `scripts/build.py --skip-kvaf-build --skip-lidu-build`（仅在 LIDU 产物检查通过后）；
- 保留原始工作树、产物、日志，所有修改前先记录 Git 状态与产物路径。

## 8. 操作约束

- 所有后续 Shell 脚本禁止使用 `set -Eeuo pipefail`、`set -euo pipefail`、`set -e`。
- 使用 `set +e`、`set +u`、`set +o pipefail`，关键命令显式记录返回码。
- 不自动删除工作树、构建目录、已有产物或日志。
- 不将 Python import 成功等同于 NPU 真机执行成功。
- 不将 LIFetchV2 描述成普通 KVAF BatchGet 的简单替换。
- 当前阶段只做 KVAF 新基线与 KVIP LIFetchV2 集成；UBMem 是单独 transport 变体，不混入当前 URMA 主线。
