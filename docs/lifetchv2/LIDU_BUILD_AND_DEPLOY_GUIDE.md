# A5 LIDU 融合算子编译、部署与回归验证指南

> 文档日期：2026-12-07  
> 适用分支：main-nextgen  
> 已验证环境：Ascend 950 / CANN 9.2.1 / Python 3.12.13 / torch 2.10.0+cpu / torch_npu 2.10.0.post7  
> 范围：KVIP 内的 A5LiduFusedBatchGetPrepareMtp；不修改 KVAF 源码。

## 0. 五条关键规则

1. LIDU 有两个独立构建层：Ascend 自定义 OPP 算子包和 Torch C++ Extension。只编译其中一层，不代表另一层也更新。
2. ASCEND_OPP_PATH 必须保持 CANN 默认 OPP 根目录，例如 /usr/local/Ascend/cann-9.2.1/opp。
3. KVIP 本地 LIDU Vendor 通过 ASCEND_CUSTOM_OPP_PATH 注入，路径指向当前 worktree 的 _custom_opp/vendors/customize。
4. Graph Capture/Replay 时必须 unset KVIP_LIDU_ACLNN_DEBUG。该调试开关会直接调用 aclrtSynchronizeStream，在 Graph Capture 阶段会触发 EE1016。
5. 完整构建脚本会删除并重建生成目录、本地 OPP 包和 Torch Extension 产物。执行前确认 worktree、产物归属及 Python .pth 指向。

## 1. 编译对象与调用关系

### 1.1 两层构建产物

| 层次 | 输入源码 | 构建方式 | 主要产物 |
|---|---|---|---|
| Ascend 自定义算子 OPP | ops.json、op_host/、op_kernel/ | msopgen gen + 生成工程的 build.sh | .run 安装包、libcust_opapi.so、Kernel .o/.json、Tiling/Proto 库及注册元数据 |
| Torch Extension | torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp、lidu_fused_batch_get_prepare_mtp_op_api.h | setup.py build_ext --inplace | _C.cpython-312-*.so |

两层职责不同：

- OPP 层负责算子定义、Host Tiling、AscendC Kernel 编译、算子注册元数据和 ACLNN API。
- Torch Extension 层负责 PyTorch Schema、PrivateUse1/Meta Dispatch、Tensor 参数检查、ACLNN Workspace/Launch 调用及输出 Alias。
- Python Loader 负责找到本地唯一的 libcust_opapi.so、设置 Vendor 搜索路径、加载 _C 并调用 set_opapi_path。
- python/kvip/operators/lidu.py 是上层入口，最终调用已注册的 Torch Operator。

### 1.2 关键源码位置

| 路径 | 职责 |
|---|---|
| csrc/operators/lidu/ops.json | ACLNN 算子输入、输出和属性定义 |
| csrc/operators/lidu/op_host/a5_lidu_fused_batch_get_prepare_mtp.cpp | Host 注册、Shape/参数校验、Tiling、BlockDim、Workspace、Schedule Mode |
| csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp | AscendC 设备侧 Kernel |
| csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh | 完整 OPP + Torch Extension 构建入口 |
| csrc/operators/lidu/torch_extension/setup.py | NpuExtension 构建配置 |
| csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp | Torch Schema、输入输出校验、PrivateUse1/Meta 注册 |
| csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_op_api.h | ACLNN 动态符号解析、Tensor 转换、Workspace 和 Launch |
| csrc/operators/lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/__init__.py | Standalone Python Loader |
| python/kvip/operators/lidu.py | KVIP Python 公共入口 |
| scripts/env.sh | KVIP Python/KVAF 环境及本地自定义 OPP 路径设置 |

## 2. 环境要求与基线

当前已验证的 A5 环境：

| 项目 | 版本/配置 |
|---|---|
| SoC | Ascend 950 / ascend950 |
| CANN | 9.2.1 |
| Python | 3.12.13 |
| torch | 2.10.0+cpu |
| torch_npu | 2.10.0.post7 |
| 物理设备 | NPU 7 |
| 进程内逻辑设备 | npu:0（设置 ASCEND_RT_VISIBLE_DEVICES=7 后） |

开始前确认：

- 当前 Python 能导入 torch 和 torch_npu。
- CANN 的 msopgen、编译工具链和运行库来自同一套 CANN 环境。
- A5_SOC_VERSION 为 ascend950。
- 不要混用其他 Python 环境生成的 Extension。
- 不要将其他 worktree 的 _custom_opp 或 _C.so 误认为当前 worktree 的产物。

## 3. 完整构建：OPP + Torch Extension

### 3.1 构建前检查

建议在独立、路径明确的 worktree 中构建。完整脚本会清理以下生成目录：

- csrc/operators/lidu/build/custom_op
- csrc/operators/lidu/build/op_dev_staging
- csrc/operators/lidu/_custom_opp
- csrc/operators/lidu/torch_extension/build
- csrc/operators/lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so

因此，脚本会替换当前 worktree 的本地 OPP 和 Extension 产物。构建前应先确认路径和 Git 状态。

### 3.2 推荐命令

下面命令不需要先 source KVIP 的 scripts/env.sh。完整构建脚本会先生成本地 OPP，而 scripts/env.sh 要求本地 libcust_opapi.so 已经存在。

~~~bash
set +e
set +u
set +o pipefail

WT=/path/to/KVIP
CANN=/usr/local/Ascend/cann-9.2.1
PY=/usr/local/python3.12.13/bin/python3

echo "===== SOURCE REVISION ====="
git -C "$WT" rev-parse HEAD
git -C "$WT" status --short

echo
echo "===== CLEAN CANN ENVIRONMENT ====="
unset PYTHONPATH
unset PYTHONHOME
unset LD_LIBRARY_PATH
unset ASCEND_OPP_PATH
unset ASCEND_CUSTOM_OPP_PATH

export PATH="$(dirname "$PY"):$PATH"

source "$CANN/set_env.sh"
CANN_RC=$?
echo "CANN_RC=$CANN_RC"

if [ "$CANN_RC" -ne 0 ]; then
    echo "STOP: CANN_ENV_FAILED"
    exit 2
fi

echo
echo "===== BUILD A5 LIDU OPP AND TORCH EXTENSION ====="

export NANOVLLM_A5_OPS_PYTHON="$PY"
export NANOVLLM_A5_OPS_BUILD_JOBS=8
export A5_SOC_VERSION=ascend950

bash "$WT/csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh"
BUILD_RC=$?

echo "LIDU_FULL_BUILD_RC=$BUILD_RC"
~~~

只有 LIDU_FULL_BUILD_RC=0 才继续产物检查。不要因为脚本返回成功就跳过产物检查和运行时测试。

### 3.3 完整脚本实际执行顺序

当前仓库的构建脚本依次执行：

1. 校验 msopgen、Python 和 Ascend 950 目标。
2. 将 ops.json、Host 源码和 Kernel 源码复制到 staging。
3. 使用 msopgen gen -f aclnn -c ai_core-ascend950 -lan cpp 生成 ACLNN 工程。
4. 将当前 Host/Kernel 源码复制到生成工程。
5. 调用生成工程的 build.sh，通过 OPS_CPU_NUMBER 控制并行构建。
6. 找到生成的 .run 包，并安装到当前 LIDU 的 _custom_opp。
7. 校验本地仅有一个 libcust_opapi.so，且 binary_info_config.json 包含目标算子。
8. 调用 Torch Extension 的 setup.py build_ext --inplace。
9. 在当前 Python 的可写 site-packages 写入 .pth，指向 Extension 目录。
10. 新 Python 进程导入 Standalone 包，验证 Torch Operator 注册存在。

注意：构建脚本中的某条错误提示仍写着“source the CANN 9.1 environment”。这是提示文本，不代表本项目当前验证环境必须降级到 CANN 9.1；本轮实际验证基线为 CANN 9.2.1。

### 3.4 不同源码改动对应的构建动作

| 改动位置 | 应执行的构建 |
|---|---|
| op_kernel/ | 完整构建脚本 |
| op_host/ | 完整构建脚本 |
| ops.json | 完整构建脚本 |
| OPP 注册/生成工程相关文件 | 完整构建脚本 |
| Torch Extension 的 .cpp/.h | 重建 Torch Extension；若同时改了 OPP 源码则执行完整构建 |
| Python Loader / kvip/operators/lidu.py | 通常无需编译，重新启动 Python 进程并验证导入路径 |

仅执行 setup.py build_ext --inplace 不会重新编译 AscendC Kernel，也不会重新生成 OPP 的 libcust_opapi.so、算子 .o/.json 和注册元数据。

### 3.5 仅重建 Torch Extension

只有 Torch C++ Extension 源码发生变化、OPP Kernel/Host/注册定义没有变化时，才使用此路径：

~~~bash
set +e
set +u
set +o pipefail

WT=/path/to/KVIP
PY=/usr/local/python3.12.13/bin/python3

cd "$WT/csrc/operators/lidu/torch_extension"

rm -rf build
rm -f nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so

MAX_JOBS=8 "$PY" setup.py build_ext --inplace
EXT_RC=$?

echo "TORCH_EXTENSION_BUILD_RC=$EXT_RC"

if [ "$EXT_RC" -eq 0 ]; then
    sha256sum nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/_C*.so
fi
~~~

该命令只负责 Extension，不负责 OPP。

## 4. 构建产物验收

完整构建完成后，先检查文件存在性和导出符号，再启动 NPU 测试。

~~~bash
set +e
set +u
set +o pipefail

WT=/path/to/KVIP
VENDOR="$WT/csrc/operators/lidu/_custom_opp/vendors/customize"
OPAPI="$VENDOR/op_api/lib/libcust_opapi.so"
EXT_DIR="$WT/csrc/operators/lidu/torch_extension"

echo "===== 1. REQUIRED FILES ====="

test -f "$OPAPI"
echo "OPAPI_FILE_RC=$?"

find "$VENDOR/op_impl/ai_core/tbe/kernel" -type f \
    \( -name '*.o' -o -name '*.json' \) | sort

find "$VENDOR" -type f -name binary_info_config.json \
    -exec grep -nH 'A5LiduFusedBatchGetPrepareMtp' {} \;

echo
echo "===== 2. ACLNN SYMBOLS ====="

readelf -Ws "$OPAPI" 2>/dev/null | \
    grep -E 'aclnnA5LiduFusedBatchGetPrepareMtp(GetWorkspaceSize)?$'

echo
echo "===== 3. EXTENSION ====="

find "$EXT_DIR" -maxdepth 3 -type f -name '_C*.so' \
    -exec sha256sum {} \;

echo
echo "===== 4. HASHES ====="

sha256sum "$OPAPI"
~~~

至少确认：

- 存在唯一的本地 libcust_opapi.so。
- libcust_opapi.so 导出 aclnnA5LiduFusedBatchGetPrepareMtpGetWorkspaceSize 和 aclnnA5LiduFusedBatchGetPrepareMtp。
- Ascend 950 的 binary_info_config.json 注册了目标算子。
- 对应 Kernel 的 .o 和描述 .json 存在。
- 当前 worktree 的 Torch Extension _C*.so 存在。

符号存在只证明 API 符号可解析，不证明 Kernel 已成功执行；必须继续做设备侧正确性验证。

## 5. 运行时环境：不要混淆两个 OPP 变量

### 5.1 正确含义

| 变量 | 应指向 | 作用 |
|---|---|---|
| ASCEND_OPP_PATH | CANN 默认 OPP 根目录，例如 $CANN/opp | CANN 系统算子和 OPP 搜索根 |
| ASCEND_CUSTOM_OPP_PATH | KVIP 本地 Vendor，例如 $WT/csrc/operators/lidu/_custom_opp/vendors/customize | 加载 KVIP 自定义算子 Vendor |

**不要把 ASCEND_OPP_PATH 改为本地 LIDU Vendor，也不要用一个只包含自定义 Vendor 的隔离目录替换 CANN 完整 OPP 根目录。**

本轮排查中，系统默认 OPP 环境下 NPU Add/Matmul 均通过；将 ASCEND_OPP_PATH 指向隔离 Overlay 后，基础 Add 出现：

- SpaceRegistry is nullptr
- The tiling function does not exist
- aclnnAdds failed, error code 561103

这类错误发生在普通 Add 阶段，不能归咎于 LIDU Kernel。应先恢复 CANN 默认 OPP 根目录，再单独配置 ASCEND_CUSTOM_OPP_PATH。

### 5.2 推荐运行环境初始化

在完成构建、确认本地 OPP 已存在后执行：

~~~bash
set +e
set +u
set +o pipefail

WT=/path/to/KVIP
CANN=/usr/local/Ascend/cann-9.2.1
PY=/usr/local/python3.12.13/bin/python3

unset PYTHONPATH
unset PYTHONHOME
unset LD_LIBRARY_PATH
unset ASCEND_OPP_PATH
unset ASCEND_CUSTOM_OPP_PATH
unset KVIP_LIDU_ACLNN_DEBUG

export PATH="$(dirname "$PY"):$PATH"

source "$CANN/set_env.sh"
CANN_RC=$?

if [ "$CANN_RC" -ne 0 ]; then
    echo "STOP: CANN_ENV_FAILED"
    exit 2
fi

source "$WT/scripts/env.sh"
KVIP_ENV_RC=$?

if [ "$KVIP_ENV_RC" -ne 0 ]; then
    echo "STOP: KVIP_ENV_FAILED"
    exit 3
fi

export PYTHONPATH="$WT/csrc/operators/lidu/torch_extension:$WT/python:$PYTHONPATH"
export ASCEND_RT_VISIBLE_DEVICES=7

echo "ASCEND_OPP_PATH=$ASCEND_OPP_PATH"
echo "ASCEND_CUSTOM_OPP_PATH=$ASCEND_CUSTOM_OPP_PATH"
echo "ASCEND_RT_VISIBLE_DEVICES=$ASCEND_RT_VISIBLE_DEVICES"
echo "PYTHONPATH=$PYTHONPATH"
~~~

scripts/env.sh 会根据 KVIP 构建依赖状态设置 Python/KVAF 路径和 KVAF Kernel 环境，并要求本地恰好存在一个 LIDU libcust_opapi.so。因此它应在完整构建之后执行。

### 5.3 Python 导入顺序和路径确认

Standalone 包的 __init__.py 会：

1. 在当前 worktree 的 _custom_opp/vendors 下查找唯一的 libcust_opapi.so。
2. 将对应 Vendor 加入 ASCEND_CUSTOM_OPP_PATH。
3. 导入 torch、torch_npu 和 _C。
4. 调用 _C.set_opapi_path，将当前 worktree 的 OPAPI 绝对路径传给 C++ Extension。
5. 暴露 lidu_fused_batch_get_prepare_mtp_out 等 Torch Operator。

新 Python 进程中执行：

~~~bash
"$PY" -u - <<'PY'
import os
import torch
import torch_npu
import nanovllm_dsa_lidu_fused_batch_get_prepare_mtp as opp
import kvip

print("TORCH:", torch.__version__)
print("TORCH_NPU:", torch_npu.__version__)
print("OPAPI:", opp._OPAPI)
print("EXTENSION:", opp._C.__file__)
print("KVIP:", kvip.__file__)
print("ASCEND_OPP_PATH:", os.getenv("ASCEND_OPP_PATH"))
print("ASCEND_CUSTOM_OPP_PATH:", os.getenv("ASCEND_CUSTOM_OPP_PATH"))

opname = "nanovllm_dsa::lidu_fused_batch_get_prepare_mtp_out"
assert torch._C._dispatch_has_kernel_for_dispatch_key(
    opname, "PrivateUse1"
)
print("TORCH_PRIVATEUSE1_DISPATCH_PASS")
PY
~~~

必须确认打印的 OPAPI、Extension 和 KVIP 路径都来自预期 worktree，不能只看文件名。

### 5.4 多 worktree 与 .pth 风险

完整构建脚本会在 Python site-packages 写入 nanovllm_dsa_lidu_fused_batch_get_prepare_mtp.pth。该文件指向构建时的 Extension 目录。多个 worktree 共用同一个 Python 环境时，后一次构建可能覆盖该 .pth，导致 Python 导入另一个 worktree 的 Extension。

规避方法：

- 每次切换 worktree 都检查 opp._C.__file__ 和 opp._OPAPI。
- 测试命令显式把当前 worktree 的 Extension 目录加入 PYTHONPATH。
- 不要仅凭 import 成功就认定加载的是当前 worktree 产物。
- 不同 worktree 并行构建时，优先使用独立 Python 环境或避免共享同名 .pth。

## 6. 先做 CANN 基础算子检查

在执行 LIDU 前，先验证基础 NPU Runtime：

~~~bash
timeout -k 5s 90s "$PY" -u - <<'PY'
import torch
import torch_npu

torch.npu.set_device(0)

x = torch.tensor([1.0, 2.0], device="npu:0")
y = x + 1.0
torch.npu.synchronize()
assert y.cpu().tolist() == [2.0, 3.0]

a = torch.arange(16, dtype=torch.float32, device="npu:0")
b = a.reshape(4, 4) @ a.reshape(4, 4).T
torch.npu.synchronize()

print("ADD_RESULT:", y.cpu().tolist())
print("MATMUL_RESULT:", b.cpu().tolist())
print("BASE_CANN_RUNTIME_PASS")
PY
~~~

如果 Add/Matmul 不通过，先停止 LIDU 排查，检查 CANN 环境、ASCEND_OPP_PATH、系统 OPP 完整性和运行库加载。不要在基础算子已经失败时继续判断 LIDU 输出。

## 7. 正确性回归顺序

所有 Graph 测试都必须保持：

~~~bash
unset KVIP_LIDU_ACLNN_DEBUG
~~~

### 7.1 R10：单请求 Eager，Profile OFF

~~~bash
timeout -k 5s 120s "$PY" -u \
    "$WT/tests/operators/lidu/test_r10_single_request_profile_off.py" \
    --device 0 \
    --profile-enabled 0
~~~

重点检查 Counts、Resident、Destination 和输出 Alias。

### 7.2 R11：单请求 Eager，Profile ON

~~~bash
timeout -k 5s 120s "$PY" -u \
    "$WT/tests/operators/lidu/test_r10_single_request_profile_off.py" \
    --device 0 \
    --profile-enabled 1
~~~

Profile ON 是通过算子输入 profile_enabled 控制的，不需要打开 ACLNN Debug。检查 Profiling Buffer 是否被实际写入。

### 7.3 R7：原有融合算子回归

~~~bash
unset KVIP_LIDU_ACLNN_DEBUG

timeout -k 5s 180s \
    "$PY" -u "$WT/tests/operators/lidu/test_lidu.py" \
    --device 0
~~~

当前测试覆盖：

- Q4 All-Hit。
- Eager 执行。
- NPUGraph Capture。
- 三轮 Graph Replay。
- Destination 与 TopK 的一致性。
- 空 Padding Row。
- All-Miss 安装，期望 Counts 为 [2048, 0, 2048]。
- 再次调用后 All-Hit，期望 Counts 为 [0, 0, 0]。
- Slot/Token 正反向映射检查。

**当前测试边界：** 该测试的 Batch=2，但第二个请求是空 Padding Row，不等价于两个有效请求同时执行。它也没有替代 Profile ON Graph Replay 和 Prefetch 联合路径验收。

### 7.4 当前已获得的验证记录

| 验证项 | 已知结果 |
|---|---|
| NPU Add/Matmul，CANN 默认 OPP | PASS |
| R10 单请求 Profile OFF | PASS |
| R11 单请求 Profile ON | PASS |
| R7 原有 LIDU Eager/Graph/All-Miss/重复调用 | PASS |
| ACLNN Debug 打开时 Graph Capture | 不支持；显式 Stream Sync 与 Capture 冲突 |

以上结果来自 2026-12-07 的 A5 运行日志。它们不代表多请求、Profile Graph Replay 或 Prefetch 联合场景已经通过。

## 8. ACLNN Debug 与 Profiling 的区别

这两个开关不能混为一谈：

| 项目 | 控制方式 | 作用 |
|---|---|---|
| 算子 Profiling | 输入 Tensor profile_enabled | Kernel 写入 Profiling Buffer |
| ACLNN Debug | 环境变量 KVIP_LIDU_ACLNN_DEBUG=1 | Host 侧打印符号、Workspace、Launch 状态，并额外同步 Stream |

当前 Debug 实现会在 ACLNN Launch 后直接执行 aclrtSynchronizeStream(aclStream)。该同步在 Eager 诊断时可以帮助确认异步错误，但在 NPUGraph Capture 阶段不受支持。

因此：

- R10/R11 Eager 诊断可按需启用 Debug。
- R7、Graph Capture、Graph Replay 和任何 Graph 性能测试必须 unset Debug。
- 需要验证 Profile ON 时，使用 profile_enabled=1，不要用 Debug 代替 Profiling。
- Debug 打开导致的 EE1016 不应直接判定为 Kernel Graph 不兼容。

## 9. 常见故障定位表

| 现象 | 优先检查 | 不要立即做的事 |
|---|---|---|
| libcust_opapi.so 找不到 | 本地 OPP 是否生成、Standalone Loader 找到的 Vendor 是否唯一 | 不要先重编 Torch Extension |
| ACLNN 符号不存在 | readelf -Ws、加载的 OPAPI 绝对路径、产物是否来自当前 worktree | 不要只看文件存在 |
| Launch 返回成功但输出仍是 Sentinel | Workspace Size、Launch Status、Kernel 注册元数据、当前进程映射的 OPAPI/OPMaster/Kernel 产物 | 不要直接把 Extension 编译成功当作 Kernel 执行成功 |
| 普通 Add 报 SpaceRegistry is nullptr / Tiling Function 不存在 | 恢复 CANN 默认 ASCEND_OPP_PATH，检查系统 OPP 完整性 | 不要把本地 Vendor/隔离 Overlay 设置成 ASCEND_OPP_PATH |
| Graph Capture 报 Stream Synchronization 不支持 | unset KVIP_LIDU_ACLNN_DEBUG 后重测 | 不要因此重编 Kernel |
| setup.py build_ext 成功但设备结果不变 | 确认是否实际需要重建 OPP Kernel；检查 Extension 和 OPAPI 的绝对路径/SHA256 | 不要反复只编译 Extension |
| scripts/env.sh 报找不到唯一 OPAPI | 先完成 OPP 构建，检查 _custom_opp/vendors/*/op_api/lib 是否恰好一个 | 不要手工拼接错误的 Vendor 路径 |
| 导入成功但来自旧 worktree | 检查 .pth、PYTHONPATH、opp._C.__file__ 和 opp._OPAPI | 不要以 import 成功作为路径验收 |

## 10. 后续验收矩阵

R7 通过后，建议按以下顺序扩展，不要同时修改 Kernel、Planner、Prefetch 和服务调度：

1. 双有效请求：Batch=2，两个请求都有有效 Key；验证独立 Request State、Counts、Resident、Destination 和反向映射。
2. 混合命中率：分别构造 All-Hit、All-Miss、Mixed Hit/Miss，检查每个请求的计数和状态隔离。
3. 更大 Batch：Batch=4，并覆盖不同 Query 数和不同有效序列长度。
4. Profile ON + Graph：先确保无 Debug Stream Sync，再验证 Capture/Replay 下 Profiling Buffer 的行为。
5. Prefetch 联合路径：验证 WQE/CQ、Resolver、候选描述符、状态流转和 NextGen Candidate/Resolver 接口。
6. 性能验收：在正确性矩阵通过后，再按固定设备、固定输入、固定预热和迭代次数比较旧 LIFetchV2 与 NextGen。

每一步都记录 Git SHA、CANN/Python/torch_npu 版本、环境变量、构建产物 SHA256、测试命令、退出码和完整日志。

## 11. 本文依据的仓库文件

- csrc/operators/lidu/build_lidu_fused_batch_get_prepare_mtp.sh
- csrc/operators/lidu/ops.json
- csrc/operators/lidu/op_host/a5_lidu_fused_batch_get_prepare_mtp.cpp
- csrc/operators/lidu/op_kernel/a5_lidu_fused_batch_get_prepare_mtp.cpp
- csrc/operators/lidu/torch_extension/setup.py
- csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_ops.cpp
- csrc/operators/lidu/torch_extension/csrc/lidu_fused_batch_get_prepare_mtp_op_api.h
- csrc/operators/lidu/torch_extension/nanovllm_dsa_lidu_fused_batch_get_prepare_mtp/__init__.py
- scripts/env.sh
- tests/operators/lidu/test_lidu.py
- tests/operators/lidu/test_r10_single_request_profile_off.py
