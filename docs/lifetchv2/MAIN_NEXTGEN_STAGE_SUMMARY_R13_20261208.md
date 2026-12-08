# main-nextgen 阶段性研发总结与 R13 修复记录

> 日期：2026-12-08  
> 仓库：zxdgongjue-spec/KVIP  
> 集成分支：main-nextgen  
> 当前代码基线：892ef9e1f87a33fd7a9bd258f7c20e6230f6af24  
> KVAF 固定基线：54b5fd0b4703ed849467f357cfaca9f499236798  
> 约束：只修改 KVIP；不修改 KVAF；保留原有 LIFetchV2 / QLI / Score / PostGroup / URMA / Prefetch 行为边界。

## 1. 阶段结论

本阶段已完成 NextGen 动态 Score 与 Prefetch R6 运行时集成、A5 构建/运行环境梳理，以及 R13 Stateful 融合路径故障的源码定位和针对性修复。

当前必须区分三种状态：

| 项目 | 状态 | 说明 |
|---|---|---|
| 动态 Score / Prefetch 集成 | 已合入 main-nextgen | Prefetch 保持 opt-in，不代表性能验收完成 |
| R7 / R10 / R11 历史设备验证 | 已有 PASS 记录 | 不等价于 R13 通过 |
| R13 pack-error 初始化修复 | 源码修复已提交 | 尚待 A5 NPU Stateful 定向回归，不标记为设备 PASS |

不再以反复编译作为排障方法。R13 已有明确错误字段、写入位置和可证伪的错误位模型；后续只执行一次针对性 LIFetch Kernel 构建，再运行唯一的 Stateful 回归。

## 2. main-nextgen 已合入内容

| Commit | 内容 | 阶段意义 |
|---|---|---|
| a6fd1266 | NextGen Prefetch runtime、融合 reservation、Host contracts 与诊断接入 | Prefetch 保持 opt-in；性能资格、完整候选覆盖和边界/Stateful 回归仍需完成 |
| 03fde9ee | 合入 Weighted Dynamic Score 调度及 Prefetch R6 集成 | 保留 Prefetch R6 runtime/ABI |
| bf19d36d / 9d0a9122 | R10 Profile OFF、R11 Profile ON 单请求诊断用例 | 建立单请求设备侧验证入口 |
| 0250599f | OPP 路径导入追踪测试 | 排查自定义 OPP / Python Loader 路径 |
| 89f25772 | A5 LIDU 编译、部署与运行时验证指南 | 固化构建环境、产物归属及 Graph Debug 约束 |
| 892ef9e1 | 初始化 Terminal Pack Error 状态字 | R13 源码修复 |

以上提交均位于当前 main-nextgen 的祖先历史中，不需要另行 cherry-pick 或重复合入。

## 3. 已有验证证据与适用边界

### 3.1 环境基线

- SoC：Ascend 950DT_9582（A5）。
- CANN：9.2.1。
- Python：3.12.13。
- torch_npu：2.10.0.post7。
- KVAF：固定在 54b5fd0。
- KVAF 源码不属于本阶段修改范围。

### 3.2 已有 PASS 记录

| 验证项 | 历史结果 | 说明 |
|---|---|---|
| R7 Eager | PASS | 原有融合算子路径 |
| R7 Graph Capture / Replay | PASS | 包含重复 Replay |
| R7 All-Hit / All-Miss | PASS | 检查命中与冷数据安装 |
| R7 重复调用 | PASS | 检查状态恢复与再次调用 |
| R10 Profile OFF | PASS | 单请求 Eager |
| R11 Profile ON | PASS | 单请求 Profiling |

这些记录说明基础执行和既有回归入口已有可用证据，但不能替代 R13 的跨轮 Stateful 验证，也不能据此宣称 Prefetch ON 的端到端性能验收已经完成。

### 3.3 Prefetch 当前边界

- NextGen Prefetch 运行时已接入 main-nextgen。
- Weighted Dynamic Score 与 Prefetch R6 已集成。
- Prefetch 保持 opt-in。
- Prefetch 性能调优、完整候选覆盖、Boundary / Stateful 回归和端到端验收仍需独立完成。
- R13 Stateful fixture 的 prefetch_tokens 为 0，因此它验证的是持久状态、驱逐和重新补拉正确性，不是 Prefetch WQE 吞吐测试。

## 4. R13 故障定义与复现语义

R13 对应 Legacy Stateful NPU/Prefetch 阶段的 Stateful 检查项，不是 GitHub Issue #13。

对应代码：

- tests/operators/lifetch/support/correctness.py：stateful_inputs、require_stateful_round。
- tests/operators/lifetch/support/execution.py：run_stateful。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/kernel.cpp：PackUniqueLocal 调用及 packError 读取。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/parallel_post.h：PackUniqueLocal 错误位写入。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/emit.h：Emit 错误位写入。

Stateful fixture 固定条件：

| 参数 | 值 |
|---|---:|
| Batch | 2 |
| History | 12288 |
| Resident | 4096 |
| Heads | 32 |
| Token Bytes | 656 |
| Output Stride | 4096 + 3 × 128 |
| Prefetch Tokens | 0 |

四轮状态变化：

| Round | 阶段 | 期望 Final Reads / Request | 预期状态 |
|---|---|---:|---|
| 1 | load_A | 2048 | 首次加载 A |
| 2 | hit_A | 0 | A 保持驻留 |
| 3 | evict_A_with_BC | 4096 | B/C 替换 A |
| 4 | reload_A | 2048 | A 被驱逐后重新补拉 |

Serial 四轮已通过；Fused 路径在 Stateful 检查中失败，观测到 completion=392。此前的诊断记录进一步指出 terminal_query_errors 的 d[2]=392。

必须区分错误字段：

- d[2] = packError。
- d[3] = indexError。
- d[4] = post error。
- d[5] = prefetch error。

因此，当前 R13 的 392 首先属于 Terminal Pack 错误路径，不能把它直接解释为 KVAF CQE 状态错误，也不应优先修改 DrainQueue、URMA 或 KVAF。

## 5. R13 根因分析

### 5.1 错误字的语义

kernel.cpp 将以下地址传给 PackUniqueLocal：

- Producer：postScratch[bitmapWords + 8]。
- Consumer：PackUniqueLocal 返回并经过 VF 完成同步后，读取 postScratch.GetValue(bitmapWords + 8)。

该字是 UB scratch 中的 OR 累积错误状态，不是天然清零的局部变量。

当前定义的错误位：

| Bit | 数值 | 含义 | 写入位置 |
|---|---:|---|---|
| 0 | 1 | Token 超出 History | PackUniqueLocal |
| 1 | 2 | Emit 无法解析有效 Slot | Emit |
| 3 | 8 | Slot Capacity 超限 | PackUniqueLocal |

合法错误位掩码为：

**0x01 | 0x02 | 0x08 = 0x0B**

R13 观测值：

**392 decimal = 0x188**

0x188 不属于上述合法错误位的任何组合。只要这些定义的写入者正常执行，未初始化或被复用的错误字就可能把历史 UB 内容传播为本轮 packError。

### 5.2 修复位置和同步顺序

在 PackUniqueLocal 入口处，由 thread 0 初始化错误字：

~~~cpp
if(!tid)error[0]=0;
~~~

随后执行原有 block rendezvous：

~~~cpp
asc_syncthreads();
~~~

再进入 capacityProbe 判断和后续错误写入。

这个顺序有三个关键性质：

1. 每次 PackUniqueLocal 调用都重新初始化，不依赖前一次调用或 TBuf 初始内容。
2. 初始化位于 capacityProbe early-return 之前，提前返回也不会遗留旧错误字。
3. 所有 atomic OR 写入者以及后续 Emit 都在初始化后的同步边界之后运行。

错误字由真正拥有并写入该 UB scratch 的设备任务负责初始化，不需要 Host 侧清理 Workspace。

### 5.3 修复范围

当前修复只修改 KVIP：

- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/parallel_post.h

不修改：

- KVAF 源码及 SQ/CQ ABI。
- WQE 构造和 Doorbell 提交协议。
- CQ 消费者及 DrainQueue。
- Resolver / Mapping Commit。
- 原有 LIFetchV2 / QLI / Score / PostGroup 业务路径。

## 6. 已提交修复与回归保护

### 6.1 R13 修复提交

Commit：892ef9e1f87a33fd7a9bd258f7c20e6230f6af24

Message：fix(lifetch): initialize terminal pack error status

改动：terminal/parallel_post.h 新增 3 行，在 PackUniqueLocal 的第一处 block rendezvous 前清零 error[0]。

### 6.2 源码契约回归测试

新增：

tests/operators/lifetch/test_terminal_pack_error_status.py

该测试不需要 CANN、NPU 或重新编译，检查：

1. PackUniqueLocal 每次调用都会初始化错误字。
2. 初始化先于 block barrier、capacityProbe early return 和错误写入。
3. Emit 在初始化同步边界之后运行。
4. 错误位定义仍为 0x0B，392 不属于合法错误位组合。
5. Producer / Consumer 使用相同 scratch 偏移。
6. packError 读取发生在 VF 完成同步之后。

执行：

~~~bash
python3 -m pytest -q tests/operators/lifetch/test_terminal_pack_error_status.py
~~~

这是源码结构回归，不替代 NPU 正确性验证。

## 7. 后续只执行一次的验证流程

### 第一步：源码契约测试

先运行第 6.2 节的 pytest。失败则停止，不进入设备构建。

### 第二步：只构建一次 LIFetch，不重建 KVAF / LIDU

R13 修改的是 KVIP 的 AscendC Terminal Kernel。当前 R13 测试运行器在 fused path 中调用：

`build_libraries(cache_dir=KVAF_ROOT/build-npu/lifetch, ...)`

因此，手工预构建必须使用**同一个 cache_dir**，否则测试运行器会把它视为另一套缓存并再次编译。不要使用 `WT/build/lifetch`。

当前已确认的 pinned KVAF：

- Root：`/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205`
- Revision：`54b5fd0b4703ed849467f357cfaca9f499236798`
- NPU 物理 ordinal：4
- Python：`/usr/local/python3.12.13/bin/python3`
- CANN：`/usr/local/Ascend/cann-9.2.1`

执行一次定向构建：

~~~bash
set +e
set +u
set +o pipefail

WT=/tmp/KVIP-main-nextgen-postmerge-20261207
KVAF_ROOT=/tmp/KVAF-prefetch-p1-pinned-54b5fd0-20261205
EXPECTED_KVAF=54b5fd0b4703ed849467f357cfaca9f499236798
PY=/usr/local/python3.12.13/bin/python3
CANN=/usr/local/Ascend/cann-9.2.1
DEVICE=4

echo "===== SOURCE / PINNED DEPENDENCY ====="
git -C "$WT" rev-parse HEAD
git -C "$KVAF_ROOT" rev-parse HEAD
git -C "$KVAF_ROOT" status --short

if [ "$(git -C "$KVAF_ROOT" rev-parse HEAD)" != "$EXPECTED_KVAF" ]; then
    echo "STOP: KVAF_REVISION_MISMATCH"
    exit 2
fi

if [ ! -f "$KVAF_ROOT/build-npu/CMakeCache.txt" ]; then
    echo "STOP: PINNED_KVAF_BUILD_CACHE_MISSING"
    exit 3
fi

if [ ! -f "$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_get_kernels.o" ] ||
   [ ! -f "$KVAF_ROOT/build-npu/bin/kvaf_execute_batch_put_kernels.o" ]; then
    echo "STOP: PINNED_KVAF_KERNELS_MISSING"
    exit 4
fi

echo
echo "===== LOAD CANN / PYTHON ====="
source "$CANN/set_env.sh"
CANN_RC=$?
if [ "$CANN_RC" -ne 0 ]; then
    echo "STOP: CANN_ENV_FAILED"
    exit 5
fi

export PATH="$(dirname "$PY"):$PATH"
export PYTHONPATH="$WT/python:${PYTHONPATH:-}"
export WT KVAF_ROOT PY DEVICE

echo
echo "===== BUILD KVIP LIFETCH ONCE; DO NOT BUILD KVAF ====="
"$PY" - <<'PY'
import os
from pathlib import Path
import acl
import torch
import torch_npu  # noqa: F401
from kvip.runtime.build import build_libraries, kvaf_build_paths

wt = Path(os.environ["WT"]).resolve()
kvaf_root = Path(os.environ["KVAF_ROOT"]).resolve()
device = int(os.environ["DEVICE"])

torch.npu.set_device(device)
soc = acl.get_soc_name()
kvaf_build = kvaf_root / "build-npu"
cann, headers = kvaf_build_paths(kvaf_build)

print("DEVICE=", device)
print("SOC_VERSION=", soc)
print("CANN=", cann)
print("KVAF_HEADERS=", headers)
print("LIFETCH_CACHE=", kvaf_build / "lifetch")

(library,) = build_libraries(
    cache_dir=kvaf_build / "lifetch",
    cann=cann,
    headers=headers,
    soc=soc,
    operator="lifetch",
    jobs=4,
)
print("LIFETCH_BUILD_PASS=", library)
print("LIFETCH_SHA256=", __import__("hashlib").sha256(library.read_bytes()).hexdigest())
PY
BUILD_RC=$?
echo "LIFETCH_BUILD_RC=$BUILD_RC"
~~~

重要边界：

- 只编译 KVIP 的 `v9_bridge`，包含 `parallel_terminal_kernel`。
- 不执行 KVAF 的 `build.sh`，不更新、不 checkout、不修改 KVAF 源码，不重编译 KVAF Kernel。
- 构建缓存放在 pinned KVAF 的 `build-npu/lifetch`，这是 R13 运行器本身使用的 KVIP LIFetch 缓存位置；不会改变 KVAF Git revision。
- SoC 通过与 R13 运行器相同的 `acl.get_soc_name()` 获取，不手工猜测 `Ascend950DT_9582` 或 `Ascend950PR_9599`。
- 如果构建失败，先看该缓存目录下的 `build.log` 第一处编译错误，不重复构建。

### 第三步：只运行 R13 Stateful NPU 回归

在当前已经部署 pinned KVAF 54b5fd0 的环境中，启动原有服务，不改变服务版本：

~~~bash
set +e
set +u
set +o pipefail

WT=/path/to/KVIP
KVAF_ROOT=/path/to/pinned-KVAF-54b5fd0
KVAF_SERVER=127.0.0.1:PORT
DEVICE=4
OUT=/tmp/lifetch-r13-stateful-20261208

source /usr/local/Ascend/cann-9.2.1/set_env.sh
source "$WT/scripts/env.sh"
export PYTHONPATH="$WT/python:$PYTHONPATH"

python3 -u "$WT/tests/operators/lifetch/test_lifetch.py" check \
  --operator lifetch \
  --transport urma \
  --device "$DEVICE" \
  --kvaf-root "$KVAF_ROOT" \
  --kvaf-server "$KVAF_SERVER" \
  --suite stateful \
  --cases stateful \
  --timeout-seconds 300 \
  --output "$OUT"

echo "R13_STATEFUL_RC=$?"
~~~

KVAF_SERVER 和 DEVICE 使用当前机器已经验证可用的服务地址及设备号，不要为本次回归切换 KVAF 版本或服务实现。

### 第四步：R13 PASS 判定

必须同时满足：

- Serial 四轮全部 PASS。
- Fused 四轮全部 PASS。
- 每轮 Final Reads / Request 依次为 2048、0、4096、2048。
- Prefetch Reads 全部为 0。
- Round 3 确认 A 被 B/C 驱逐。
- Round 4 确认 A 被重新补拉并恢复驻留。
- completion_failure.json 不存在有效失败记录。
- worker-result.json exit_code 为 0。

如果仍失败，只保留一次完整失败现场：stateful_results.json、stateful_coverage.json、completion_failure.json、worker-result.json 和完整日志。根据实际错误字段决定是否需要下一次源码修改；不得先重复编译。

## 8. 本阶段完成定义

| 项目 | 完成条件 |
|---|---|
| 阶段文档 | 已提交 main-nextgen |
| R13 源码修复 | 已提交 main-nextgen |
| 源码契约测试 | PASS |
| LIFetch 定向构建 | 一次构建成功 |
| R13 Stateful NPU | 四轮 Serial/Fused 全 PASS |
| KVAF | 始终保持 54b5fd0，不修改 |
| Prefetch 性能 | 另行验收，不因 R13 通过而自动宣告完成 |

**当前准确状态：R13 的源码根因已定位，修复已提交；源码契约测试已加入；A5 NPU Stateful 回归仍是唯一待确认门槛。**
