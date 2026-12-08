# main-nextgen 阶段性研发总结与 R13 修复记录

> 日期：2026-12-08  
> 仓库：zxdgongjue-spec/KVIP  
> 集成分支：main-nextgen  
> 当前代码基线：ddf88ce9821dd76f0671994dd02abe02dd87d778  
> KVAF 固定基线：54b5fd0b4703ed849467f357cfaca9f499236798  
> 约束：只修改 KVIP；不修改 KVAF；保留原有 LIFetchV2 / QLI / Score / PostGroup / URMA / Prefetch 行为边界。

## 1. 阶段结论

本阶段已完成 NextGen 动态 Score 与 Prefetch R6 运行时集成、A5 构建/运行环境梳理。R13 Terminal Scratch 地址别名已完成源码修复，并于 2026-12-08 在 A5 设备完成 Stateful 最终回归：Serial/Fused 两条路径均为 2/2 完成、正确性 PASS，四轮状态流转符合预期。性能统计仍需单独分析，不因正确性通过而宣称性能收益。

当前必须区分三种状态：

| 项目 | 状态 | 说明 |
|---|---|---|
| 动态 Score / Prefetch 集成 | 已合入 main-nextgen | Prefetch 保持 opt-in，不代表性能验收完成 |
| R7 / R10 / R11 历史设备验证 | 已有 PASS 记录 | 不等价于 R13 通过 |
| R13 Terminal Scratch 布局修复 | <badge>已完成</badge> | Scratch 地址别名修复已提交；源码契约测试 2 passed；A5 NPU Stateful Serial/Fused 双路径通过 |

不再以反复编译作为排障方法。R13 已明确定位到 UB Scratch 地址重叠，KVIP 源码修复与契约测试已提交，且 A5 Stateful 设备回归已通过。本轮验证已经完成，不需要再次构建或重复运行 R13；后续转入结果归档与性能数据分析。

## 2. main-nextgen 已合入内容

| Commit | 内容 | 阶段意义 |
|---|---|---|
| a6fd1266 | NextGen Prefetch runtime、融合 reservation、Host contracts 与诊断接入 | Prefetch 保持 opt-in；性能资格、完整候选覆盖和边界/Stateful 回归仍需完成 |
| 03fde9ee | 合入 Weighted Dynamic Score 调度及 Prefetch R6 集成 | 保留 Prefetch R6 runtime/ABI |
| bf19d36d / 9d0a9122 | R10 Profile OFF、R11 Profile ON 单请求诊断用例 | 建立单请求设备侧验证入口 |
| 0250599f | OPP 路径导入追踪测试 | 排查自定义 OPP / Python Loader 路径 |
| 89f25772 | A5 LIDU 编译、部署与运行时验证指南 | 固化构建环境、产物归属及 Graph Debug 约束 |
| 892ef9e1 | 初始化 Terminal Pack Error 状态字 | 第一阶段修复；后续发现仅清零不足以解决地址别名 |
| 56ebb26e | Terminal counter/error metadata 移到不重叠的 Scratch 区域 | 修复 OutputSlots[392] 覆盖 error[0] 的根因 |
| a886d15f | 明确 PackUniqueLocal counter[8] 错误字布局约束 | 防止后续调用方再次传入重叠 Scratch 指针 |
| ddf88ce9 | 增加 Terminal Scratch 布局契约测试 | 覆盖 History=12K/16K/64K/128K 的偏移不重叠约束 |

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
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/kernel.cpp：PackUniqueLocal 调用、Scratch 布局和 packError 读取。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/parallel_post.h：PackUniqueLocal 错误位写入、error[0] 初始化及 counter[8] 布局契约。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/emit.h：Emit 错误位写入。
- tests/operators/lifetch/test_terminal_pack_error_status.py：源码契约回归。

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

- Producer：postScratch[scratchBase + 8]。
- Consumer：PackUniqueLocal 返回并经过 VF 完成同步后，读取 postScratch.GetValue(scratchBase + 8)。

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

0x188 不属于上述合法错误位的任何组合。设备回归后确认，不能仅凭该值判断为历史 UB 残留；R13 的 history=12288 时，bitmapWords=384，error 地址恰好落在 OutputSlots[392]，属于 Scratch 地址别名。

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

错误字由真正拥有并写入该 UB scratch 的设备任务负责初始化，不需要 Host 侧清理 Workspace。但初始化只解决旧值残留；如果 error 指针与 OutputSlots 区域别名，后续 OutputSlots 写入仍会覆盖它，因此必须同时修正 Scratch 布局。

### 5.3 第二阶段根因：Terminal Scratch 地址别名

R13 的固定 History=12288，因此：

```text
bitmapWords = history / 32 = 384
OutputSlots = postScratch[0..2047]
counter      = postScratch[bitmapWords] = postScratch[384]
error        = counter[8] = postScratch[392]
```

`PackUniqueLocal` 同时将 `outputSlots` 指向 `postScratch[0]`，并为全部 2048 个 TopK 位置写入 `outputSlots[i]`。因此：

**`error[0]` 与 `outputSlots[392]` 是同一个 UB 地址。**

thread 0 虽然先执行 `error[0]=0`，但后续 `outputSlots[392]` 会再次覆盖它。本次日志中的 `packError=392` 与这一地址别名完全吻合。相同问题还会覆盖 counter[0..14] 中位于 OutputSlots 范围内的字段，以及 masks / capacity 元数据，不能只修 error 一个字。

修复后的统一布局：

```cpp
uint32_t scratchBase =
    bitmapWords > terminal_runtime::kTop
        ? bitmapWords
        : terminal_runtime::kTop;
```

- OutputSlots 保持 `postScratch[0..2047]`。
- history bitmap 区域长度为 `bitmapWords`。
- counter 从 `postScratch[scratchBase]` 开始。
- error 使用 `postScratch[scratchBase + 8]`，即 counter[8]。
- masks、total、capacity probe 的所有读写统一使用 `scratchBase + offset`。
- 因此 metadata 区间从 `max(bitmapWords, 2048)` 开始，与 OutputSlots 和 bitmap 区间均不重叠。

R13 下 `scratchBase=2048`，error word 移至 2056；History=131072 时 `bitmapWords=4096`，scratchBase=4096。该修复不改变 TopK、Slot、WQE、CQ 或 KVAF ABI。

### 5.4 修复范围

当前修复只修改 KVIP：

- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/kernel.cpp：定义 scratchBase，并统一迁移 counter/error/masks/capacity 元数据偏移。
- csrc/operators/lightning_indexer_with_fetch/op_kernel/terminal/parallel_post.h：初始化 error[0]，并明确 counter[8] 的 Scratch 布局契约。
- tests/operators/lifetch/test_terminal_pack_error_status.py：源码契约回归。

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

改动：terminal/parallel_post.h 新增 3 行，在 PackUniqueLocal 的第一处 block rendezvous 前清零 error[0]。这是必要的初始化修复，但不是最终根因修复；后续设备回归证明 error 指针仍会被 OutputSlots 写入覆盖。

### 6.2 源码契约回归测试

新增：

tests/operators/lifetch/test_terminal_pack_error_status.py

该测试不需要 CANN、NPU 或重新编译，检查：

1. PackUniqueLocal 每次调用都会初始化错误字。
2. 初始化先于 block barrier、capacityProbe early return 和错误写入。
3. Emit 在初始化同步边界之后运行。
4. 错误位定义仍为 0x0B。
5. counter/error 元数据从 max(bitmapWords, 2048) 开始，不与 OutputSlots[0..2047] 或 history bitmap 重叠。
6. R13 History=12288 时 error word 为 scratchBase+8=2056，而不是 OutputSlots[392]。
7. Producer / Consumer 使用相同 scratch 偏移，packError 读取发生在 VF 完成同步之后。

执行：

~~~bash
python3 -m pytest -q tests/operators/lifetch/test_terminal_pack_error_status.py
~~~

这是源码结构回归，不替代 NPU 正确性验证。

### 6.3 Terminal Scratch 地址修复提交

- `56ebb26e`：修改 `terminal/kernel.cpp`，统一采用 `scratchBase=max(bitmapWords, terminal_runtime::kTop)`，将 counter、error、masks、total 和 capacity probe 元数据放到 OutputSlots 与 history bitmap 之后。
- `a886d15f`：在 `parallel_post.h` 明确 `counter[8]` 是 Pack error word，调用方不得让 counter 区域与 OutputSlots / bitmap 重叠。
- `ddf88ce9`：扩展 `test_terminal_pack_error_status.py`，检查源代码偏移和 History=12288、16384、65536、131072 的 Scratch 不重叠条件。

这三项均已提交 `main-nextgen`。A5 工作树执行源码契约测试结果为 `2 passed`；随后 R13 Stateful NPU 回归 Serial/Fused 均 PASS，详细证据见第 9 节。

## 7. R13 执行流程记录（已完成；本节命令仅作复现留档）

> 本节记录当时采用的验证步骤。R13 设备回归现已通过，不要再次执行构建或重复跑同一 Stateful 用例；最终结果以第 9 节为准。

### 第一步：源码契约测试

先运行第 6.2 节的 pytest。失败则停止，不进入设备构建。

### 第二步：只构建一次 LIFetch，不重建 KVAF / LIDU

R13 修改的是 KVIP 的 AscendC Terminal Kernel。当前 R13 测试运行器在 fused path 中调用：

`build_libraries(cache_dir=KVAF_ROOT/build-npu/lifetch, ...)`

因此，如果选择手工预构建，必须使用**同一个 cache_dir**，否则测试运行器会把它视为另一套缓存。不要使用 `WT/build/lifetch`。本轮推荐直接运行一次 Stateful 测试：`run_path` 自己会调用 `build_libraries`，源码 digest 已变化时会在该 cache_dir 下触发一次新构建；不要再额外单独构建一遍。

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
KVAF_SERVER=127.0.0.1:54735
DEVICE=4
OUT=/tmp/lifetch-r13-stateful-20261208-r2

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

**当前准确状态：R13 Terminal Scratch 地址别名已修复并提交 main-nextgen；源码契约测试 2 passed；A5 NPU Stateful Serial/Fused 双路径均通过，四轮 Final Reads 符合 2048 → 0 → 4096 → 2048。R13 正确性验收关闭。现有控制台性能分布显示 N=0，性能收益尚未得到有效统计，必须读取已有 JSON 样本后再作结论。**


## 9. R13 A5 Stateful 最终设备验收记录（2026-12-08）

### 9.1 验证基线与执行条件

| 项目 | 实际值 |
|---|---|
| KVIP 分支 | `main-nextgen` |
| 设备验证代码基线 | `57ca36f25effa66bde100679017ef68714ca4356` |
| SoC / NPU | A5 / 物理 NPU 4（进程内逻辑 device 0） |
| CANN | 9.2.1 |
| Python | 3.12.13 |
| KVAF | 固定 `54b5fd0b4703ed849467f357cfaca9f499236798` |
| KVAF Server | `127.0.0.1:54735` |
| Suite / Cases | `stateful / stateful` |
| Batch / History / Resident | 2 / 12288 / 4096 |
| Prefetch Tokens | 0 |
| 输出目录 | `/tmp/lifetch-r13-stateful-20261208-r2/20261208_141044_99940_360080` |

执行命令使用 `--operator lifetch --transport urma --device 4 --suite stateful --cases stateful --timeout-seconds 300`，KVAF 使用已固定版本和正在运行的服务。本轮没有修改 KVAF，也没有切换 KVAF ABI 或传输实现。

### 9.2 源码契约测试

执行：

```bash
python3 -m pytest -q tests/operators/lifetch/test_terminal_pack_error_status.py
```

结果：

```text
..                                                                       [100%]
2 passed in 0.02s
```

源码契约测试 PASS。该测试是源码布局和错误状态协议回归，不替代设备端测试；设备端结果见下节。

### 9.3 A5 Stateful 设备端结果

运行器最终结果：

```text
PASS: exit_code=0; elapsed=156.9s; stage=REPLAY fused: graph warmup and measurement
Completed: 2/2; correctness PASS: 2/2
R13_STATEFUL_RC=0
```

Serial 与 Fused 两条路径的四轮数据：

| Round | 场景 | Serial Final Reads / Request | Fused Final Reads / Request | Prefetch Reads / Request |
|---|---|---:|---:|---:|
| R1 | load_A | 2048 | 2048 | 0 |
| R2 | hit_A | 0 | 0 | 0 |
| R3 | evict_A_with_BC / fallback | 4096 | 4096 | 0 |
| R4 | reload_A | 2048 | 2048 | 0 |

以上数值是每个请求的读取数，Batch=2。Serial/Fused 每轮 `hot_valid=[4096,4096]`，两条路径的状态行为一致。R3 的 4096/request 证明 A 被 B+C 驱逐后发生回源；R4 的 2048/request 证明 A 能够重新补拉。R2 的 0/request 证明 A 驻留时命中，不发生重复读取。

证据来源：

- `worker.log`：Serial 四轮和 Fused 四轮状态日志。
- `worker-result.json`：`exit_code=0`。
- `checks.json`：记录 A load/hit、B+C eviction/fallback、A reload，且跨轮不重置状态。
- `stateful_results.json`、`stateful_coverage.json`：运行器结构化结果和覆盖记录。
- 本轮未发现 `completion_failure.json`。

### 9.4 验收结论与性能边界

**R13 Stateful 正确性验收通过，可以关闭。**

已确认：

1. Serial 和 Fused 均完成 2/2，正确性 PASS。
2. 四轮 Final Reads 符合 2048 → 0 → 4096 → 2048。
3. Prefetch Reads 每轮均为 0；本 fixture 的 Prefetch Tokens=0，因此本测试不验证 Prefetch WQE 吞吐或 Prefetch ON 性能。
4. R3 驱逐与 fallback、R4 reload 均按预期发生。
5. Worker 正常退出，`exit_code=0`。

**性能结论暂不通过/暂不判定。** 本轮控制台的 Invocation Distribution 中 Serial/Fused 的统计项均显示 `N=0`、avg/p50/p90/p99 为 `-`。尽管执行阶段到达 Fused Graph Warmup and Measurement 且整个 worker 成功退出，这些汇总字段仍不足以支持 Serial/Fused 的性能比较或 speedup 声明。必须直接读取本轮已生成的 `serial/samples.json`、`fused/samples.json`、两侧 `path_result.json` 和 `stateful_results.json`，确认是否存在有效计时样本及其统计口径。

不要为提取这些结果重新构建或重新运行 R13。若 JSON 中也没有有效计时样本，则将性能统计标记为缺失/待修复的测试观测问题，不得把 N=0 解释为 0 延迟或性能回退。

### 9.5 后续工作顺序

1. **R13 归档完成**：本节作为最终设备验收记录；不再重复 R13 构建和 Stateful 回归。
2. **性能数据只读分析**：解析本轮已有 JSON，确认样本数、单位、统计字段、Serial/Fused 对齐关系。若样本确实缺失，单独定位测试结果采集/汇总链路，不修改算子业务代码。
3. **转入 NextGen 联合验收**：在独立测试矩阵中验证动态分核 + Prefetch Admission + Post Group 一致性；先保证原始 LIFetchV2 路径不变，再进行同条件性能对比。
4. **KVAF 继续冻结**：固定 `54b5fd0`，本阶段不修改 KVAF 源码、SQ/CQ Host Model 或 ABI。
