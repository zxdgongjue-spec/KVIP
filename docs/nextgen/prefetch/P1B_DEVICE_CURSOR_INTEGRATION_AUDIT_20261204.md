# LIFetchV2 Prefetch P1-B：Device Queue Cursor 集成审计

- 日期：2026-12-04
- 仓库：`zxdgongjue-spec/KVIP`
- 分支：`experiment/lifetchv2-prefetch-dualpath-p0`
- 审计基线：`main @ 4f2624d87b174312e00cb8306eb0a09da1f9ddeb`
- 本文档更新时分支 HEAD：`e9a1bb30547156866a5ec3ef536f41eea645579a`
- 状态：Queue Cursor 重构已进入分支；命名空间遮蔽问题已修复；尚待完整 Host 编译复测和 A5/CANN Device 编译、Native OFF 回归。

## 1. 当前分支状态

本次检查发现目标分支并非空分支，而是已经包含 P0 Contract 和 P1 Queue Ledger 工作：

- 相对 main：ahead 11 commits，behind 0。
- P0：新增 Prefetch ABI Contract、Contract Test、P0 文档。
- P1：新增 Queue Ledger Cursor、Host Model Test、P1 审计文档，并将 RunPost 的原有 SQ/CQ 局部变量抽取为 Cursor。

本次新增的三个修复提交：

| Commit | 内容 |
|---|---|
| `da519c924f161f66b824d731596c161faa0b2c20` | Queue Ledger 使用独立命名空间 |
| `9b7e8d2bb3949c3b9d183e0568c13136cc25aa01` | Post Group 显式限定 Cursor 类型 |
| `b9661c3fa322327e803232ba60d86adffa0458ed` | Host Model Test 同步新命名空间 |

这些提交没有修改 main，也没有修改 NextGen Planner 分支。

## 2. P1 Device Cursor 实际改动

### 2.1 变更文件

- 新增：`csrc/operators/lifetchv2/op_kernel/urma/queue_ledger.h`
- 修改：`csrc/operators/lifetchv2/op_kernel/post_group.h`
- 新增：`tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp`
- 新增：`docs/nextgen/prefetch/P1_URMA_QUEUE_LEDGER_AUDIT.md`

### 2.2 旧变量到 Cursor 的一一映射

| 原 RunPost 局部状态 | 新 Cursor 状态 |
|---|---|
| `nextHead` | `nextSq` |
| `retiredHead` | `retiredSq` |
| `completionHeads[2]` | `completionSqEnd[2]` |
| `pendingCompletions` | `pendingCount` |
| `oldestRequest` | `oldestPending` |
| `pendingCompletions == 2` | `ShouldStage()` |
| `nextHead - retiredHead` | `OutstandingSq()` |
| 更新最老完成边界并递增 oldest | `RetireOldest()` |
| 记录新 batch SQ end 并递增 pending | `CommitBatch()` |

该重构保留原来的两批在途行为：

1. 从 KVAF Queue 的 `sq_producer_index` 读取初始 SQ Head。
2. 初始化本次 Post Group 的局部 Cursor。
3. 最多允许两个已发布且等待 CQE 的 Batch。
4. 第三个 Batch 先写入 SQ，但不 Doorbell。
5. 先 Drain 最老 CQE。
6. 成功后 Retire 最老 Batch，再发布 staged WQE。
7. 最后 Drain 剩余 pending CQE。

**重要：**这只是将现有 Final Miss 的 SQ/CQ 在途窗口抽取为独立 Cursor；尚未提交任何 Prefetch WQE，也没有改变 Final Miss 的传输协议。

## 3. 本轮发现并修复的命名空间问题

### 3.1 根因

当前 include 链：

```text
score.cpp
  namespace {                         // 匿名命名空间
    #include "post_group.h"
      #include "urma/queue_ledger.h"
        namespace lifetchv2 { ... }   // 原写法
  }
```

由于 `post_group.h` 是在 `score.cpp` 的匿名命名空间内部包含的，Queue Ledger 头文件中再次定义 `namespace lifetchv2` 会形成匿名命名空间内部的同名嵌套命名空间，遮蔽文件全局的 `::lifetchv2`。

这会影响 `post_group.h` 对全局 `lifetchv2::ScoreTopK`、`ScoreBindings` 等类型的名称查找。

使用独立 C++ 示例已复现该名称遮蔽行为。

### 3.2 修复

将 Queue Ledger 类型移动到：

```cpp
namespace lifetchv2_queue_detail {
    struct QueueLedgerCursor {
        // ...
    };
}
```

Post Group 显式使用：

```cpp
lifetchv2_queue_detail::QueueLedgerCursor queueLedger{};
```

Host Model Test 同步使用相同命名空间。

这样不需要修改 `score.cpp`，避免与 NextGen 会话的 Score Producer 改动产生文件冲突。

### 3.3 命名空间回归测试

新增测试：

`tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp`

该测试在模拟的 `score.cpp` 匿名命名空间中 include `urma/queue_ledger.h`，并同时引用全局 `lifetchv2::ScoreBindings` / `lifetchv2::ScoreTopK` 与 `lifetchv2_queue_detail::QueueLedgerCursor`，防止未来再次引入同名命名空间遮蔽。

建议在仓库根目录执行：

```bash
c++ -std=c++17 -Wall -Wextra -Werror \
  -I csrc/operators/lifetchv2/op_kernel \
  tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp \
  -o /tmp/lifetchv2_queue_ledger_namespace_test

/tmp/lifetchv2_queue_ledger_namespace_test
```

本轮使用匹配的 Queue Ledger 定义和相同匿名命名空间 include 结构执行了独立 C++ 编译及运行，结果：`LIFETCHV2_QUEUE_LEDGER_NAMESPACE_PASS`。这验证了命名空间修复方向，但不等同于当前仓库的完整 Host Test 或 CANN Device 编译。

### 3.3 当前验证边界

- 已通过独立最小 C++ 示例确认原命名空间遮蔽问题。
- 已将修复提交到 Prefetch 独立分支。
- **尚未在当前目标工作树中重新执行完整 Host Contract / Queue Model 编译。**
- **尚未执行 CANN Device 编译。**

因此该修复属于源码层修复，不能标记为完整编译 PASS。

## 3.4 当前分支 Host Contract 的准确编译命令

`lifetchv2_prefetch_queue_ledger_model_test.cpp` 使用：

`#include "urma/queue_ledger.h"`

该头文件位于 `csrc/operators/lifetchv2/op_kernel/urma`，因此编译时必须同时加入 `include` 和 `op_kernel` 两个搜索路径。仅加入 `csrc/operators/lifetchv2/include` 不足以解析该头文件。

在仓库根目录执行：

```bash
set -euo pipefail

ROOT="$(git rev-parse --show-toplevel)"
OUT="$(mktemp -d /tmp/lifetchv2-prefetch-p1.XXXXXX)"
CXX="${CXX:-c++}"

echo "ROOT=$ROOT"
echo "BRANCH=$(git -C "$ROOT" branch --show-current)"
echo "HEAD=$(git -C "$ROOT" rev-parse HEAD)"
git -C "$ROOT" status --short

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_contract_test.cpp" \
  -o "$OUT/prefetch_contract"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/include" \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_prefetch_queue_ledger_model_test.cpp" \
  -o "$OUT/prefetch_queue_model"

"$CXX" -std=c++17 -Wall -Wextra -Werror \
  -I "$ROOT/csrc/operators/lifetchv2/op_kernel" \
  "$ROOT/tests/operators/lifetch/lifetchv2_queue_ledger_namespace_test.cpp" \
  -o "$OUT/queue_ledger_namespace"

"$OUT/prefetch_contract"
"$OUT/prefetch_queue_model"
"$OUT/queue_ledger_namespace"

echo "PREFETCH_P1_HOST_CONTRACT_ALL_PASS"
echo "OUTPUT_DIR=$OUT"
```

这三个测试分别验证 Legacy / URMA ABI、Queue Ledger Host Model 和匿名命名空间 include 回归。它们不能代替 CANN Device 编译或 A5 真机 Native OFF 回归。

## 4. P1 当前通过与未通过的边界

### 已完成的源码工作

- Queue Cursor 已从 `RunPost` 原局部变量中抽取。
- Final Miss 仍然调用原 `SubmitTerminalWqes()`。
- Completion 仍然调用原 `DrainQueue()`。
- Q0 仍然是当前 Post Group 的唯一 WQE 提交者。
- KVAF `UrmaQueueState` 仍然是跨 Invocation / Graph Replay 的 SQ/CQ 权威状态。
- Queue Cursor 不清零 KVAF SQ/CQ index。
- Host Model 包含混合 Prefetch / FinalMiss、one-CQE-per-batch、requestWindow=2、Final Fetch Reserve、SQ Ring Wrap、CQ Error 和非法队列几何场景。

### 尚未通过的验收

- [ ] 当前分支 Contract Test 重新编译通过。
- [ ] 当前分支 Queue Model Test 重新编译并运行通过。
- [ ] CANN Device 编译通过。
- [ ] A5 Native OFF / 原始 Final Miss 回归通过。
- [ ] Graph Replay 连续运行通过。
- [ ] SQ/CQ Error / Timeout 的真机恢复行为通过。

此前 P1 文档记录过 Host Model PASS；本次审计没有重新执行该编译，故此处不将历史记录冒充为本轮复测结果。

## 5. P1 Cursor 还不是完整 Prefetch Queue Ledger

当前 `QueueLedgerCursor` 只记录：

- 单调 SQ Head；
- 已 Retire SQ Head；
- 两个待完成 Batch 的 SQ End；
- pending 数量和最老 Batch 下标。

它**尚未记录**：

- Batch 的 `operation = Prefetch / FinalMiss`；
- Prefetch Epoch / Generation；
- 每个 Batch 对应的 Token 范围；
- 每个 Batch 对应的 Slot 范围；
- CQE 完成后应推进哪些 Prefetch Slot；
- CQ Error 时应失效哪些 Slot。

P0 的 `PrefetchQueueLedgerRecord` 已预留这些语义，但目前尚未接入 Device Queue Cursor。

因此，下一步增加 Prefetch 时，不能仅凭当前 Cursor 的 `RetireOldest()` 就提交 Mapping。必须在共享 Cursor 外围增加有序的 Batch Ledger，让一个 CQE 能准确回溯对应操作、Epoch 和 Slot 集合。

## 6. 与 NextGen 分支的接口风险

当前单独审计的 NextGen 集成分支：

`experiment/lifetchv2-nextgen-dynamic-integration`

其基线仍为 main 的 `4f2624d87b174312e00cb8306eb0a09da1f9ddeb`，该分支当前相对 main ahead 68 / behind 0。

该分支对 `ScoreBindings` 增加了 `scoreTrace`，结构大小由 main 的 224 bytes 变为 232 bytes；而本分支 P0 Contract Test 当前锁定 main Native ABI 的 224 bytes。

因此融合前必须明确：

1. 224-byte Native ABI 是否作为 Legacy 入口永久保留；
2. NextGen 的 `scoreTrace` 是否迁入扩展 ABI / 独立 sidecar；
3. Prefetch `PrefetchBindingsExt` 是否作为唯一的扩展入口；
4. NextGen Planner 的最终 WorkPlan 结构和 Progress 发布协议是什么。

目前 NextGen P1 文档说明 Q-weighted 调度仍处于 CPU Oracle / 诊断阶段，并非最终生产 WorkPlan ABI。Prefetch 分支不得自行假定该接口已经冻结，也不应直接修改 NextGen 的 `score_bindings.h` 或 `score.cpp`。

## 7. 下一步实施顺序

### P1 验收

1. 在目标机器同步本分支最新 HEAD。
2. 编译并运行 Contract Test。
3. 编译并运行 Queue Model Test。
4. 在 A5/CANN 环境编译 V2 Kernel。
5. 运行 Native OFF 合约与 Final Miss 回归。
6. 检查 Graph Replay 不重置 KVAF Queue Cursor。

### P2 Host-only Policy Engine

在 P1 Device 编译和 Native OFF 回归未通过前，不发送 Prefetch WQE。可并行开发不触碰生产路径的 Host-only Policy：

- Prefetch Budget 纯函数；
- Slot State Transition；
- Generation / Epoch 合法性；
- Batch Ledger 的 Host Model；
- Candidate Union / 去重 Oracle。

### P3 生产 Candidate 接入前置条件

当前 `ScoreTopK::Select()` 对外只返回最终 TopK；内部 16K Chunk 并不是已公开的增量 Candidate 接口。必须先设计和验证增量 Snapshot / Export，不能把内部 Chunk 直接视作可消费的 Prefetch 候选。

### P4 / P5

待 NextGen WorkPlan / Progress ABI 稳定后，再接入 NextGen；最终分别验证：

- Native + Prefetch OFF
- Native + Prefetch ON
- NextGen + Prefetch OFF
- NextGen + Prefetch ON

## 8. 最终状态

当前阶段可以准确表述为：

> P0 ABI Contract 已提交；P1 Queue Cursor 已从原 RunPost SQ/CQ 局部状态抽取，并修复了头文件匿名命名空间遮蔽问题。当前没有 Prefetch Device WQE、Candidate Engine、Host Launch Extension 或 Score Tile Progress 接入。完整 Host / CANN 编译和 A5 Native OFF 回归仍是 P1 Gate。

本阶段不修改 main，不融合 NextGen，不改变原有 LIFetchV2 Native 最终 Miss Fetch 功能。
