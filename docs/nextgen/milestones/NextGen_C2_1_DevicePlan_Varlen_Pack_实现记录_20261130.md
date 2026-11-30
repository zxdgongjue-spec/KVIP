# NextGen C2.1：DevicePlan variable-K_b Pack 实现记录

- 日期：2026-11-30
- 仓库：`zxdgongjue-spec/KVIP`
- 开发分支：`experiment/nextgen-v4-c2.1-varlen-protocol`
- 基线 SHA：`bea4ec98876d564ae26f7f113b89b358a4d61d6f`
- 当前代码 SHA：`2a85739dae8411ef4ba3489df7f1296d5183da4d`
- 目标 SoC：`Ascend950DT_9582`
- 本记录范围：Host DevicePlan Pack 的 variable-K_b 协议修复和 CPU 回归扩展
- 状态：代码已提交；CPU 回归尚待目标开发机执行；NPU 验证未开始

## 1. 本阶段完成内容

C2.1 第一项修复已提交到独立分支。未修改 C2 基线分支、默认 LI Forward、Score/Local/Global Kernel 算法或 DevicePlan ABI。

本次代码变化限定为：
1. `device_plan.h`：更新 H_cap/K_b/Visible 协议注释。
2. `device_plan.cpp`：将 DevicePlan Pack 从统一 K=H 校验改为逐请求 K_b 校验。
3. `nextgen_v4_b4_device_plan.cpp`：新增 variable-K_b、H_cap 大于请求长度、Q56 和空 Q2 group 的 CPU 合约测试。
4. `run_nextgen_v4_b4_device_plan.sh`：更新测试数量、PASS 标记和源文件 SHA256 manifest。

## 2. 代码协议变更

### 2.1 原协议

原 DevicePlan Pack 要求：
- 所有请求 `K_b == H`。
- 所有 Task 的 `end <= H/128`。
- 每个 Query Row 的连续 shard 覆盖终点必须为 `H/128`。
- Count/no-merge Task 的终点也必须为 `H/128`。

该协议与 MTP Planner 的逐请求 `K_b` 输出，以及 Score/Local/Global Kernel 已有的 Klen[16] 检查不一致。

### 2.2 新协议

当前 DevicePlan Pack 要求：
- 统一 H_cap：`8192 <= H_cap <= 524288`，并按 256 对齐。
- 每个请求：`2048 <= K_b <= H_cap`，并按 128 对齐。
- 每个 Query 的 Visible：0 表示 Padding；非零值必须至少为 2048 且不超过所属请求的 K_b。
- Task 的 `end <= K_b/128`。
- 每个 Query Row 的连续覆盖终点必须等于所属请求的 `K_b/128`。
- Count/no-merge Task 的完整终点也按所属请求的 `K_b/128` 校验。

DevicePlan 中的三个 Control 仍保存统一 H_cap；Queue、Task、Row Mapping 的字段布局和 ABI 不变。

### 2.3 ABI 保持

`DevicePlan`：
- align：32 Bytes
- size：6688 Bytes
- score_control：offset 0
- local_control：offset 32
- global_control：offset 64
- queue_offsets：offset 96
- tasks：offset 256
- row_offsets：offset 4352
- row_ids：offset 4640

本阶段没有新增字段、没有改变字段顺序、没有改变静态断言。

## 3. 新增 CPU 回归场景

新增 5 组真实 variable-K_b 输入，每组分别运行 Planner Count 和 Adaptive 两种模式：

| 场景 | K_b 分布 | H_cap | Query 结构 |
|---|---|---:|---|
| C21_varlen_4tier_q64 | 512K/256K/128K/64K 循环 | 512K | 64 有效 |
| C21_varlen_hcap512k_allshort_q64 | 256K/128K/64K/32K 循环 | 512K | 64 有效 |
| C21_varlen_4tier_q56_q3 | 512K/256K/128K/64K 循环 | 512K | 56 有效，部分 Q2 group 单 lane |
| C21_varlen_4tier_q56_q2 | 512K/256K/128K/64K 循环 | 512K | 56 有效，部分 Q2 group 全空 |
| C21_varlen_4tier_q60 | 512K/256K/128K/64K 循环 | 512K | 60 有效 |

新增拒绝用例覆盖：
- K_b 不按 128 对齐。
- K_b 大于 H_cap。
- Visible 大于所属 K_b。
- Task 终点大于所属请求物理长度。
- H_cap 不满足对齐。
- H_cap 小于请求 K_b。

每次 Pack 成功后仍验证：
- 输出 DevicePlan 可重复打包且逐字节一致。
- Control、Queue、Task、Row Mapping 与 Planner 输出一致。
- Task shard 无缝覆盖所属请求 K_b。
- 所有 Query Row 的 row_ids 映射正确。
- Pack 拒绝时目标 DevicePlan 不被部分写入。

## 4. Git 提交记录

| Commit | 内容 |
|---|---|
| `fd0570b9d6ef9d22d1bff7dfc1ed8e8cdb93f46a` | C2.1 源码审计报告 |
| `85b0439987e2075eaddb89a69a98b023e32205ae` | DevicePlan variable-K_b ABI 注释 |
| `278575d4603abbe472881cf0f8d5463a617f9cc8` | DevicePlan 按 K_b 校验 |
| `c03cda0b599f645da36fb2b5911fd778734d4515` | 新增 variable-K_b CPU 测试 |
| `a9cc446fdc473189087e3e524b7769be95994349` | 更新测试脚本门禁 |
| `543018d915105eb93b9f69f6aaef861038c41caa` | 加强越界拒绝用例 |
| `2a85739dae8411ef4ba3489df7f1296d5183da4d` | 完善源文件哈希清单与回归标记 |

基线与当前 SHA 的 GitHub Compare 结果：
- ahead_by：7
- behind_by：0
- 修改文件：4 个源/测试文件 + 1 份审计报告
- 未发现其他路径变化。

## 5. 验证状态

### 已确认
- GitHub 分支创建成功。
- 代码提交成功。
- 分支相对 C2 基线为纯前向提交。
- 修改范围与本阶段目标一致。
- 通过源码检查确认 DevicePlan Pack 的四处 H 约束已改为请求级 K_b 约束。

### 尚未验证
- 尚未在目标 A5 主机运行 `run_nextgen_v4_b4_device_plan.sh`。
- 尚无 CPU 编译 PASS 日志。
- 尚无 NPU Score/Local/Global 正确性日志。
- 尚无 512K Finalize 运行验证。
- 尚无生产 H2D staging 或 Forward 验证。

不得将 GitHub 提交成功等同于编译或运行成功。

## 6. 目标机执行命令

在用户的 KVIP 本地镜像中获取分支，并创建隔离 worktree：

```bash
set -Eeuo pipefail

KVIP=/tmp/KVIP-nextgen-v4-b4-plan-bf8665b3
BRANCH=experiment/nextgen-v4-c2.1-varlen-protocol
SHA=2a85739dae8411ef4ba3489df7f1296d5183da4d
WT=/tmp/KVIP-nextgen-v4-c21-varlen-2a85739

git -C "$KVIP" fetch origin \
  "refs/heads/$BRANCH:refs/remotes/origin/$BRANCH"

git -C "$KVIP" merge-base --is-ancestor \
  bea4ec98876d564ae26f7f113b89b358a4d61d6f "$SHA"

test "$(git -C "$KVIP" rev-parse "$SHA")" = "$SHA"

if [ -e "$WT" ]; then
  echo "ERROR: worktree path already exists: $WT"
  exit 2
fi

git -C "$KVIP" worktree add --detach "$WT" "$SHA"

test "$(git -C "$WT" rev-parse HEAD)" = "$SHA"
test -z "$(git -C "$WT" status --porcelain)"

bash "$WT/tests/operators/lifetch/experiments/run_nextgen_v4_b4_device_plan.sh"
```

测试完成后需要保存：
- `OUTPUT_DIR`
- `run.log`
- `source-sha256.txt`
- `evidence-sha256.txt`
- 完整终端退出码

## 7. 下一阶段

在 CPU contract test 通过后，进入 Finalize/RuntimeShape 的独立审计：
1. 确认 `FinalizeExternalTopK` 的 512K 地址分类边界。
2. 确认 `Context.mapping` 是否按 `batch * H_cap` 分配和寻址。
3. 确认 Finalizer topk-only Init 对 512K `history` 是否存在额外限制。
4. 设计 NextGen 专用 shape admission，不扩大旧 LI 默认路径的准入范围。
5. 再实现 H2D staging、persistent scratch 和 completion/error status。

本阶段只解决 Host DevicePlan Pack 的 variable-K_b 协议断点，不宣称已完成 512K 端到端能力。
