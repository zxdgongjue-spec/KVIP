# NextGen V4-C2.2：DevicePlan H2D 与阶段完成状态协议

- 日期：2026-11-30
- 仓库：`zxdgongjue-spec/KVIP`
- 分支：`experiment/nextgen-v4-c2.1-varlen-protocol`
- C2 基线：`bea4ec98876d564ae26f7f113b89b358a4d61d6f`
- 本阶段代码 SHA：`d6c8cefbd0e3c4e068eedaf4c3dd08ec9037ff06`
- 目标 SoC：`Ascend950DT_9582`
- CANN：9.2.1
- 状态：代码已提交；CANN 编译和 NPU 测试待执行

## 1. 本阶段目标

C2.1 已经通过目标机 CPU variable-K_b 回归和 CANN 9.2.1 unified build。C2.2 在该基线上继续补齐两个真实执行接口：

1. MTP Planner/DevicePlan Pack 到调用方持有的 NPU DevicePlan 缓冲区的 H2D staging。
2. Score、Local TopK、Global TopK 三个设备阶段的逐 lane 完成/错误状态发布。

本阶段仍不分配完整 LI Context、Mapping、Hits、Resolver Scratch，也不新增 Python `forward_p2c`。

## 2. Host DevicePlan Pack API

新增导出接口：

```cpp
uint32_t kvip_nextgen_device_plan_bytes();
int32_t kvip_nextgen_pack_device_plan(
    const uint32_t* key_lengths,
    const uint32_t* visible,
    uint32_t h_cap,
    uint32_t adaptive,
    void* output,
    uint32_t capacity,
    uint32_t* task_count);
```

契约：
- `key_lengths`：16 个请求的实际 K_b。
- `visible`：64 个 Query 的 exclusive visible ends。
- `h_cap`：Score Row 统一跨度/容量。
- `adaptive=0/1`：选择 Count 基线或 Adaptive Planner。
- `output`：调用方拥有的 Host DevicePlan image。
- `capacity >= 6688`。
- 返回 0 成功；-100 参数错误；-201/-202 Planner 错误；-301/-302/-303 Pack 错误。
- 不修改输入；Pack 失败不向输出写入部分 DevicePlan。

内部调用顺序：
`mtp_plan()` → `PackDevicePlan()` → 将 6688 Bytes 固定 ABI image 拷贝到 output。

## 3. DevicePlan H2D staging API

新增：

```cpp
uint32_t kvip_nextgen_stage_device_plan(
    const void* host_plan,
    void* device_plan,
    uint32_t capacity,
    void* stream);
```

行为：
- 只执行一次 `aclrtMemcpyAsync`，方向为 Host → Device。
- Host 和 Device 两个缓冲区都必须至少为 6688 Bytes；API 通过显式 capacity 参数拒绝过小缓冲区。
- 不分配内存、不构造 stage binding arrays、不执行 Kernel Launch、不做隐藏同步。
- Host image 必须保持存活且内容不变，直到对应 stream 消费完该 copy。
- 推荐使用 page-locked Host memory；测试使用 `torch.empty(6688, dtype=torch.uint8, pin_memory=True)`。
- 同一 stream 后续 Score/Local/Global Launch 会按 stream 顺序看到 DevicePlan 内容。

导出布局查询：
- `kvip_nextgen_device_plan_bytes()` = 6688
- `kvip_nextgen_stage_status_bytes()` = 4096
- `kvip_nextgen_score_binding_count()` = 16
- `kvip_nextgen_local_binding_count()` = 9
- `kvip_nextgen_global_binding_count()` = 10

## 4. DevicePlan 在设备端的字段地址

设备端 DevicePlan 地址记作 `P`：

| 字段 | Offset | Device pointer |
|---|---:|---|
| score_control[5] | 0 | P + 0 |
| local_control[4] | 32 | P + 32 |
| global_control[4] | 64 | P + 64 |
| queue_offsets[33] | 96 | P + 96 |
| tasks[256][4] | 256 | P + 256 |
| row_offsets[65] | 4352 | P + 4352 |
| row_ids[512] | 4640 | P + 4640 |

DevicePlan 不复制 Klen[16] 和 Visible[64]；这两者仍由调用方持有独立设备缓冲，并将地址传入各阶段 binding array。

Stage binding array 由调用方在设备端构造，当前 ABI 顺序：

### Score：16 个 uint64 pointer

0 Q；1 K；2 W；3 Qscale；4 Kscale；5 Qlen；6 Klen；7 PA table；8 dummy index；9 Logical Score；10 P+96 QueueOffsets；11 P+256 Tasks；12 P+0 Score Control；13 diagnostic status；14 Visible；15 completion status。

### Local：9 个 uint64 pointer

0 Logical Score；1 P+96 QueueOffsets；2 P+256 Tasks；3 P+32 Local Control；4 Candidate Scores；5 Candidate Indices；6 Klen；7 Visible；8 Local completion status。

### Global：10 个 uint64 pointer

0 Candidate Scores；1 Candidate Indices；2 P+256 Tasks；3 P+4352 RowOffsets；4 P+4640 RowIds；5 P+64 Global Control；6 Klen；7 Final Indices；8 Visible；9 Global completion status。

## 5. Stage Completion Status ABI

新增文件：
`csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h`

每个阶段独立分配 4096 Bytes：

`64 lanes × 16 uint32 words × 4 Bytes = 4096 Bytes`

每个 lane 使用 64-Byte 对齐记录：

| Word | 字段 | 写入方 | 含义 |
|---:|---|---|---|
| 0 | expected_epoch | Host | 本次 launch 的非零 epoch |
| 1 | published_epoch | Device | 完成发布标记，最后写入 |
| 2 | code | Device | 1=Complete，2=Empty，>=0x100=Error |
| 3 | tasks | Device | 本 lane 处理的任务数 |
| 4 | tiles | Device | 本 lane 有效处理 Tile 数 |
| 5 | error | Device | 具体错误编号，成功为 0 |
| 6–15 | reserved | 保留 | 必须保持为 0 |

发布顺序：
1. Host 为每个 lane 设置 expected_epoch，清零 published_epoch、code、tasks、tiles、error 和 reserved。
2. Kernel 写入 code/tasks/tiles/error。
3. 执行 DDR DataSyncBarrier。
4. Kernel 最后写入 published_epoch=expected_epoch。
5. 再执行 DDR DataSyncBarrier。

Host 只有在 `published_epoch == expected_epoch` 且 code 为 1 或 2、error 为 0 时才接受该 lane 完成。

epoch=0 会被设备端作为错误处理。每次新执行必须清零旧 published_epoch 并设置非零 expected_epoch；Graph Replay 要在每次重放前重置 status，或使用新的 epoch。否则旧成功记录可能被误认为本轮完成。

### 5.1 Score

- 原 diagnostic status[64][16] 保留原语义：仅当 control.trace=1 时写入。
- 新 completion status[64][16] 始终发布。
- 64 个 AIV lane 均有完成记录。
- ctrl/Task/Visible 校验失败发布 error；无有效 Tile 发布 Empty；正常执行发布 Complete。

### 5.2 Local TopK

- AIV lane 与 Score lane 一一对应。
- 空队列 lane 发布 Empty。
- 非空 lane 对所属 Query 的任务进行 Local TopK；Visible=0 时仍写 sentinel。
- 完成写回后发布 Complete/Empty。
- Task/Klen/Visible 非法时发布对应错误码。

### 5.3 Global TopK

- 64 个 AIV lane 对应 64 个 Query Row。
- Visible=0 写出全 -1 并发布 Empty。
- 单 shard 复制 Local 结果并发布 Complete。
- 多 shard 完成候选合并、输出写回后发布 Complete。
- RowOffsets/RowIds/Task/Klen/Visible 校验失败发布错误码。

## 6. 当前仍然没有的能力

Completion 已经设备端发布，但尚未形成完整的设备内依赖保护：

- Local Kernel 尚未消费 Score completion status。
- Global Kernel 尚未消费 Local completion status。
- Finalize Kernel 尚未消费 Global completion status。
- Host Launch Wrapper 不会自动同步或读取 completion status。
- `upstream_validated=1` 仍然是调用方的断言，不是 Wrapper 自动证明的结果。

因此，当前正确性路径必须：
1. Launch Score。
2. 同步并检查 64 个 Score completion 记录。
3. Launch Local。
4. 同步并检查 64 个 Local completion 记录。
5. Launch Global。
6. 同步并检查 64 个 Global completion 记录。
7. 全部通过后才能 Launch Finalize，并传入 `upstream_validated=1)。

后续优化阶段可以增加 device-side dependency guard，消除阶段间 Host 同步；本阶段不提前宣称已经做到。

## 7. 新增测试

### Host/DevicePlan staging

`tests/operators/lifetch/experiments/nextgen_v4_c2_staging_test.py`

覆盖：
- 查询 DevicePlan/status/binding ABI 大小。
- 调用统一 `libv9_bridge.so` 的 MTP Pack API。
- 校验三个 Control、QueueOffsets、Tasks、RowOffsets、RowIds。
- 对每个 Query Row 校验 shard 连续覆盖到所属 K_b。
- 调用 H2D staging API。
- 同步后逐字节比较 Host/Device DevicePlan image。

### Score/Local/Global completion

`tests/operators/lifetch/experiments/nextgen_v3b_topk_test.py`

新增 unified library 模式，直接加载同一 `libv9_bridge.so` 中的：
- `kvip_nextgen_score_queue`
- `kvip_nextgen_local_topk`
- `kvip_nextgen_global_topk`

每阶段检查 64 条 status 记录，并保留 eager exact TopK 与 Graph Replay exactness 检查。

### 一键 NPU 验证入口

`tests/operators/lifetch/experiments/run_nextgen_v4_c2_status_npu.sh`

依次执行 DevicePlan Pack/H2D 与 Score/Local/Global status NPU 测试。建议先 smoke，再跑 512K `v07`。

## 8. 当前提交与验证状态

本阶段代码已提交在 C2.1 独立分支；相对 C2 基线：
- Base：`bea4ec98876d564ae26f7f113b89b358a4d61d6f`
- Head：`8a2b126dd51858dfb169c092e3de8b22c656bfb2`
- ahead_by：41
- behind_by：0

注意：用户本轮提供的成功日志对应较早的 C2.1 SHA `42cac0803ce04e91d3c4a5cc5c21a9f96b594158`，不包含本报告中的 C2.2 修改。

截至本报告：
- C2.1 CPU variable-K_b / RuntimeShape 回归：已由用户日志证明 PASS。
- C2.1 CANN unified build：已由用户日志证明 PASS。
- C2.2 新增 ACL H2D API：尚未编译。
- C2.2 新增 Score/Local/Global status Kernel：尚未编译。
- C2.2 新增 Python NPU staging/status tests：尚未执行。
- 512K NPU Score/Local/Global 正确性：尚未验证。
- Full Finalize/Resolve/Fetch Forward：尚未接入。

## 9. 目标机执行顺序

先拉取最新 SHA `8a2b126dd51858dfb169c092e3de8b22c656bfb2`，然后：

1. 重新运行 `run_nextgen_v4_b4_device_plan.sh`。
2. 重新运行 `run_nextgen_v4_c2_unified_build.sh`，重点验证 `acl/acl_rt.h`、`aclrtMemcpyAsync` 和新增 Kernel status 编译。
3. 运行 `run_nextgen_v4_c2_status_npu.sh`，先 smoke，再 v07。
4. 保存完整 OUTPUT_DIR、库 SHA256、测试脚本 SHA256、status JSON 和日志。

只有第 2 步通过，才允许进入 NPU staging/status 验证；只有第 3 步全部通过，才允许开始 C2.3 Workspace/Context persistent allocation。
