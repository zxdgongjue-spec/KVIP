# NextGen Prefetch P1：复用 B16 Batched Submit 尾部

日期：2026-12-02

## 基线

- Repository: `zxdgongjue-spec/KVIP`
- Parent: `ce5611172ca69b3c34d7f3608a437b508789ec1b`
- Branch: `experiment/nextgen-v4-prefetch-reuse-p1`
- Hardware target: Ascend A5 / Ascend950DT_9582
- Toolchain target: CANN 9.2.1 / torch_npu 2.10.0.post7

## 本次提交范围

本次只做 B16 `rt_batchedRows` 传输尾部公共化，不启用 NextGen 非零 Prefetch。

1. `BatchBuild` 增加显式 `jobsBase` 和 `jobsStride`。
2. 新增 `SubmitBatchedJobs<BuildSimt, captureIo>`，搬移现有 B16 的 BatchBuild、FinalBuild、SQ Ring、Queue Producer 和 Doorbell 顺序。
3. 旧 `FastService` 仍传入 `ctx->locations` 和 stride `8192`，候选扫描、Row 更新和非 batched 路径不变。
4. 新 helper 可在后续 NextGen Adapter 中接收独立 CandidateIds 缓冲区（每请求 stride 2048），不覆盖 Finalize 的 `ctx->locations`。

## 明确未包含

- 不新增 NextGen Submit Kernel。
- 不修改 CQ 消费者、CompletePrefetch、DrainCq 或 Residency Publish。
- 不修改 Resolve Compact/Dense。
- 不修改 Finalize 归属校验或 Global/Local/Score gate。
- 不修改增量 TopK、Bitmap、服务调度。
- 不开放 `prefetch_limit != 0` 的生产入口。

## 验证

- 源码级检查：检查 BatchBuild 的外部 jobs 契约、helper 中原 WQE/SQ/Queue/Doorbell 顺序，以及旧 FastService 输入和非 batched 路径保留。
- GitHub Actions：运行本次 source-contract test 和既有 Workspace ABI / Candidate Oracle / cache visibility Host 测试。
- 基线 A5 C2.1 Unified Build 在提交前已有成功证据（基线 `ce5611172ca69b3c34d7f3608a437b508789ec1b`）；这不代表本次修改后的 CANN 编译通过。
- 本次修改后的 CANN 9.2.1 编译、旧 LI B16 Eager 对照、SQ wrap 和 Row/Queue/WQE trace parity 必须在 A5 上重跑，完成前不标记设备 PASS。

## 下一阶段门槛

只有本次 helper 在 A5 编译通过，且旧 LI B16 的 Row、SQ Producer、Doorbell、CQ completion trace 与基线一致，才进入 NextGen Submit Adapter。随后再单独处理 Finalize 归属校验、上游成功门控、Candidate visible 边界和 Resolve 消费语义。


## 实际 Host CI 结果（2026-12-02）

- Commit: `052e87b97a4cd2426306e60985821fae85c20299`
- Workflow run: [46802202107](https://github.com/zxdgongjue-spec/KVIP/actions/runs/46802202107)
- Result: `success`
- P1 source-contract checks: 9/9 PASS
- Existing Workspace Layout / Candidate Oracle / Epoch Gate / Cache Visibility Host suite: PASS
- This is Host/static evidence only. The modified `prefetch.h` has not yet been CANN-compiled or A5-executed.

## C2.1 build provenance hardening

The unified C2.1 build runner now executes the P1 source-contract test and includes both `op_kernel/prefetch.h` and the contract test in `source-sha256.txt`. This closes the previous evidence gap where the modified Prefetch core header was compiled through the include graph but omitted from the source hash manifest. The CI also runs `git diff --check` and `bash -n` on the C2.1 runner.
