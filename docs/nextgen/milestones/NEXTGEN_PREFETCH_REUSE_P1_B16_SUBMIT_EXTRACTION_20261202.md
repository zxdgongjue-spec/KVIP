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


## P0-1 audit repair: Finalize ownership-before-write

The Prefetch Finalize path now validates the descriptor, binding-array identity, Context ↔ StreamingWorkspace ownership, shape geometry, required QueryErrors/QueryBitmaps outputs, optional profiling output, and required Context metadata before clearing the per-query QueryError record. This closes the A/B cross-binding write window identified by the 2026-12-02 independent audit.

Candidate independently checks the same Finalize prerequisites. This is important because the Host wrapper queues Candidate after Finalize: if Finalize rejects an invocation before it can safely write an error record, Candidate must not accept a stale Finalize epoch left by an earlier invocation.

The Candidate A5 synthetic fixture now supplies aligned QueryBitmap and Context metadata owners so it continues to exercise the valid descriptor path.

Host source-contract tests verify that all ownership/output checks precede the first QueryError write and that the Global gate remains before `FinalizeExternalTopK`. Device A/B canary fault-injection remains required on A5; static CI is not evidence of device memory non-mutation.

### Required A5 canary case

- Context A and StreamingWorkspace B are individually valid and same-shape.
- Finalize bindings[14] and PrefetchArgs.context point to A.
- Finalize bindings[15] and PrefetchArgs.streaming_workspace point to B.
- StreamingWorkspace B.context points to B, not A.
- Fill A.locations and B.queryErrors / B.queryBitmaps with distinct canaries.
- Launch the Prefetch Finalize + Candidate wrapper.
- Expected: no change to A.locations, B.queryErrors, or B.queryBitmaps; Candidate must not report a Filtered request from an old Finalize epoch.


## P0-2 audit repair: explicit Score / Local / Global completion contract

Prefetch ABI is now version 2 (192 bytes). It carries independent Score and Local `StageLaneStatus[64]` pointers and byte sizes in addition to the existing Global status array. All three arrays must carry the same nonzero invocation epoch.

Before Finalize consumes any Global TopK row, it validates all 64 physical AIV-lane records from Score and Local: expected epoch, published epoch, Complete/Empty code, and zero error. A failed upstream lane causes a per-query `kFinalizeUpstreamStageIncomplete` record and skips classification. Candidate repeats the whole-stage gate so the standalone Candidate diagnostic entry cannot accept a synthetic or stale Finalize record when Score/Local are incomplete.

The A5 Candidate synthetic test now stages three independent status arrays and adds stale-Score and stale-Local cases. This verifies consumer-side rejection with synthetic records; it does not yet replace the next required true Score → Local → Global → Finalize → Candidate Eager integration test.

Host callers must pass the exact Score/Local completion buffers used by the current invocation and retain them until Finalize/Candidate finish. The status arrays must not be reused or have expected epochs rewritten while downstream consumers are in flight.

The Host workspace-layout test now pins the ABI v2 size and appended offsets; the Python device fixture pins the same 192-byte descriptor size. Candidate's descriptor gate requires both validation flags, not merely the legacy Global-only bit.

The Host contract suite now compiles the A5 Candidate runtime test source in-memory and pins its 192-byte ABI v2 descriptor and both stage-validation flags. This catches Python fixture drift without pretending to execute the A5-only runtime test.


## P0-2 A5 runtime fault-injection extension

The A5 runtime harness now prepares a valid NextGen RuntimeShape and, for stale-Score and stale-Local cases, invokes the actual `kvip_nextgen_finalize_and_build_prefetch_candidates` host wrapper rather than the Candidate-only entry. It uses synthetic StageStatus records (one producer lane has a stale published epoch), pre-fills `Context.locations` with a canary, and checks:

- Finalize writes `kFinalizeUpstreamStageIncomplete` into every affected QueryError row.
- Finalize does not publish the Finalize success epoch.
- Locations canaries remain unchanged, proving the classifier was skipped.
- Candidate request states fail with the upstream-stage error rather than emitting IDs.

This is a real A5 Finalize → Candidate execution with synthetic upstream status, not a real Score → Local → Global producer chain. The true Eager integration gate remains outstanding.

The A5 runner now syntax-checks its own shell script in Host CI. Its scope header explicitly distinguishes the synthetic upstream-gate fault-injection from a full real Score/Local/Global producer integration.


## P1-1 audit repair: visible-length ownership and Empty-row semantics

Prefetch ABI is now version 3 (descriptor remains 192 bytes). It carries the same per-query exclusive `visible_lengths[B][4]` buffer consumed by Global TopK. Finalize and Candidate require its pointer, exact byte size (256 bytes for B16/Q4), alignment and validation flag.

- Global `Empty` is accepted only when the corresponding visible end is zero.
- Global `Complete` is accepted only when visible is non-zero and within the request history.
- Finalize does not run `FinalizeExternalTopK` for a verified zero-visible row. It clears that query's Locations to -1 and its QueryBitmap to zero, then publishes the Finalize epoch.
- Candidate skips a verified Empty row even if stale non-padding TopK data remains in its buffer.
- For non-empty rows, every non-padding TopK token must be strictly less than the exclusive visible end. A token at the visible end fails that request.

The A5 Candidate runtime matrix now includes stale TopK in Empty row, Empty/Complete-visible mismatches, token-at-visible-end rejection and a valid short visible prefix. These tests are synthetic StageStatus/Candidate fixtures; the full real Score → Local → Global → Finalize chain remains the next integration gate.

The A5 runtime matrix additionally includes a real Finalize+Candidate all-Empty batch: stale TopK and Locations/QueryBitmap canaries are prefilled, all Global statuses are Empty with visible=0, and the test requires Finalize to clear Locations to `UINT32_MAX`, clear QueryBitmap to zero, publish the Finalize epoch, and let Candidate return zero IDs for every request.
