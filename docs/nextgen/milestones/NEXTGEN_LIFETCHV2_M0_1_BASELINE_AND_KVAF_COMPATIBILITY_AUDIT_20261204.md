# LIFetchV2 + NextGen Dynamic Planner — M0.1 Baseline & Compatibility Audit

- Date: 2026-12-04
- Repository: `zxdgongjue-spec/KVIP`
- Audit base: `4f2624d87b174312e00cb8306eb0a09da1f9ddeb`
- Working branch: `experiment/lifetchv2-nextgen-dynamic-integration`
- Scope: read-only baseline/source/API audit; no production kernel changes and no NPU runtime validation.

## 1. Decision and scope

The production development target is KVIP main / LIFetch V2. The previous NextGen Prefetch Service/Resolver integration path is frozen as a historical implementation and is not the production target for this branch.

Reusable assets from the previous work remain valid inputs:
- workload and MTP shape definitions;
- global-workload Planner concepts and Cost Model experiments;
- General candidate ranking, Oracle and Holdout64 validation;
- F18/F19 and mixed long/short test cases;
- profiling scripts, logs and previous audit documents.

Do not copy the old DevicePlan ABI, old Candidate/Service/Resolver chain, or old KVAF lease assumptions into V2 without a new compatibility review.

This milestone is an audit record, not a claim that V2 is production-ready.

## 2. KVIP baseline established

The previous local KVIP checkout at `/home/z00945955/Fuse/gitcode_proj/third_party/KVIP` was on an older experimental branch and contained uncommitted changes and test artifacts. It was not modified.

The remote integration branch was created from verified KVIP main and the milestone document was committed through the GitHub repository interface. **A local worktree was not successfully created on the A5 host.** The attempted path `/tmp/KVIP-lifetchv2-nextgen-main` was subsequently confirmed absent on the host; `/tmp` is not mounted into the container, so it must not be used as a host/container shared development path.

| Item | Value |
|---|---|
| Remote branch | `experiment/lifetchv2-nextgen-dynamic-integration` |
| Remote base HEAD | `4f2624d87b174312e00cb8306eb0a09da1f9ddeb` |
| Latest milestone commit before this correction | `7c1d9e5ebf41c97238876287ccba80315fd7d45f` |
| Local worktree | Not yet created |
| Planned shared worktree | `/home/z00945955/Fuse/lifetchv2-nextgen-dynamic-integration/KVIP` |

The shared `/home` mount is present in the container configuration. The first worktree-creation command intentionally stopped because a local branch with the target branch name already exists at a different SHA than the fetched remote branch. No worktree was created and no branch was moved. Preserve that local branch and the existing dirty KVIP checkout. Create the new worktree from the verified remote SHA using a distinct local branch name (for example `work/lifetchv2-nextgen-dynamic-integration-host-20261204`), then set its upstream to `origin/experiment/lifetchv2-nextgen-dynamic-integration}` and verify it is visible inside `dsa-dong`.

KVIP main has no `.gitmodules` file and no `third_party/KVAF` Gitlink at this commit. KVAF is an externally supplied build/source dependency selected by the test CLI's `--kvaf-root` (defaulting to `KVIP/third_party/KVAF`), not a pinned submodule in this tree. The actual KVAF SHA must therefore be recorded explicitly in each validation manifest.

## 3. V2 source inventory and execution model

Relevant files at the audited KVIP commit:

- `csrc/operators/lifetchv2/include/round_schedule.h`
- `csrc/operators/lifetchv2/include/score_bindings.h`
- `csrc/operators/lifetchv2/include/urma_abi.h`
- `csrc/operators/lifetchv2/op_kernel/score.cpp`
- `csrc/operators/lifetchv2/op_kernel/post_group.h`
- `csrc/operators/lifetchv2/op_kernel/lidu.h`
- `csrc/operators/lifetchv2/op_kernel/urma/post.h`
- `csrc/operators/lifetchv2/op_kernel/urma/completion.h`
- `csrc/operators/lifetchv2/op_host/launch.cpp`
- `python/kvip/runtime/build.py`
- `tests/operators/lifetch/support/v2_bench.py`
- `tests/operators/lifetch/support/workloads.py`
- `tests/operators/lifetch/README.md`

### 3.1 Native round and Score partitioning

Current native geometry and constraints visible in source:

- Maximum batch: 32.
- Queries per request: Q4.
- Index heads: 32.
- Score S2 tile: 128 tokens.
- Score cut alignment: 16 tiles = 2,048 tokens.
- TopK: 2,048.
- Host launch accepts History up to 524,288 tokens, aligned to 128.
- `batchPerRound` controls the number of request rows in a round.
- `postAivs` must be at least 4, divisible by 4, and less than twice the cube-core count.

`MakeRoundSchedule()` reserves `postAivs / 2` AICs for Post service after the first round:
- base Score AIC count = `cubeCores - postAivs / 2`;
- round 0 can use all cube cores;
- subsequent rounds use the base Score AIC count while the reserved AIV lanes run Post.

Within each round, `OrderScoreRows()` stably sorts rows by `ceil(min(keyLength, history) / 128)`, builds a cumulative S2-tile coordinate, and `ScoreBoundary()` partitions that coordinate across Score AICs. Cuts are snapped to 16 S2 tiles with a rotating alignment bias. Therefore V2 already has round-local global S2-tile balancing; a new Planner must improve this behavior rather than duplicate it.

### 3.2 Actual-Q and per-query visibility

The QLI Score kernel receives `queryLengths` and `keyLengths`. Its `GetS1S2ActualSeqLen()` derives the active S1/query count and S2/key length for each row. `ScoreRange(row, begin, end)` partitions the S2 range for that row.

The V2 Post path separately computes per-query visibility:
`visible = q < queryLengths[row] ? min(keyLength, queryEnds[row, q]) : 0`,
then uses this value for TopK selection.

The current Score row-order/partition estimate is based on key length (S2 tiles), not an explicit active-Q weighted work estimate. `score.cpp` also constructs QLI tiling with `sparseMode = 0`; per-query `queryEnds` are consumed by Post TopK but are not passed into QLI `Init()`. The current Score work is therefore driven by active S1/query count and the row's physical S2 length, while query-specific visibility clips the later TopK selection. This is a concrete Planner investigation point: measure whether rows with different active Q counts have systematically different Score time, and whether a first-order estimate such as
`work[row] ~= ceil(keyLength[row] / 128) * activeQueryCount[row]`
predicts Score time better than S2 tiles alone. This is a candidate model, not yet a validated cost formula. Query-end-aware Score pruning would be a separate kernel change and must not be assumed to exist in the current V2 path.

### 3.3 Post, LIDU, WQE and CQ ownership

V2 is a fused MIX AIC/AIV kernel, not a Python call to ordinary KVAF BatchGet.

The KVIP kernel:
1. waits for the Score AIV shards needed by a request/Q;
2. runs per-query TopK;
3. deduplicates misses and allocates row-wide LRU destinations;
4. validates all four Q lanes before submission;
5. builds and submits WQEs directly to the Jetty SQ;
6. drains CQEs and advances the CQ consumer;
7. publishes per-row status only after completion processing.

The device implementation lives in KVIP `post_group.h`, `urma/post.h`, and `urma/completion.h`. The queue is marked poisoned after transport/CQ failure. KVIP therefore owns the device-side WQE/CQ execution in this V2 implementation; KVAF supplies the leased transport resources and ABI contract.

## 4. Production integration gap

At this KVIP main commit:

- there is no `python/kvip/operators/lifetchv2/` package;
- V2 is built through `python/kvip/runtime/build.py` and exercised through `tests/operators/lifetch/support/v2_bench.py`;
- `python/kvip/adapters/vllm/binding.py` still imports the V1 `LIFetchBinding`, `LIFetchForward`, `KvafGetLease` and `KvafQueueView` path.
- The V1 `KvafGetLease` implementation in `python/kvip/adapters/kvaf.py` explicitly requires `runtime.get_graph_urma_resources()` and consumes its raw device Entity/Queue references. This means the current KVAF main API mismatch also affects the existing V1 URMA fused adapter, not only the V2 benchmark.

Consequently, V2 source/benchmark presence does not establish vLLM production integration. A separate V2 binding, lifecycle, graph-capture and adapter migration remains required.

## 5. KVIP main / KVAF main compatibility findings

KVAF main inspected at:
`c44b0d15f79114f8f7f7855f28d78836b9fbda87`.

### 5.1 Positive ABI-layout finding

The KVIP V2 local device-side ABI and KVAF main Direct URMA ABI have matching declared layouts:

| Structure / field | KVIP V2 | KVAF main |
|---|---:|---:|
| URMA Entity size | 192 B | 192 B |
| Queue State size | 64 B | 64 B |
| SQ VA offset | 56 B | 56 B |
| CQ VA offset | 104 B | 104 B |
| Registered Base offset | 136 B | 136 B |

This is a layout-level match only. It does not prove that the current KVAF public API can supply the device addresses, lease lifetime, or one-Jetty-per-Post-AIV resource contract required by V2.

### 5.2 Blocking API mismatch

The KVIP V2 benchmark currently:
- calls `runtime.get_graph_urma_resources(lease)`;
- expects `device_channel_entity` and `device_queue_state`;
- validates `worker_count` and `jettys_per_core`;
- copies the Entity records to Host to construct per-Jetty WQE templates.

KVAF main exposes `runtime.graph_resources()`, returning a `GetGraphResources` owner with `prepare()`, `capture()`, `leases` and `close()`. The inspected binding does not expose `get_graph_urma_resources()` or the raw Entity/Queue device pointers expected by the V2 benchmark.

KVIP `kvaf_build_paths()` also requires `kvaf_batch_get_device.h` under the selected KVAF source include directory. The inspected KVAF main tree does not contain this header; its Direct URMA ABI header is `access_operator/algorithms/get/direct/urma_aiv/include/batch_get_abi.h`.

Thus the audited KVIP V2 benchmark and KVAF main are not currently API-compatible, despite the matching Entity/Queue structure sizes and offsets. The same removed method is required by KVIP's V1 URMA fused adapter, so this is a repository-wide URMA fused-integration compatibility gap rather than a V2-only test issue.

### 5.3 Required architecture decision — do not patch either repository yet

Two viable directions require explicit evaluation:

**A. Preserve fused V2 device-side WQE/CQ.**
Define a supported, versioned KVAF Direct-URMA graph-lease resource view that exposes only the device Entity/Queue references and required worker/Jetty metadata under a lease. This is a narrow integration contract addition, not a transport implementation rewrite, but it does require a KVAF API change or an already-supported equivalent to be identified.

**B. Use only the current KVAF public BatchGet/graph APIs.**
Refactor KVIP V2 into descriptor production, KVAF Get submission/completion, and post-success mapping commit. This avoids exposing raw KVAF resources, but changes the fused execution and completion model and may add Host synchronization/launch overhead. It must be benchmarked before being selected.

Default policy: do not modify KVAF transport internals or attempt private Python/C++ object access. First determine whether KVAF maintainers provide a supported low-level graph-lease contract. If not, compare A and B explicitly before implementation. Do not revive the old NextGen Service/Resolver code as a shortcut.

## 6. A5 runtime environment finding — corrected by host/container cross-check

The A5 host `a5-20` reports eight Ascend950DT devices. NPU 0–4, 6 and 7 report Health=OK; NPU 5 reports Warning. The host has `/dev/davinci0..7`, `/dev/davinci_manager` and the Ascend Driver library directory.

The running Docker container `dsa-dong` is privileged and its inspected configuration maps `/dev/davinci0..7`, `/dev/davinci_manager`, `/dev/hisi_hdc`, `/dev/ummu`, `/dev/uburma`, and mounts `/usr/local/Ascend/driver` and `/home`.

A subsequent `docker exec dsa-dong` inspection confirmed:
- all eight `/dev/davinci*` nodes are visible inside the container;
- `/usr/local/Ascend/driver/lib64/driver` exists and contains `libascend_hal.so`, `libdrvdsmi_host.so`, and `libdsmi_network.so`;
- `npu-smi 25.6.rc3.1` runs inside the container and enumerates all eight Ascend950DT devices.

Therefore, the earlier missing-library / zero-device result is not the current observed container state. The earlier `hostname: command not found` is a missing utility in the minimal container and is not an NPU issue.

**Python/NPU runtime subsequently PASSed inside the same running container.** With CANN 9.2.1 sourced, `ASCEND_RT_VISIBLE_DEVICES=7`, and `TORCH_DEVICE_BACKEND_AUTOLOAD=0`, Python 3.12.13 reported Torch `2.10.0+cpu`, torch_npu `2.10.0.post7`, and exactly one visible NPU. A real NPU tensor operation returned `[2.0, 3.0, 4.0]`; the test printed `A5_RUNTIME_PASS` and `PYTHON_RUNTIME_RC=0`.

This establishes minimal A5 NPU runtime availability on the selected device. It does not yet establish KVIP V2 compilation, KVAF URMA resource compatibility, V2 kernel correctness, or Graph Replay readiness.

Do not reinstall CANN/torch_npu or restart the container. The next environment step is to create the local integration worktree under the shared `/home` mount.

## 7. Next milestones

### M0.2 — dependency/API compatibility closure
- record the exact KVAF source SHA, build cache, header hash and runtime binding version;
- compare the KVIP-required legacy graph-resource interface with KVAF main's current public interface;
- decide A or B in Section 5.3;
- do not change production Kernel code before this decision.

### M0.3 — restore A5 container access
- inspect host `npu-smi`, Driver library paths and device nodes outside Docker;
- inspect `docker inspect dsa-dong` for device and Driver library mounts;
- restore the existing container's supported device access without changing host packages unless the host-side checks prove that necessary.

### M1 — V2 native baseline
After M0.2 and M0.3:
- build the exact KVIP main worktree against a recorded CANN/SoC/KVAF dependency set;
- verify the loaded bridge path and SHA;
- run V2 correctness before performance;
- benchmark W/P independently and retain per-request Score, TopK, LIDU, WQE, CQ and commit timings.

### M2 — V2-aware Dynamic Planner
- retain V2's native ScoreRange and Post contracts initially;
- compare S2-only work estimate against active-Q-weighted estimate;
- use paired traces and measured per-row Score times to calibrate the Cost Model;
- validate offline candidate ranking before changing device scheduling;
- preserve native V2 as the zero-change fallback.

### M3 — Q4 dynamic split integration
Only after M2 demonstrates repeatable headroom:
- add a V2-native range plan; do not reuse the old DevicePlan ABI;
- ensure Score and Post consume the same producer/range plan;
- retain V2 TopK, LIDU and its selected KVAF transport contract;
- add boundary, MTP and failure-path tests before production binding.

### M4 — vLLM production binding
Add V2 Python binding and vLLM adapter integration only after the standalone V2 path, graph lifetime and KVAF resource contract are validated.

## 8. Repository documentation and validation policy

For every meaningful milestone, update a dated Markdown report under `docs/nextgen/milestones/`, including:
- exact KVIP/KVAF/CANN/Python/SoC identity;
- files changed and design decisions;
- commands and return codes;
- test cases and raw evidence paths;
- performance deltas with units and measurement boundary;
- unresolved risks and next acceptance criteria.

Commit milestone reports to the active integration branch. Do not claim NPU PASS from source inspection, compilation alone, or a container with no visible NPU.

All operator-provided shell commands for this workstream must avoid `set -Eeuo pipefail`. Prefer explicit prechecks, guarded commands, and printed return codes so one missing environment variable does not obscure later diagnostics.
