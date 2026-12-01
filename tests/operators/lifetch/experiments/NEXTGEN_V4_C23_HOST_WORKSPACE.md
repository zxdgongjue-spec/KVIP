# NextGen V4-C2.3 — Host Planner Persistent Workspace

## Status

- Base: `b936d55cb57bcf34574ccfcbe03a82c8c5e77cb7`
- Scope: Host MTP Planner + DevicePlan Pack scratch only
- Device kernels, Score/Local/Global ABI, DevicePlan layout, H2D ordering and planner cost model are unchanged.
- This change is an opt-in NextGen host implementation. It is not production Forward admission.

## Problem

The baseline GCC 12.3 `-O3 -fstack-usage` audit reported:

| Function | Static frame |
|---|---:|
| `mtp_plan()` | 109,344 B |
| `generate()` | 84,000 B |
| `base_plan()` | 560 B |
| `PackDevicePlan()` | 608 B |

The disassembly confirmed the nested `mtp_plan -> generate` call. The large frames were caused by arrays of full `Plan` values: candidate lists, the 12-entry `seen` set, effective-target plans, and temporary best plans.

## Design

### 1. Per-thread persistent PlannerWorkspace

A C++ `thread_local PlannerWorkspace` is reused by successive `mtp_plan` calls on the same host thread.

It owns:
- the seven-slot candidate list;
- the twelve-slot Plan scratch array;
- one reusable candidate Plan;
- effective-target feature and target arrays;
- the effective-target core order;
- the selected Choice metadata.

The twelve Plan scratch slots are deliberately reused: first for General-candidate deduplication, then for the effective-target candidates. These phases are sequential in `select_plan`, so their lifetimes do not overlap.

### 2. Remove Plan-by-value temporaries

- `Plan::reset()` clears only metadata and queue heads/tails; inactive task slots remain unread.
- `base_plan` and `split_plan` write into caller-provided Plan storage.
- `generate` writes into the workspace candidate scratch and appends candidates in the same order as before.
- The best General candidate is retained by index into `seen`, not by another full Plan copy.
- `effective` returns a reference into the workspace scratch array.
- `Choice` stores a pointer to the selected Plan plus scoring metadata, rather than copying a 5,916-byte Plan.

### 3. Per-thread persistent pack scratch

`kvip_nextgen_pack_device_plan` reuses a thread-local pair:
- `MtpPacked planned`;
- `nextgen::DevicePlan image`.

The DevicePlan packer still clears the complete image before writing it. The caller-owned output is copied only after both Planner and Pack succeed.

### 4. Concurrency and reentrancy

- Each host thread owns an independent PlannerWorkspace and pack workspace.
- No global mutable scratch and no mutex are introduced.
- Same-thread recursive entry is rejected explicitly: `mtp_plan` returns `-3`; `kvip_nextgen_pack_device_plan` returns `-101`.
- Normal sequential calls on a thread reuse the workspace.
- Workspace storage lives until the owning thread exits. A thread pool is preferred over repeatedly creating short-lived threads.

### 5. Introspection

The unified bridge exports:
- `kvip_nextgen_planner_workspace_bytes()`
- `kvip_nextgen_pack_workspace_bytes()`
- `kvip_nextgen_host_workspace_bytes()`

These report per-thread object sizes, excluding TLS/runtime bookkeeping. They are measurements from `sizeof`, not hard-coded estimates.

## Correctness invariants

The following must remain identical to baseline:
- candidate generation order and deduplication;
- effective-target order and 105% load envelope;
- cost model and tie-break tuples;
- selected label/mode/gate and predicted/base values;
- MtpPacked offsets, tasks, visible ends, row offsets, row IDs, features and loads;
- DevicePlan 6,688-byte ABI and all field offsets;
- same-stream asynchronous H2D contract.

No kernel source or kernel launch ordering is changed.

## Validation

Run `run_nextgen_v4_c23_host_workspace.sh BASELINE_WT CANDIDATE_WT OUT`.

It:
1. builds baseline and candidate MTP Planner shared objects with GCC `-O3 -ffp-contract=off -fstack-usage`;
2. compares all semantic MtpPacked fields for smoke, smoke_q2, v05, v07, v08, v09 and v10, both Count and Adaptive;
3. runs repeated concurrent calls across eight host threads and checks exact output isolation;
4. reports baseline/candidate GCC stack frames and gates candidate maximum static frame at 16 KiB.

Then rebuild the unified C2 bridge and run the existing C2.2.2 smoke/v07/v08/v09/v10 asynchronous NPU tests. The staging test additionally checks eight-thread DevicePlan pack isolation and workspace-size reporting.

## Acceptance

- Exact baseline/candidate Planner output for every listed case and mode.
- Exact equality under concurrent Planner calls.
- Exact equality for concurrent and sequential DevicePlan pack outputs.
- Candidate maximum static stack frame <= 16 KiB.
- C2.2.2 asynchronous same-stream chain remains PASS.
- No change to device-side kernel outputs or DevicePlan ABI.

A successful host differential test is not a substitute for the A5 CANN build and NPU replay gates.


## 2026-12-01 build incident and correction

The first C2.3-B candidate commit did not compile. The compiler found three incomplete
`Choice::p` pointer-migration edits in `select_plan()`:
- two early-gate branches still returned `out` from a `void` function;
- the Count+clip gate passed `out.p` rather than `*out.p` to `mf()`.

The corrective commit changes only those expressions. It does not alter Planner policy,
candidate ordering, cost coefficients, Plan contents, MtpPacked layout, or device code.

The first operator log also exposed a shell-wrapper issue: the parent shell piped strict
child scripts through `tee` without enabling `pipefail`, then continued after failed
`grep`/artifact checks. The child scripts themselves were strict; the parent pipeline
masked their exit status. All invocations must start with `set -Eeuo pipefail`.
The host runner now checks that both shared libraries, the differential JSON and both
GCC stack-usage files exist before emitting its PASS marker. The unified build marker is
renamed to `C2_3_UNIFIED_BUILD_PASS` and is emitted only after the library, symbols,
header isolation and dependency gates succeed.

This correction is not yet a validation pass. Re-run the Host differential and unified
build from the corrective commit before any NPU replay.
