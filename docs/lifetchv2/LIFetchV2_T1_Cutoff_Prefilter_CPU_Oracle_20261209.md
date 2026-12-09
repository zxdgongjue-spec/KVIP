# LIFetchV2 T1.2 — Cutoff Prefilter CPU Oracle

Date: 2026-12-09

## 1. Scope

This change starts the TopK Block Select optimization track, independently from PostGroup scheduling.

- Base branch: `main-nextgen`
- Base revision: `b95ba431f88dc2128ae4e95800a2a317e5ab23c9`
- Work branch: `experiment/main-nextgen-topk-cutoff-prefilter-20261209`
- Scope: CPU-only exact-index oracle for Adaptive Cutoff Prefilter.
- No AscendC kernel, Score scheduler, PostGroup, URMA, KVAF, or ABI changes are included.

The oracle is a gate before the first NPU implementation. It does not claim device correctness or device performance.

## 2. Source contract audited

The current implementation was inspected at the base revision:

| File | Relevant behavior |
|---|---|
| `csrc/operators/lifetchv2/op_kernel/score_topk.h` | `K=2048`, `Chunk=16384`, alignment 256; later input is History TopK followed by the current aligned Chunk; current fast skip is `ChunkMax < Cutoff`. |
| `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/arch35/vf/quant_lightning_indexer_topk.h` | Holds the history banks and invokes the 16-bit LI TopK selector and gather. |
| `csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/op_kernel/arch35/vf/common/vf_topk_16_gather.h` | Finds the kth score threshold, emits GT indices first and EQ indices second, preserving input order within each pass; later gathers map history indices or current-chunk indices. |

The score key is treated as unsigned `uint16_t`, matching the current selector input type.

## 3. Cutoff rule

Let the retained history be:

`H = (h_0, ..., h_{K-1})`

and let:

`c = min(score(h_i))`

The history therefore contains K elements whose scores are all greater than or equal to c.

For any current-chunk element x with `score(x) <= c`, x cannot displace an element of H from the top K. If its score equals c, the current selector's GT-then-EQ scan sees History before Current, so retained history ties are emitted first.

The candidate rule is therefore:

`candidate(x) iff score(x) > c`

The candidate list must preserve original current-chunk order. The compact selector input is:

`History[K] + Candidate[M] + zero padding to Align(M, 256)`

When M=0, the prefilter can keep the previous history. This also covers the existing `max == cutoff` case, where the original implementation does not take its strict-`<` fast skip but a full selection cannot change the retained history.

This rule is only accepted under the current GT/EQ ordering and History-before-Current input contract. Any change to either contract requires re-running the oracle and re-auditing the proof.

## 4. Oracle implementation

Files added:

- `tests/operators/lifetch/experiments/lifetchv2_cutoff_prefilter_oracle.cpp`
- `tests/operators/lifetch/experiments/run_lifetchv2_cutoff_prefilter_oracle.sh`

The oracle models:

1. Short-sequence direct output for `length <= K`.
2. First-block TopK selection.
3. Later-block Original selection over History plus the full aligned Chunk.
4. Prefilter selection over History plus stable compacted candidates.
5. Candidate Offset Map restoration to original token IDs.
6. Configurable full-selector fallback when candidate count exceeds a supplied limit.
7. Per-block history comparison, not only final-output comparison.

The CPU selector uses the same semantic contract as the device path: determine the Kth-largest unsigned score, scan all GT entries in input order, then scan EQ entries in input order, and retain the first K. It intentionally does not sort the returned indices by score.

## 5. Validation results

Local host validation:

- Compiler: `g++`
- Language: C++17
- Warnings: `-Wall -Wextra -Werror`
- Sanitizers: AddressSanitizer + UndefinedBehaviorSanitizer

| Test family | Cases | Result |
|---|---:|---|
| Boundary lengths and padding | 72 | PASS |
| Tie-heavy distributions and ordering | 30 | PASS |
| Random variable lengths | 160 | PASS |
| Explicit old-Cutoff equality boundary | 1 | PASS |
| Long variable lengths up to 1,048,576 | 15 | PASS |
| Four independently sized Query streams | 4 | PASS |
| Fallback limits | 6 | PASS |
| **Total** | **288** | **PASS** |

The explicit cutoff-boundary case verifies a history with 1,000 scores above the cutoff and 1,048 equal to it. The next block contains 100 scores above the old cutoff, many equal to it, and lower values. The prefilter candidate count is exactly 100; the intermediate and final Token ID vectors match the original path.

The sanitizer build and run also passed.

## 6. Candidate-volume model

For one 131,072-token sequence, K=2048 and Chunk=16384:

| Score distribution | Original selector input elements | Prefilter selector input elements | Reduction |
|---|---:|---:|---:|
| Full-range random | 145,408 | 36,864 | 74.65% |
| 16 discrete values | 145,408 | 19,456 | 86.62% |
| Constant zero | 145,408 | 16,384 | 88.73% |
| Descending | 34,816 | 20,480 | 41.18% |
| Ascending with uint16 wrap | 90,112 | 75,776 | 15.91% |

These are selector input-element counts, not cycles, latency, or end-to-end speedup. They exclude the cost of candidate counting, score compaction, offset compaction, remapping, and synchronization. NPU measurements are required to establish whether the reduced selection work exceeds this added overhead.

## 7. Known limitations

The CPU oracle does not validate:

- AscendC vector instruction availability or exact intrinsic semantics.
- AR special-purpose register state and `Squeeze/StoreUnAlign` behavior.
- In-place UB compaction safety under the real compiler.
- TBuf aliasing, UB capacity, and buffer lifetime.
- MTE2/V/MTE3 event ordering and Ping-Pong overlap.
- Actual device Index output or latency.

The oracle's candidate Offset Map is an abstract model of the intended remap. The device implementation must separately prove that compact selector indices are restored before the existing history/current Index mapping, with no change to the original Token ID domain.

## 8. T1 implementation decision

Proceed to T1.3 only after treating this CPU oracle as the semantic contract.

Recommended device path:

1. Preserve the existing selector as the fallback.
2. Add a separately switchable Prefilter path inside `ScoreTopK::Select`.
3. First block remains unchanged because no history cutoff exists.
4. Later blocks count and compact only `score > cutoff`.
5. M=0 keeps the previous TopK.
6. Candidate offsets remain stable in original Chunk order.
7. Restore compact indices before the existing gather mapping.
8. Do not modify Score dynamic partitioning, PostGroup scheduling, URMA, KVAF, or ABI.

Do not freeze a fallback threshold from the CPU element-count model. Determine the crossover using NPU stage timing.

## 9. Next steps

| Stage | Work | Acceptance |
|---|---|---|
| T1.3-A | Implement a minimal NPU candidate-count/compact prototype | Compile and device-run without changing the original path |
| T1.3-B | Add stable Offset Map and index remap | Exact Token ID equality against original selector |
| T1.3-C | Validate tail padding, tie boundaries, and multi-chunk history | Device correctness PASS |
| T1.3-D | Measure count, compact, select, remap, and total Select | Per-stage device timings |
| T1.4 | Add independent Q1-Q4 visible lengths and mixed-row tests | Variable-length correctness |
| T1.5 | Select adaptive fallback threshold | Repeatable NPU latency improvement |

**Current status: T1.2 CPU semantic oracle PASS. T1.3 device implementation has not started.**


## 10. T1.3 AscendC API audit — implementation path refined

A second source/API audit found that the candidate count does not require a separate reduction or a new count buffer.

The current `vf_topk_16_gather.h` already uses the required pattern in `FindIdxGTOutputVFImpl`:

- `ClearSpr<AR>()` before the loop;
- `Squeeze<..., GatherMaskMode::STORE_REG>` for stable masked compaction;
- `StoreUnAlign` after each `Squeeze`;
- `StoreUnAlignPost` at the end.

The Ascend C API documentation describes the following behavior:

1. `Squeeze(..., STORE_REG)` records the total valid output bytes in AR.
2. `GetSpr<SpecialPurposeReg::AR>()` reads that byte count outside the VF function.
3. `GetSpr` must be called after the VF work has completed; the documented example uses a `V_S` event wait.
4. `Squeeze` in `STORE_REG` mode and `StoreUnAlign` must alternate.
5. The documented `Squeeze`, `ClearSpr`, and `GetSpr` APIs list Ascend 950PR/950DT support.

API references:

- [Squeeze](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/compare_and_select/Squeeze.md)
- [GetSpr](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/special_register_access/GetSpr.md)
- [ClearSpr](https://www.hiascend.com/document/detail/en/CANNCommunityEdition/910/API/ascendcopapi/docs/en/api/SIMD-API/basic_api/reg_vector_compute/system_variable_access/ClearSpr.md)
- [Gather](https://asc.gitcode.com/api/SIMD-API/basic_api/reg_vector_compute/scatter_operations/Gather.html)

These are API references found for the 950PR/950DT family. They are not a substitute for compiling against the actual host-20 CANN 9.2.1 installation; that compile remains a mandatory gate.

### 10.1 Revised device dataflow

The first NPU prototype should use two stable compaction passes and the existing UB buffers:

**Pass A — compact candidate scores and obtain M**

- Input: current Chunk score buffer.
- Predicate: unsigned `score > cutoff`.
- Output: `merged[K ... K+M)`.
- Use `Squeeze<STORE_REG> + StoreUnAlign`.
- After `V_S` synchronization, read `GetSpr<AR>()`; for uint16 scores, `M = arBytes / sizeof(uint16_t)`.
- The original current Chunk remains intact, so a high-candidate fallback can still copy the full Chunk into `merged[K ...]`.

**Decision**

- M=0: keep the previous TopK history.
- M above the experimentally selected threshold: restore/copy the full current Chunk and call the original selector.
- Otherwise continue with compact selection.

**Pass B — compact original offsets**

- Re-scan the untouched current Chunk with the same `score > cutoff` predicate.
- Squeeze the original offsets in increasing order into `current[0 ... M)`.
- Read AR again after `V_S` and check that the offset byte count equals the score byte count.
- This reuses the current Chunk buffer as the Offset Map; it does not allocate another 32KB buffer.

**Exact selection and remap**

- Set `alignedM = Align(M, 256)`.
- Zero-pad the compact score tail through `alignedM`.
- Run the existing Radix selector over `History[K] + Candidate[alignedM]`.
- Before the existing `LiTopKGatherVF` history/current mapping, remap each selected compact candidate index `K+j` to `K+OffsetMap[j]`.
- Keep history indices `[0,K)` unchanged.
- The existing `LiTopKGatherVF` then applies its existing per-chunk base offset and history-bank mapping.

The documented UB-source `Gather` API supports b16 source/destination data with uint16 indices on Ascend 950PR/950DT. The exact overload and mask form must still be compile-checked in CANN 9.2.1.

### 10.2 Why this avoids a new count buffer

AR is the count accumulator supplied by the existing Squeeze/StoreUnAlign mechanism. The first pass both emits candidate scores and obtains M. The second pass emits the Offset Map. No extra count TBuf is needed.

The proposed buffer ownership is:

| Buffer | T1.3 use |
|---|---|
| `current` staging buffer | Input scores, then compact Offset Map after Pass A |
| `merged[K ...]` | Compact candidate scores; full Chunk restored only for fallback |
| `merged[0 ... K)` | Existing History scores |
| AR special register | Compacted byte count, read outside VF |
| `indices_` / `scores_` / `scratch_` | Existing TopK ownership; no planned size change |

### 10.3 T1.3 device risks still open

- **CANN 9.2.1 API compile:** the official API pages found are for the 9.1 documentation set; host-20 must compile the exact overloads against its installed 9.2.1 headers.
- **In-place Offset Map:** writing offsets back into the current Chunk is expected to be safe because the compacted destination never advances beyond the number of source elements already consumed. This is a design argument, not yet a device proof. Test candidate densities 0%, sparse, mixed, and 100%, including the 16K full-block boundary.
- **AR state:** each compaction VF call must clear AR independently. The second pass must verify `offsetBytes == scoreBytes`.
- **Synchronization:** call `GetSpr` only after the VF result is visible to the scalar pipeline using the required `V_S` event.
- **Index remap:** test history-only, candidate-only, and mixed selected indices; verify every mapped index is in `[0, K+M)` before the existing gather.
- **Fallback:** no threshold is frozen. It must be selected from NPU timing, not CPU candidate-volume counts.

## 11. Updated status

- T1.2 CPU exact-index oracle: **PASS**, 288 cases, including sanitizer run.
- T1.3 AscendC API/design audit: **DESIGNED**, no device source changed.
- T1.3 CANN 9.2.1 compile: **PENDING host-20**.
- T1.3 NPU exact-index test: **PENDING host-20**.
- T1.4 independent Q1-Q4 visible lengths: **NOT STARTED**.


## 12. T1.3 experimental AscendC patch — implementation snapshot

The first device-side prototype has now been authored on the same isolated branch. It is **not yet compiled or device-validated**.

Modified kernel files:

- `csrc/operators/lifetchv2/op_kernel/score_topk.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/quant_lightning_indexer/op_kernel/arch35/vf/quant_lightning_indexer_topk.h`
- `csrc/operators/lifetchv2/op_kernel/score/attention/lightning_indexer/op_kernel/arch35/vf/common/vf_topk_16_gather.h`

### 12.1 Device dataflow

For each later Chunk:

1. Stable-compact `score > cutoff` values from `current` into `merge_[K...]`.
2. Wait for `V_S`, then read `GetSpr<AR>()`; AR is interpreted as bytes and divided by `sizeof(uint16_t)`.
3. If M=0, call the existing `KeepPrevious` path. This also handles the old-cutoff equality case.
4. Compute `alignedM = Align(M, 256)`.
5. If `alignedM >= alignedChunk`, or `alignedM + M > Chunk`, retain the original full-Chunk selector path.
6. Otherwise stable-compact original Chunk-local offsets into `merge_[K + alignedM ...]`.
7. Verify offset AR bytes exactly equal score AR bytes. A mismatch falls back to the original path; the source Chunk remains intact.
8. Zero-pad compact scores to `alignedM`, then run the existing Radix TopK over `History[K] + Candidate[alignedM]`.
9. Remap selected compact indices through the offset map before the existing `LiTopKGatherVF` history/current global-index conversion.

The offset map is stored in the unused tail of the existing `merge_` TBuf. The capacity condition is:

`alignedM + M <= kChunk`

No new TBuf, ABI field, Score scheduling, PostGroup, Prefetch, URMA, or KVAF change is introduced.

### 12.2 Fallback and switch

The experimental branch defaults to enabling the prefilter through:

`LIFETCHV2_ENABLE_TOPK_CUTOFF_PREFILTER=1`

Compile with `-DLIFETCHV2_ENABLE_TOPK_CUTOFF_PREFILTER=0` to compile the original ChunkMax + full-Chunk path instead.

The current fallback is capacity/crossover-neutral: it falls back when compaction does not reduce the aligned selector input or when the existing merge buffer cannot hold both compact scores and offsets. A more aggressive candidate-count threshold is deliberately deferred until NPU stage timings are available.

### 12.3 Timing interpretation

The existing timing layout is preserved:

- TopK selector time remains in the existing selector slot.
- Index remap is included in the existing merge/gather slot.
- Candidate score compaction and offset compaction are not yet separately exposed.

A later measurement patch must add stage counters without changing the existing end-to-end timing window or the original selector timing semantics.

### 12.4 Validation status

| Gate | Status |
|---|---|
| CPU exact-index oracle on host-20 | PASS, 288 cases |
| Source/API design review | PASS with CANN 9.1 official API references for 950DT |
| CANN 9.2.1 compile of modified kernel | PENDING |
| NPU exact Token ID comparison | PENDING |
| NPU tie / tail / dense fallback tests | PENDING |
| Per-stage latency and end-to-end speedup | PENDING |

The official AscendC API reference documents `Squeeze<STORE_REG>` plus `StoreUnAlign` as a stable compact-store sequence and requires those operations to alternate. It documents AR as the valid-byte count and `GetSpr<AR>()` as an AICore-side read after a `V_S` event wait. These pages identify Ascend 950PR/950DT as supported, but host-20 CANN 9.2.1 compilation remains the authoritative compatibility gate.


## 13. T1.3 post-compile memory-ordering audit

After the first successful CANN 9.2.1 compile, a source-level consumer audit identified an additional UB visibility requirement:

- Candidate-score compaction writes UB through `StoreUnAlignPost`; the existing Radix selector subsequently reads that range on the vector pipe.
- Offset compaction writes UB through `StoreUnAlignPost`; the index-remap VF subsequently reads that range on the vector pipe.

The existing TopK implementation already uses `Reg::LocalMemBar<VEC_STORE, VEC_LOAD>()` between vector-store and vector-load phases (for example, after `StoreUnAlignPost` in the histogram/index helper). The two new compaction helpers now use the same local-memory barrier after `StoreUnAlignPost`.

This is a correctness fix, not a performance optimization. It adds no TBuf and does not change the selector algorithm. The successful build at revision `9cde611bf05a` predates this barrier fix and therefore does **not** validate the latest source.

Latest source commit: `2a2632a3ca88fb9fa44dfbd44068882122a14655`.

Required next gates:

1. Re-run the LIFetchV2-only CANN 9.2.1 build against the latest commit.
2. Run one minimal NPU correctness case with Prefetch disabled.
3. Run a small multi-Chunk variable-length case to exercise both compaction and remap.
4. Run tie-heavy and dense-candidate cases; verify valid IDs, no duplicates, TopK score multiset, and exact old/new Token ID behavior where tie order is observable.
5. Only after correctness passes, measure compaction, selector, remap, and end-to-end Select cost.

The existing V2 test currently checks valid IDs, uniqueness, and TopK score multisets; it explicitly permits any token at a tied cutoff. Therefore it is not, by itself, an exact old/new tie-order equivalence test. The CPU oracle remains the exact-order semantic model, and a device-side old/new ID comparison is still required for tie-heavy inputs.
