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
