# LIFetchV2 Prefetch Q-parallel Candidate Scan — P1

## 1. Scope and status

- Development branch: `experiment/main-nextgen-prefetch-qparallel-scan-p1-20261208`
- Base revision: `9f434335a767168743d93409b5fb79a48652ae1d`
- Scope: parallelize only Prefetch Candidate Build classification across the four existing Post Q lanes.
- Out of scope: KVAF changes, URMA WQE/CQ protocol changes, slot reservation policy changes, mapping commit changes, ScoreProgress, and AIC scheduling changes.

**Implementation status:** source integration is committed on this branch. Device compilation and NPU correctness/performance validation have not yet been run. The serial path remains the default and is retained as the fallback.

## 2. Execution model

The old path performs the complete rank-major candidate scan on Q0:

1. Wait until all four TopK vectors are ready.
2. Q0 traverses `(rank, Query)` in rank-major order.
3. Q0 validates token IDs, resident mappings and pending reservations.
4. Q0 deduplicates cold tokens and writes the candidate list.
5. Q0 enters the existing budget, reservation, WQE/CQ and completion flow.

The P1 Q-parallel path separates classification from globally ordered mutation:

1. Q0 computes the safe scan allowance using the existing Prefetch budget policy.
2. Q0 publishes the plan to Q1–Q3.
3. Q0–Q3 independently classify their own Query slice for one bounded rank window.
4. All four lanes publish the classification-ready stage.
5. Q0 merges the four slices in the original `(rank, Query)` order. Only Q0 mutates the dedup bitmap, counters and candidate list.
6. All four lanes acknowledge the merge stage. They continue to the next window unless Q0 published the scan cutoff.
7. Q0 invokes the existing Prefetch transport path with the resulting candidate list.

This design parallelizes read-only token/map/pending classification without changing first-occurrence ordering or allowing multiple lanes to race on global dedup state.

## 3. Bounded scratch layout

Version 2 of `PrefetchBindingsExt` reuses the final 64-bit field at byte offset 120 as `candidateClassScratch`. The struct remains 128 bytes and `ScoreBindings` is unchanged.

Each request row owns 2,064 32-bit words (8,256 bytes):

| Region | Words | Meaning |
|---|---:|---|
| Header | 16 | scan limit, window count, max valid rank, plan status, stop flag and budget ticks |
| Q0 records | 512 | 256 records × {token, class} |
| Q1 records | 512 | 256 records × {token, class} |
| Q2 records | 512 | 256 records × {token, class} |
| Q3 records | 512 | 256 records × {token, class} |

The row stride is 64-byte aligned. Each Q lane writes only its own slice. The scratch tensor is allocated before graph capture and retained in the benchmark resource dictionary so its address remains stable across replay.

ABI compatibility:

- Version 1: `candidateClassScratch == 0`; use the serial candidate scan.
- Version 2: `candidateClassScratch != 0`; use Q-parallel classification and Q0 merge.
- The reset kernel accepts both versions.
- The serial mode remains the benchmark default.

## 4. Synchronization stages

The per-row Post stage sequence is now:

| Stage | Value | Writer / meaning |
|---|---:|---|
| TopKReady | 1 | all Q lanes have published TopK |
| PrefetchBudgetReady | 2 | Q0 plan and mirrored plan status/allowance |
| PrefetchClassifiedStage(w) | 3 + 2w | all Q lanes have classified window w |
| PrefetchMergedStage(w) | 4 + 2w | Q0 stable merge is visible |
| PrefetchComplete | 32 | existing Prefetch transport stage completed |
| Validated | 33 | existing row validation |
| Posted | 34 | existing FinalMiss submission |
| Completed | 35 | existing CQ completion |
| MappingCommitted | 36 | existing mapping commit |

At most eight windows are possible because TopK is 2,048 and the window size is 256. The highest merge stage is 18, safely below PrefetchComplete.

The merge stage is a two-sided barrier: Q1–Q3 may publish their merge acknowledgement after classification, but Q0 publishes only after its stable merge has completed. All lanes wait for all four acknowledgements before reading the stop flag.

## 5. Correctness invariants

The P1 implementation must preserve the serial Device scan contract:

- Traversal order remains rank-major, then Query index 0–3.
- Only cold tokens enter the candidate list.
- Resident and pending-slot classifications retain the existing Device semantics.
- Global deduplication occurs only in Q0 and preserves the first rank-major occurrence.
- `scanLimit` counts unique cold candidates, not visited records.
- The cutoff is checked before classifying the next active `(rank, Query)` item.
- Invalid IDs beyond the cutoff are not counted, matching the serial prefix semantics.
- Reaching the limit on the final active item does not set scan-limited.
- Candidate capacity truncation and diagnostic counters retain their existing meaning.
- Reservation, WQE submission, CQ retirement, slot state transitions and mapping commit remain on the existing path.

The current host contract suite covers the Prefetch ABI, queue ledger,
budget policy and Weighted Score planner. It does **not** contain an independent
Candidate Scan oracle or a host-side windowed-vs-serial equivalence test. We do not
claim that this part has already passed host-oracle validation.

For P1, the established Serial Device path is the reference implementation. The
new report comparator checks the exact Candidate Build and admitted token/slot
sequences produced by the Serial and Q-parallel Device runs. This is a strong
differential test, but it is not an independent absolute oracle; a dedicated
host Candidate Scan model remains a possible follow-up if the device A/B exposes
a discrepancy or if an independent model is required before production rollout.

## 6. Benchmark switch

The V2 benchmark exposes an explicit opt-in switch:

```bash
--prefetch-scan-mode serial
--prefetch-scan-mode qparallel
```

Example A/B runs (use separate output directories):

```bash
python3 tests/operators/lifetch/test_lifetch.py bench \
  --operator lifetchv2 --input synthetic --batches 8 \
  --prefetch-tokens 64 --prefetch-rank-start 1024 \
  --prefetch-scan-mode serial --warmup 4 --iterations 20 \
  --device 4 --output /tmp/lifetchv2-prefetch-p1-serial

python3 tests/operators/lifetch/test_lifetch.py bench \
  --operator lifetchv2 --input synthetic --batches 8 \
  --prefetch-tokens 64 --prefetch-rank-start 1024 \
  --prefetch-scan-mode qparallel --warmup 4 --iterations 20 \
  --device 4 --output /tmp/lifetchv2-prefetch-p1-qparallel
```

Keep all other inputs identical: device, batch, history, resident capacity, miss percentage, seed, active Query counts, key lengths, Prefetch token limit and rank start.

## 7. Required validation matrix

### Correctness gates

1. Serial v1 regression with Prefetch enabled.
2. Q-parallel v2 with Q counts 1, 2 and 4.
3. Rank starts 1, 1024 and 2048.
4. Budget scan limits 0, below candidate capacity, equal to capacity and above capacity.
5. Exact cutoff edges: cutoff on the last active item, cutoff before a later Query in the same rank, and cutoff at a later window boundary.
6. Duplicate tokens across Query lanes and across windows.
7. Invalid token and invalid mapping before and after the cutoff.
8. All-hit, all-miss, mixed resident/pending/cold and varying key lengths.
9. Verify final mapping, inverse mapping, slot records, admission/completion counts and miss counts against the serial path.

### Device Candidate Build parity evidence

The V2 host checker now exports the actual Device-produced sequence in each
`report.json` under `prefetch.requests`:

- `candidate_tokens`: the complete rank-major, deduplicated Candidate Build list.
- `admitted_tokens`: tokens recorded by the slot-reservation path.
- `admitted_slots`: physical slots assigned to those tokens.

The checker also enforces:

- Candidate count does not exceed the allocated candidate buffer.
- Candidate IDs are in range and unique.
- Admitted count does not exceed the candidate count or configured budgets.
- `admitted_tokens == candidate_tokens[:admitted]`, preserving the Candidate
  Build prefix through reservation.

The report records device, seed, index-head count, batch/post geometry,
key lengths and active Query counts. Use the comparison helper after both
same-condition runs:

```bash
python3 tests/operators/lifetch/experiments/compare_prefetch_scan_reports.py \\
  /path/to/serial/report.json \\
  /path/to/qparallel/report.json
```

The helper checks the run geometry, Prefetch rank/token budgets, miss counts,
Candidate Build sequence, admitted token/slot sequence and diagnostic counters.
This is host-side validation after graph timing has completed; it does not add
work to the measured Device graph.

### Performance gates

Record and compare:

- Candidate Build ticks (`PrefetchCandidateState.reserved[0]`)
- total Prefetch ticks
- Address/Slot Validation
- Slot Publish and Slot Flush
- WQE submit and Queue Drain
- row LIDU/Post time and end-to-end latency

Do not change the default from serial until Q-parallel passes correctness and demonstrates repeatable end-to-end improvement. Candidate Build reduction alone is insufficient if barrier or merge overhead regresses total latency.

## 8. Next steps

1. Build the A5 device library with the current CANN/toolchain.
2. Run serial v1 and qparallel v2 contract/correctness cases.
3. Inspect the first device trace for stage monotonicity, candidate counts and scan-limit parity.
4. Run same-condition A/B at BS1/2/4/8/16/24/28 and miss 5/10/20%.
5. Only after correctness and performance acceptance, consider enabling Q-parallel mode by default or integrating it into the production path.
