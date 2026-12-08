# LIFetchV2 49-request variable-length acceptance dataset

## Purpose

Run a same-condition, Prefetch-OFF comparison:

- MAIN reference: `4f2624d87b174312e00cb8306eb0a09da1f9ddeb`
- MAIN-NEXTGEN dynamic-split baseline: `b95ba431f88dc2128ae4e95800a2a317e5ab23c9`
- KVAF pinned: `54b5fd0b4703ed849467f357cfaca9f499236798`

The MAIN branch in this test branch contains **test-harness-only** support for
`--key-lengths`. No production operator/kernel source is changed.

## Dataset

The 49-request distribution is exactly:

| Bucket | Count | Share |
|---|---:|---:|
| 1K-4K | 5 | 10.20% |
| 4K-16K | 7 | 14.29% |
| 16K-32K | 5 | 10.20% |
| 32K-64K | 5 | 10.20% |
| 64K-128K | 20 | 40.82% |
| 128K-256K | 5 | 10.20% |
| 256K-512K | 2 | 4.08% |
| **Total** | **49** | **100%** |

All lengths are 128-token aligned. The current LIFetchV2 TopK fixture requires
each request length to be at least 2048 tokens, so the 1K-4K bucket is sampled
from 2048-4095. The 1K-2K subrange is not covered by this test.

The corpus is split into six independent batches: five groups of 9 requests
and one group of 4. This avoids submitting an unsupported BS49 batch and keeps
each dynamic-scheduling case at or below the previously exercised small-batch
range. Group 6 deliberately contains a short/medium/long/extreme-long mix.

The per-group `--history` is the maximum key length in that group;
`--resident=16384` is fixed for every group.

## Same-condition settings

- Operator: `lifetchv2`
- Transport: URMA
- Device: NPU4
- Query count: Q4
- Batch-per-round: 9
- Post AIV count: 16
- Resident: 16384
- Miss ratios: 5%, 10%, 20% (full run)
- Warmup: 4
- Iterations: 20
- Prefetch: OFF in both comparisons. MAIN uses the frozen baseline path without
  a Prefetch override; NEXTGEN explicitly receives `--prefetch-tokens 0`.
- This run evaluates Prefetch-OFF only. Prefetch-ON is a separate follow-up.

## Prepare worktrees

Fast-forward the existing baseline worktrees to the two test branches:

```bash
git -C "$MAIN_WT" fetch origin test/lifetchv2-49var-main-20261208
git -C "$MAIN_WT" merge --ff-only origin/test/lifetchv2-49var-main-20261208

git -C "$NEXTGEN_WT" fetch origin test/lifetchv2-49var-nextgen-20261208
git -C "$NEXTGEN_WT" merge --ff-only origin/test/lifetchv2-49var-nextgen-20261208
```

The MAIN branch only adds test-harness support and dataset assets; the production
baseline remains the specified MAIN commit. NEXTGEN's production baseline also
remains the specified commit.

## Run

First run the 9-request smoke case (Group 1, Miss 10%) on both versions:

```bash
bash tests/operators/lifetch/experiments/variable_length_49/run_matrix.sh smoke
```

Only after both smoke runs pass, run the complete 49-request corpus at Miss
5/10/20:

```bash
bash tests/operators/lifetch/experiments/variable_length_49/run_matrix.sh full
```

The script verifies baseline ancestry, clean worktrees, pinned KVAF artifacts,
NPU4 availability, and the local KVAF CPU service before running. Every output
directory is unique and must not already exist. It stops on the first failure;
it does not automatically retry or rebuild in a loop.

## Interpretation

Compare MAIN and NEXTGEN `prototype_with_update` / Fused Mean for the same
group and miss ratio. Do not compare each version's internal serial baseline
against the other version's Fused Mean. Correctness must PASS for every case
before its latency is included.

This dataset is synthetic: each request has its own visible key length, while
the synthetic key-page pool is shared. It tests variable-length scheduling and
full-chain correctness under controlled input geometry; it is not a substitute
for a captured production trace.
