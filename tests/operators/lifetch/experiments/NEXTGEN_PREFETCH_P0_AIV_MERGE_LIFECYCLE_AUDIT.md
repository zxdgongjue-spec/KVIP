# NextGen Prefetch P0 — AIV Merge Lifecycle Audit

Date: 2026-12-01

## 1. Confirmed raw-object experiment

The raw AIV compile commands were selected by output target, not by source filename alone:

- `preprocess_obj`: `dav-c310-vec` with `-E`; preprocessing only.
- `aiv_obj`: `dav-c310-vec` with `-c`; actual AIV relocatable object.
- `aic_obj`: `dav-c310-cube` with `-c`; actual AIC relocatable object.

Fresh raw objects were independently generated:

| Object | Raw size | ELF type | Direct LLD |
|---|---:|---|---|
| Finalize AIV | 731,408 B | REL | PASS |
| Global TopK AIV | 419,224 B | REL | PASS |

Both passed a single direct invocation of:

```bash
ld.lld -m aicorelinux -Ttext=0 input.raw.o -o output
```

Both linked outputs were valid ELF EXEC files. The Finalize translation unit, including its two kernel entries, is accepted by the standalone CCE/LLD path. The hypothesis that two kernel entries inherently make LLD reject Finalize is not supported.

## 2. Original failing build evidence (historical)

The original build requested three sibling top-level goals:

```bash
cmake --build "$BUILD_DIR" \
  --target nextgen_prefetch_candidate_kernel nextgen_finalize_kernel v9_bridge
```

The original serial diagnostic showed:

- Finalize AIV compile log entries: 1.
- First Finalize AIV in-place LLD merge: success.
- A later Finalize AIV in-place LLD merge: failure with `unknown file type`.
- Finalize AIV object after failure: ELF EXEC.
- Overall serial build: FAIL, RC=2.

The CANN merge command transforms the input path in place:

```bash
ld.lld -m aicorelinux -Ttext=0 input.o -o input.o
```

For the observed REL-to-EXEC transition, invoking this merge a second time on the same object is not idempotent. The original log therefore demonstrated duplicate merge execution, not a source compilation failure.

## 3. Build-graph finding and patch

The top-level KVIP CMakeLists links both `nextgen_finalize_kernel` and `nextgen_prefetch_candidate_kernel` into `v9_bridge`.

The old build script redundantly requested those dependency libraries as sibling top-level goals in addition to the consuming `v9_bridge` target. This provided a re-entry path for the same AscendC ExternalProject sub-build.

The build script was changed to a single root goal:

```bash
cmake --build "$BUILD_DIR" \
  --target v9_bridge \
  --parallel "$JOBS"
```

Because `v9_bridge` links the NextGen libraries, this root target transitively builds Score, Local TopK, Global TopK, Finalize, and Prefetch Candidate. No kernel source, ABI, or CANN installation file was changed.

Patch branch:

`experiment/nextgen-v4-prefetch-p0-single-root-build`

Validated source revision:

`8273e2d63e24d2beb42331996355ca9aa9367def`

Build-target fix commit:

`0d607279a18c1198866894a0eae888d852958666`

## 4. Patched serial build validation — PASS

A fresh serial diagnostic was executed from the patched worktree with `JOBS=1`.

Evidence output directory:

`/tmp/nextgen-prefetch-p0-single-root-20261201-150630`

Patched worktree:

`/tmp/KVIP-nextgen-v4-prefetch-p0-aiv-serial-diagnostic`

Observed counters:

| Evidence | Result |
|---|---:|
| Host ABI / Oracle tests | PASS |
| CMake configure | PASS |
| Finalize AIV compile log entries | 1 |
| Finalize AIV LLD merge invocations | 1 |
| Finalize AIC LLD merge invocations | 1 |
| Finalize AIV merge target | PASS |
| Finalize AIC merge target | PASS |
| Prefetch Candidate AIC/AIV device build targets | PASS |
| Finalize AIC/AIV device build targets | PASS |
| Finalize static library | Generated |
| Prefetch Candidate static library | Generated |
| `libv9_bridge.so` | Generated |
| Artifact SHA256 verification | PASS |
| Complete serial build | PASS, RC=0 |

The decisive log records are:

```text
FINALIZE_AIV_COMPILE_LINE_COUNT=1
FINALIZE_AIV_LLD_MERGE_LINE_COUNT=1
FINALIZE_AIC_LLD_MERGE_LINE_COUNT=1

[66%] Built target merge_aiv_obj_text
[100%] Built target merge_aic_obj_text

SERIAL_BUILD_RC=0
NEXTGEN_PREFETCH_P0_SERIAL_BUILD_PASS
NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS
```

The Finalize AIV in-place merge output was:

- Size: 561,496 bytes.
- ELF type: EXEC.
- SHA256: `6b5b1d13a7aa25377c497c56029c5436737f5227753d01f0a4b275ebd724da04`.

The final EXEC type is expected after the single successful in-place CANN LLD merge. It is not a failure condition. The AIV device object is subsequently generated through the separate device-object link step.

This result validates the single-root build correction for a clean serial build. It also confirms that the two Finalize kernel entries do not need to be split to make this build succeed.

## 5. Patched parallel build validation — PASS

A second fresh build was executed with `JOBS=8` using the same single-root build script. The script resolves `JOBS` from the environment and passes it to `cmake --build --parallel "$JOBS"`; the supplied invocation explicitly set `JOBS=8`.

Evidence output directory:

`/tmp/nextgen-prefetch-p0-parallel-20261201-151334`

Observed counters and artifacts:

| Evidence | Result |
|---|---:|
| Requested build parallelism | 8 |
| Host ABI / Oracle tests | PASS |
| CMake configure | PASS |
| Finalize AIV LLD merge invocations | 1 |
| Finalize AIC LLD merge invocations | 1 |
| Finalize AIC/AIV device build targets | PASS |
| Prefetch Candidate AIC/AIV device build targets | PASS |
| Finalize static library | Generated |
| Prefetch Candidate static library | Generated |
| `libv9_bridge.so` | Generated |
| Artifact SHA256 verification | PASS |
| Complete parallel build | PASS |

Decisive output:

```text
NEXTGEN_PREFETCH_P0_DEVICE_BUILD_PASS
FINALIZE_AIV_LLD_COUNT=1
FINALIZE_AIC_LLD_COUNT=1
NEXTGEN_PREFETCH_P0_PARALLEL_BUILD_PASS
```

This independently confirms that the single-root build correction also avoids duplicate Finalize LLD merge execution with the configured parallel build. The parallel build gate is closed for the tested `JOBS=8` configuration.


Proven:

1. Host ABI/layout and candidate oracle tests pass in the supplied build run.
2. The single-root CMake build completes successfully.
3. Finalize AIV is compiled once and merged once.
4. Finalize AIC is merged once.
5. Finalize and Prefetch Candidate device build targets and static libraries are generated.
6. The bridge shared library is generated and artifact hashes verify.

Not yet proven:

1. Runtime launch of the Prefetch-enabled Finalize entry on A5.
2. Runtime correctness of Candidate epoch gating, per-query error handling, candidate filtering, compaction, and output bounds.
3. Correct KVAF WQE submission / Prefetch execution and completion ordering.
4. End-to-end LI correctness with Prefetch enabled under replay and repeated invocations.
5. Any latency, TPOT, HBM traffic, or throughput benefit.
6. Other parallelism levels and repeated clean-build stress beyond the tested `JOBS=8` run.

Therefore the build-lifecycle P0 is closed for the tested serial configuration, but Prefetch P0 device-runtime validation remains open.

## 6. Next validation gates

### Gate A — clean parallel build

`JOBS=8` passed in a fresh output directory. The tested parallel-build gate is closed. Additional parallelism stress is optional and should be driven by CI/build requirements, not block runtime correctness work.

### Gate B — device runtime correctness

Only after Gate A, launch the opt-in Prefetch path on the A5 test device. Validate in increasing scope:

1. ABI and launch-argument binding.
2. Finalize epoch publication and Candidate epoch matching.
3. Query-local error propagation and stale-epoch rejection.
4. Candidate classification, compaction, bounds, and deduplication.
5. KVAF submission/completion ordering and repeated graph replay.
6. Compare Prefetch disabled/enabled outputs against the same correctness oracle.

Capture device logs, output checksums, error words/epochs, and process/device state for each test.

### Gate C — performance

Only after correctness passes, compare Prefetch disabled/enabled with identical workload and replay conditions. Report Candidate/Finalize overhead, KVAF transfer cost, HBM traffic, TPOT P50/P95, and end-to-end throughput. Do not infer a performance gain from build success.

## 7. Scope control

No production Kernel source, Host ABI, Prefetch ABI, or CANN installation file was modified by the build-lifecycle patch.

Do not split the two Finalize kernel entries, bypass AIV merge, or alter device metadata unless a separate experiment proves such a change is required.
