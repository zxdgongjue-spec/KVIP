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

## 2. Serial build evidence

The serial diagnostic was run with `JOBS=1` and a fresh output directory.

Observed:

| Evidence | Result |
|---|---:|
| Finalize AIV compile log entries | 1 |
| First Finalize AIV in-place LLD merge | Success |
| Later Finalize AIV in-place LLD merge | Failure: `unknown file type` |
| Finalize AIV object after failure | ELF EXEC |
| Overall serial build | FAIL, RC=2 |

The first merge target completed successfully. A later log entry invokes the same in-place link command against the same AIV object path, which has already become ELF EXEC. The second invocation fails.

This rules out parallel scheduling as a necessary condition for reproducing the failure. It also rules out a source compile failure: the AIV translation unit compiled once and the first merge succeeded.

The CANN merge command transforms the input path in place:

```bash
ld.lld -m aicorelinux -Ttext=0 input.o -o input.o
```

This operation is not idempotent for the observed REL-to-EXEC transition.

## 3. Build-graph finding and patch

The top-level KVIP CMakeLists links both `nextgen_finalize_kernel` and `nextgen_prefetch_candidate_kernel` into `v9_bridge`.

The previous device build script nevertheless requested all three as sibling top-level goals:

```bash
cmake --build "$BUILD_DIR" \
  --target nextgen_prefetch_candidate_kernel nextgen_finalize_kernel v9_bridge
```

That request is redundant. It creates a plausible re-entry path for the same AscendC ExternalProject sub-build while also asking for its consuming root target. The serial log's repeated in-place AIV merge is consistent with that build-graph problem, although the exact internal CMake re-entry mechanism remains to be confirmed by the patched build.

The fix changes the build to a single root goal:

```bash
cmake --build "$BUILD_DIR" --target v9_bridge --parallel "$JOBS"
```

Because `v9_bridge` links the NextGen libraries, this root target should transitively build Score, Local TopK, Global TopK, Finalize, and Prefetch Candidate. No kernel source, ABI, or CANN installation file is changed.

## 4. Required validation of the patch

Run the serial diagnostic again from the patched branch and a fresh output directory.

Expected evidence:

1. Host ABI/oracle tests pass.
2. CMake configure passes.
3. Finalize AIV compile count is 1.
4. Finalize AIV in-place LLD merge count is exactly 1.
5. The Finalize AIV merge target completes.
6. Finalize AIV and AIC device objects, merged device object, static kernel library, and `libv9_bridge.so` are generated.
7. Artifact SHA256 verification passes.
8. The complete serial build exits with RC=0.

If the single-root build still shows two AIV LLD invocations, do not treat this patch as a fix. Capture the nested Finalize ExternalProject build.make/Makefile and the exact target dependency chain, then inspect the CANN-generated merge target.

## 5. Scope control

No production Kernel source, Host ABI, Prefetch ABI, or CANN installation file is modified by this patch.

Do not split the two Finalize kernel entries, bypass AIV merge, or alter device metadata unless a separate experiment proves such a change is required.
