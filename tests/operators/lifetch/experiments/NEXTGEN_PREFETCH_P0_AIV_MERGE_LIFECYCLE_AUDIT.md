# NextGen Prefetch P0 — AIV Merge Lifecycle Audit

Date: 2026-12-01

## 1. Confirmed results

The raw AIV compile commands were selected by output target, not by source filename alone:

- \`preprocess_obj\`: \`dav-c310-vec\` with \`-E\`; preprocessing only.
- \`aiv_obj\`: \`dav-c310-vec\` with \`-c\`; actual AIV relocatable object.
- \`aic_obj\`: \`dav-c310-cube\` with \`-c\`; actual AIC relocatable object.

Fresh raw objects were independently generated:

| Object | Raw size | ELF type | Direct LLD |
|---|---:|---|---|
| Finalize AIV | 731,408 B | REL | PASS |
| Global TopK AIV | 419,224 B | REL | PASS |

Both passed:

\`\`\`bash
ld.lld -m aicorelinux -Ttext=0 input.raw.o -o output
\`\`\`

Both linked outputs were valid ELF EXEC files. This demonstrates that the Finalize translation unit, including its two kernel entries, is accepted by the standalone CCE/LLD path. The earlier hypothesis that two kernel entries inherently make LLD reject Finalize is not supported.

## 2. Original build failure

The CMake build log reports:

\`\`\`text
ld.lld: error: .../nextgen_finalize.cpp.o: unknown file type
\`\`\`

The previously inspected Finalize and Global TopK AIV object paths were ELF EXEC, whereas freshly compiled raw objects are ELF REL.

The CANN merge helper performs an in-place transformation:

\`\`\`bash
ld.lld -m aicorelinux -Ttext=0 input.o -o input.o
\`\`\`

Consequently, the merge operation is not idempotent: after a successful REL-to-EXEC transformation, applying the same link step to that EXEC output can fail with \`unknown file type\`.

## 3. Current diagnosis

Confirmed:

1. Fresh Finalize AIV compilation succeeds.
2. Fresh Finalize AIV object links successfully once.
3. The original CMake merge invocation received an object that LLD rejected.
4. The original inspected object was already ELF EXEC after the failed build.

Not yet confirmed:

- Whether the Finalize object was merged earlier by a duplicate/re-entrant build invocation.
- Whether parallel ExternalProject scheduling caused two build processes to touch the same object.
- Whether the actual AIV object was produced or replaced by an earlier CANN build step.
- Whether the build log omitted an earlier successful merge invocation.

Therefore no production Kernel split or CANN script modification is justified yet.

## 4. Next validation

Run the committed serial diagnostic script from a clean checkout/build directory:

\`\`\`bash
export ASCEND_CANN_PACKAGE_PATH=/usr/local/Ascend/cann-9.2.1
export SOC_VERSION=Ascend950DT_9582
export KVAF_INCLUDE=/home/z00945955/Fuse/gitcode_proj/scripts/third_party/KVAF/access_operator/demo/aiv_batch_get/include

bash tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_aiv_serial_diag.sh
\`\`\`

The script runs the complete P0 build once with \`JOBS=1\`, uses a fresh output directory, and preserves:

- Finalize AIV object type, size, timestamp, and SHA256;
- count of Finalize AIV compile log entries;
- count of Finalize LLD merge log entries;
- exact build error lines.

Interpretation:

- Serial build PASS: parallel/re-entrant scheduling becomes the leading hypothesis; then compare against the previous parallel build.
- Serial build FAIL with Finalize AIV object EXEC: inspect object creation/replacement before the merge target.
- Serial build FAIL with Finalize AIV object REL: inspect the exact linker invocation and arguments.

## 5. Scope control

No production Kernel source, Host ABI, Prefetch ABI, or CANN installation file is modified by this audit.

The next code change should target the proven build-lifecycle cause only. Do not split Finalize entries, bypass AIV merge, or alter device metadata as a speculative workaround.
