> **Historical ABI record — superseded for current KVAF main builds.** This document records the earlier KVAF `1c131038` / R11 ABI, whose Entity tail used `reserved[7]` and did not contain `registered_base`. Do not use its header hash or R11 library SHA for KVAF `c44b0d15`. The current ABI, build pin, compatibility overlay validation and A5 handoff are recorded in [NEXTGEN_PREFETCH_C6B3A_KVAF_C44B_ABI_UPDATE_20261204.md](../../../../docs/nextgen/milestones/NEXTGEN_PREFETCH_C6B3A_KVAF_C44B_ABI_UPDATE_20261204.md).

# C6B-3A Resolver Fixture ABI Manifest

Date: 2026-12-03

Branch: \`experiment/nextgen-prefetch-c6b3a-abi-preflight\`

Scope: source audit and Host-only ABI preflight. This document does **not** claim a device fixture or Pipeline runtime PASS.

## 1. Why C6B-3A needs a separate fixture

The production entry \`kvip_nextgen_prefetch_pipeline_launch()\` is asynchronous. It enqueues:

1. NextGen Finalize Prefetch;
2. NextGen Candidate;
3. NextGen Prefetch Service;
4. the existing \`v9_streaming_resolve_update_nextgen\` Resolver.

The Resolver is not a small completion-only kernel. With \`KVIP_OUTPUT_WORKER=1\`, it dispatches three blocks per request:

- Producer + FinalizeStreaming;
- Consumer;
- OutputWorker;

and it additionally dispatches four \`FetchQueryGroup\` workers, each with \`workers\` lanes.

Relevant source:
- \`csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp\`
- \`csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp\`
- \`csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h\`
- \`csrc/operators/lightning_indexer_with_fetch/op_kernel/staged_fetch_worker.h\`
- \`csrc/operators/lightning_indexer_with_fetch/op_kernel/output_worker.h\`
- \`csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_service.cpp\`

The P0 Candidate Runtime fixture is intentionally insufficient: its own test doc says it does not run the real Score/Local/Global producers, KVAF WQE submission, Resolver, or CQ.

## 2. Important semantic correction: Service NoWork is not whole-Resolver NoWork

The Service branch:

\`candidate_count == 0 -> PublishNoWork(state, ...) -> return\`

proves only that the **NextGen Prefetch Service** does not submit its own WQEs for that request.

It does not prove that the Resolver's four \`FetchQueryGroup\` workers have no work. Each Q worker derives request ranges from FinalPost and calls \`KvafBatchGetDevice\` when its \`size\` is nonzero.

Therefore:

- \`prefetch_limit=0\` alone is not a valid whole-Pipeline NoWork proof.
- C6B-3A must prove that all B16 x Q4 FinalPost counts are zero and that all four FetchQueryGroup workers take their zero-size path.
- The preferred case is **All-resolved**: TopK rows are already resident, Candidate emits zero candidates, and all four Q groups have zero fetch descriptors. In Candidate code, a valid TopK item is added to the Prefetch candidate list only when its classified location equals `UINT32_MAX`; therefore the All-resolved input must have a non-`UINT32_MAX` classified location for every valid TopK item. This is a Candidate condition only; it does not replace the independent Q-group zero-count assertion.
- A budget-zero case is only a second NoWork case if it independently proves all Q-group fetch counts are also zero.

The runtime evidence must distinguish:
- NextGen Service WQE count = 0;
- Generic LI FetchQueryGroup WQE count = 0;
- CQ drain count = 0;
- Resolver terminal completion = success.

## 3. Source-declared structure ABI

The following sizes are declared by source static assertions or the existing P0 test's explicit size checks. The new C++ probe prints exact \`sizeof\`, \`alignof\`, and \`offsetof\` using the **same KVAF_INCLUDE from the R11 build's CMakeCache**.

| Type | Expected size | Alignment | Source |
|---|---:|---:|---|
| \`rotating::RuntimeShape\` | 80 B | 4 B | \`runtime_shape.h\` |
| \`rotating::Context\` | 352 B | 8 B | \`context.h\` |
| \`rotating::Row\` | 1024 B | 128 B | \`context.h\` |
| \`rotating::Event\` | 128 B | 128 B | \`context.h\` |
| \`rotating::MappingJournal\` | 8320 B | 128 B | \`context.h\` |
| \`rotating::Progress\` | 128 B | 128 B | \`context.h\` |
| \`rotating::FinalPost\` | 128 B | 128 B | \`context.h\` |
| \`pipeline_ab::Args\` | 256 B | 128 B | \`pipeline_types.h\`; P0 Python fixture checks size |
| \`pipeline_ab::BatchFlag\` | 128 B | 128 B | \`pipeline_types.h\` |
| \`nextgen::NextgenPrefetchArgs\` | 192 B | 64 B | \`nextgen_prefetch_abi.h\` |
| \`nextgen::PrefetchWorkspaceHeader\` | 128 B | 128 B | \`nextgen_prefetch_abi.h\` |
| \`nextgen::PrefetchRequestState\` | 128 B | 128 B | \`nextgen_prefetch_abi.h\` |
| \`KvafExecuteBatchGetKernelArgs\` | 112 B | 8 B | KVAF \`batch_get_abi.h\`; KVIP asserts 14 uint64 words |
| \`KvafBatchGetQueueState\` | 64 B | 8 B | KVAF \`batch_get_abi.h\` |
| \`KvafBatchGetCoreStatus\` | 1216 B | 8 B | KVAF \`batch_get_abi.h\` |
| \`KvafBatchGetDirectUrmaEntity\` | 192 B | 8 B | KVAF \`batch_get_abi.h\` |

The KVAF rows are deliberately compiled against the build's external header directory. Do not copy sizes from a different KVAF checkout into the fixture.

## 4. Important Context and Streaming Args offsets

The C++ probe prints every field offset. These source-derived offsets are useful review anchors.

### 4.1 \`rotating::Context\`

| Field | Offset |
|---|---:|
| progress | 0 |
| rows | 8 |
| mapping | 16 |
| locations | 24 |
| events | 32 |
| hits | 40 |
| selected | 48 |
| owners | 56 |
| args | 64 |
| sourceBlocks | 72 |
| sourceOffsets | 80 |
| destinations | 88 |
| count | 96 |
| rowStatus | 104 |
| finalStatus | 112 |
| prefetchLimit | 120 |
| windowLimit | 124 |
| lruSlots | 128 |
| reservedHot | 136 |
| changes | 144 |
| queryEnds | 152 |
| fallbackAddresses | 160 |
| fallbackValid | 168 |
| hotValid | 176 |
| rowOwners | 184 |
| tokenAddresses | 192 |
| addressStride | 200 |
| outputStride | 208 |
| tailBounds | 216 |
| shape | 224 |
| changeSlots | 304 |
| changeCount | 312 |
| incremental | 320 |
| prefetchRankStart | 328 |
| mappingJournal | 336 |
| rowAddressBase | 344 |

### 4.2 \`pipeline_ab::Args\`

| Field | Offset |
|---|---:|
| context | 0 |
| keys | 8 |
| scales | 16 |
| addresses | 24 |
| logical | 32 |
| valid | 40 |
| flags | 48 |
| eventsSrc | 56 |
| eventsDst | 64 |
| workerStatus | 72 |
| times | 80 |
| history | 88 |
| resident | 92 |
| prefetchCount | 96 |
| maxEvents | 100 |
| queryBitmaps | 104 |
| queryErrors | 112 |
| updateBindings | 120 |
| denseShadow | 128 |
| packedFetch | 136 |
| completedFlags | 144 |
| liveCount | 152 |
| completedRows | 160 |
| completedEvents | 168 |
| completedMapping | 176 |
| completedJournal | 184 |

The fields occupy 192 bytes; \`alignas(128)\` rounds the object size to 256 bytes. The device pointer supplied as \`streaming_workspace\` must be 128-byte aligned.

## 4.3 `KvafBatchGetDirectUrmaEntity` exact field layout

The R11 build's `KVAF_INCLUDE` resolves to the AIV BatchGet ABI header at KVAF commit `1c1310387ebfb6776a07316874e924265b209ada`. Its Entity tail is:

```cpp
uint32_t jfc_id;       // offset 120
uint32_t cq_depth;     // offset 124
uint32_t cqe_size;     // offset 128
uint32_t reserved0;    // offset 132
uint64_t reserved[7];  // offset 136, 56 bytes
```

There is no `registered_base` member and no scalar `reserved` member. The array member name is `reserved`, with seven 64-bit elements. The total Entity size is 192 bytes and alignment is 8 bytes, matching KVAF's own compile-time ABI assertion.

The probe reports the start offset of the `reserved[7]` array via `offsetof(KvafBatchGetDirectUrmaEntity, reserved)`; it does not invent offsets for non-existent fields.

## 5. KVAF queue-view matrix

\`ctx->args\` is an array of \`KvafExecuteBatchGetKernelArgs\` views, not a single argument record.

The code uses:
- Prefetch-owned pair for request \`b\`: \`ctx->args + 2*b\`; the odd sibling is the spare view.
- FetchQueryGroup pair: \`2*B + 2*(q*workers + lane)\`.
- \`FinalizeStreaming\` also reads the Q3 worker's queue view:
  \`2*B + 2*((finalWorkers-1)*workers + b%workers)\`.

For B16:

| workers | Prefetch views | Fetch views (4 Q x workers x 2) | Total views | \`ctx->args\` bytes |
|---:|---:|---:|---:|---:|
| 1 | 32 | 8 | 40 | 4480 |
| 2 | 32 | 16 | 48 | 5376 |
| 4 | 32 | 32 | 64 | 7168 |

All view slots must be inside the allocated array. For the zero-fetch test, all QueueState pointers used by the Resolver must refer to valid aligned memory. The primary prefetch view's CoreStatus and its odd sibling's CoreStatus must also be valid. The Service's non-empty path explicitly requires both `channel_entity` and `queue_state` pointers to be 64-byte aligned; allocate all Entity and QueueState records at 64-byte alignment even for NoWork fixtures so an unexpected nonzero Candidate cannot turn into a misalignment-only failure. CoreStatus records must be valid writable objects; 64-byte alignment is a safe fixture policy.

### 5.1 What CompletePrefetch actually touches on NoWork

\`FinalizeStreaming\` calls \`CompletePrefetch(ctx,b,true,...)\` before it mirrors the NextGen completion state.

For each request, \`CompletePrefetch\`:
1. reads the Row and \`row->pending\`;
2. obtains the primary view at \`ctx->args + 2*b\`;
3. obtains its QueueState and reads SQ/CQ indices for status publication;
4. calls \`DrainQueue(entity, queue, row->pending)\`;
5. writes the primary CoreStatus;
6. initializes the spare view's CoreStatus.

When \`row->pending == 0\`, \`DrainQueue\` returns before dereferencing the Entity. The QueueState and both CoreStatus destinations are nevertheless accessed and must be valid. This is a source-level no-pending path, not permission to pass null queue/status pointers.

Afterward, \`FinalizeStreaming\` reads the Q3 worker's QueueState and writes \`ctx->finalStatus[b*2]\` and \`ctx->finalStatus[b*2+1]\`.


### 5.2 Validation order and alignment requirements

Candidate validates:
- `NextgenPrefetchArgs` alignment: 64 B;
- Prefetch workspace, Global TopK IDs, streaming workspace, visible lengths, query bitmaps, query errors, and `ctx->locations`: 128 B;
- Score/Local/Global StageStatus arrays: 64 B;
- Finalize bindings: 8 B.

Service validates:
- Prefetch workspace and streaming workspace: 128 B;
- Finalize bindings and `ctx->args`: 8 B;
- `ctx->rows`, `mapping`, `locations`, `lruSlots`, `reservedHot`, `changes`, and `changeSlots`: non-null.

For a non-empty Service request, it additionally requires `channel_entity` and `queue_state` pointers to be non-null and 64-byte aligned, and `output` to be non-null; for non-empty requests, the Entity's `local_hbm_address` must equal that output pointer and `local_hbm_size` must cover at least one token transfer. However, the `candidate_count == 0` early return occurs before these non-empty checks. The All-resolved NoWork test must not interpret a successful early return as proof that live URMA entities/queues are valid.

## 6. Other source-derived minimum allocations

These are byte formulas, not a complete allocator implementation. Apply 128-byte alignment to device allocations unless the specific ABI only requires a weaker alignment. The runtime probe and actual fixture preflight must validate the resulting pointers and capacities.

| Buffer / field | Minimum source-derived capacity |
|---|---|
| \`ctx->rows\` | \`B * sizeof(Row)\` |
| \`ctx->mapping\` | \`B * H * sizeof(uint32_t)\` |
| \`ctx->locations\` | \`B * kSlots * sizeof(uint32_t)\` |
| \`ctx->selected\` | \`B * kSlots * sizeof(uint32_t)\` |
| \`ctx->destinations\` | \`B * kSlots * sizeof(int32_t)\` |
| \`ctx->sourceBlocks\`, \`ctx->sourceOffsets\` | each \`B * 4 * kTop * sizeof(int32_t)\` |
| \`ctx->lruSlots\` | \`B * kLruSlots * sizeof(uint32_t)\` |
| \`ctx->reservedHot\`, \`ctx->hotValid\` | each \`B * resident * sizeof(uint32_t)\` |
| \`ctx->changes\`, \`ctx->changeSlots\` | each \`B * (kLruSlots+kSlots) * sizeof(uint32_t)\` |
| \`ctx->changeCount\` | \`B * sizeof(uint32_t)\` |
| \`ctx->rowStatus\` | \`B * kRowStatusWords * sizeof(uint32_t)\` |
| \`ctx->finalStatus\` | \`B * 2 * sizeof(KvafBatchGetCoreStatus)\` |
| \`ctx->owners\` | at least \`shape.finalOwnerBytes\` |
| \`ctx->progress\` when supplied | \`B * 4 * sizeof(Progress)\` |
| \`ctx->incremental\` | \`B*(512 + 4*2048*6 + 1024) + B*ceil(H/256)*32\` bytes |
| \`a->flags\` | \`B * kFlagCount * sizeof(BatchFlag)\`; with output worker, \`kFlagCount=16\` |
| \`a->eventsSrc\`, \`a->eventsDst\` | each \`B * maxEvents * sizeof(uint32_t)\`; Producer requires \`maxEvents >= kPrefetch+kSlots = 10240\` |
| \`a->queryBitmaps\` | \`B * 4 * ceil(resident/32) * sizeof(uint32_t)\` |
| \`a->queryErrors\` | \`B * 4 * 32 * sizeof(uint32_t)\` |
| \`a->workerStatus\` | \`B * 32 * sizeof(uint32_t)\` |
| \`a->updateBindings\` | 28 uint64 words = 224 bytes |
| \`a->packedFetch\` | \`4*workers*(9*(B*kTop) + metadataWords + 64) * sizeof(int32_t)\`, where \`metadataWords=(3*B+31)&~31\` |

The Resolver's Index-update pointers are supplied through the 28-word DirectIndexUpdate ABI in \`python/kvip/operators/lifetch/index_update.py\`. In particular:
- word 6: per-request update status;
- word 7: address row stride;
- word 9: row owners;
- word 16: hot-valid map;
- words 20..23: unpack/output-valid/logical-output/slot-output pointers;
- word 24: history;
- word 25: resident;
- word 26: change count.

Do not construct a shorter updateBindings array based only on the Prefetch Service's field accesses. Producer, Consumer, OutputWorker and FinalizeStreaming all consume this shared ABI.

## 7. NoWork fixture acceptance conditions

Before calling the production Pipeline, Host Preflight must prove:

1. B16 \`RuntimeShape\` is prepared by \`kvip_nextgen_prepare_shape\`; the supplied shape matches the prepared structure byte-for-byte.
2. \`workers\` is one of 1, 2, 4 and satisfies the AIC block budget.
3. \`NextgenPrefetchArgs\`, \`pipeline_ab::Args\`, \`Context\`, and all device pointer arrays satisfy the exact sizes and alignment.
4. \`NextgenPrefetchArgs.context == Context device address\`.
5. \`NextgenPrefetchArgs.streaming_workspace == pipeline_ab::Args device address\`.
6. Finalize bindings[9], [14], [15] match Global TopK, Context and Streaming Args; bindings[0..7] and [12] are nonzero as required by Candidate/Service validation.
7. \`args.prefetch_limit == Context.prefetchLimit == (streamingArgs.prefetchCount & 0xffff)\`.
8. All 16 Rows begin clean: \`pending=0\`, \`error=0\`, and no prior request/slot state.
9. All 16 Candidate states begin at the expected epoch and are filtered successfully by the Candidate stage.
10. All 64 FinalPost records are valid and each Q's count is zero for the All-resolved test.
11. Every FetchQueryGroup lane sees zero request size; no generic Fetch WQE is submitted.
12. The primary QueueState and primary/spare CoreStatus pointers for each request are valid; Q worker QueueState views and \`ctx->finalStatus\` are valid.
13. The full Resolver workspaces listed above are allocated and initialized; no pointer is a repeated dummy base standing in for unrelated arrays.

Device-side completion must then prove for all B16 requests:
- matching generation;
- \`phase == kPrefetchPhaseCompleted\`;
- \`error == 0\`;
- \`transport.flags\` contains NoWork;
- accepted/submitted/submitted-batch/completed-batch counts are zero;
- \`Row.pending == 0\` and \`Row.error == 0\`;
- all four Q Fetch counts are zero;
- queue SQ/CQ indices remain unchanged;
- no Service or Fetch WQE was submitted.

## 8. Host ABI probe and runner

Added:
- \`nextgen_prefetch_resolver_abi_probe.cpp\`
- \`run_nextgen_prefetch_resolver_abi_preflight.sh\`

The runner reads \`CMAKE_HOME_DIRECTORY\` and \`KVAF_INCLUDE\` from the exact R11 build's \`CMakeCache.txt\`, compiles against that local KVAF header directory, prints sizes/alignments/offsets and B16 queue-view capacities, and records hashes.

It does **not**:
- allocate NPU buffers;
- create URMA entities or queues;
- launch any kernel;
- synchronize a device;
- modify production source.

Run it on A5 after checking out this branch:

\`\`\`bash
bash tests/operators/lifetch/experiments/run_nextgen_prefetch_resolver_abi_preflight.sh \\
  /tmp/nextgen-prefetch-c6b2-host-guard-r11/build/libv9_bridge.so \\
  /tmp/nextgen-prefetch-c6b2-r12-abi-manifest
\`\`\`

Expected terminal marker:

\`NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS\`

If the R11 build directory is elsewhere, pass its actual \`libv9_bridge.so\` path as the first argument and a fresh output directory as the second.

## 9. Remaining gates

- [x] Run Host ABI probe against the exact A5 C6B-2 build and KVAF_INCLUDE.
- [x] Compare actual ABI output with this manifest; investigate any mismatch.
- [ ] Build a complete Host Fixture Allocation Manifest for the selected \`history\` and \`workers\`.
- [ ] Reuse the real validated LI/Index update buffers where possible; do not fabricate an incomplete Context.
- [ ] Add Host pointer/capacity/alignment preflight for every device buffer.
- [ ] Only then implement All-resolved C6B-3A Eager.
- [ ] Keep budget-zero as a separate case and prove Generic LI Q Fetch remains empty before classifying it as whole-Pipeline NoWork.

**Current status: source audit complete for the structures and queue-view contract; A5 Host ABI probe PASS (2026-12-03); no C6B-3A device runtime PASS.**


## 10. A5 Host ABI Preflight actual result (2026-12-03)

The corrected probe was executed against the exact R11 shared library:

- Build source repo: `/tmp/KVIP-prefetch-c6b2-host-guard-20261203`
- Build source commit: `f6a6cb480cc39dc02afd3bf691b40030f92e2078`
- Probe repo: `/tmp/KVIP-prefetch-c6b3a-abi-preflight`
- Probe branch: `experiment/nextgen-prefetch-c6b3a-abi-preflight`
- Probe commit: `7a3a5fc5e084198fa2d23d257fbe94fdf331e05b`
- KVAF commit: `1c1310387ebfb6776a07316874e924265b209ada`
- Exact KVAF header: `access_operator/demo/aiv_batch_get/include/batch_get_abi.h`
- KVAF header SHA256: `3db6b0cf8edd7b3116093e11ef6a4489b8b818cb64ad090812feb9f7ef12a077`
- Compiler target: `aarch64-openEuler-linux`
- R11 library SHA256: `6285142473e3cf5b60dcbf8bb7a8bfcea07159d2027f5ad7e575351517137313`

Output directory:

`/tmp/nextgen-prefetch-c6b2-r12-abi-manifest-r2`

Observed compile/runtime markers:

- `ABI_PROBE_COMPILE_PASS`
- `ABI_HOST_PROBE_PASS (no device allocation, no kernel launch)`
- `NEXTGEN_PREFETCH_RESOLVER_ABI_HOST_PREFLIGHT_PASS`
- All five evidence hashes verified by `sha256sum -c`.
- `NO_DEVICE_ACTION=1`.

Observed ABI type sizes and alignments:

| Type | Size | Alignment |
|---|---:|---:|
| `rotating::RuntimeShape` | 80 B | 4 B |
| `rotating::Context` | 352 B | 8 B |
| `rotating::Row` | 1024 B | 128 B |
| `rotating::Event` | 128 B | 128 B |
| `rotating::MappingJournal` | 8320 B | 128 B |
| `rotating::Progress` | 128 B | 128 B |
| `rotating::FinalPost` | 128 B | 128 B |
| `pipeline_ab::Args` | 256 B | 128 B |
| `pipeline_ab::BatchFlag` | 128 B | 128 B |
| `nextgen::NextgenPrefetchArgs` | 192 B | 64 B |
| `nextgen::PrefetchWorkspaceHeader` | 128 B | 128 B |
| `nextgen::PrefetchRequestState` | 128 B | 128 B |
| `KvafExecuteBatchGetKernelArgs` | 112 B | 8 B |
| `KvafBatchGetQueueState` | 64 B | 8 B |
| `KvafBatchGetCoreStatus` | 1216 B | 8 B |
| `KvafBatchGetDirectUrmaEntity` | 192 B | 8 B |

Compile configuration constants:

- `KVIP_OUTPUT_WORKER=1`
- `kResolveCores=3`
- `kFlagCount=16`

The probe reported the exact KVAF Entity tail offsets: `jfc_id=120`, `cq_depth=124`, `cqe_size=128`, `reserved0=132`, `reserved=136`. This confirms the corrected array-member ABI and excludes the nonexistent `registered_base` field.

B16 queue-view results:

| Resolver workers | Prefetch views | Fetch views | Total views | Args bytes |
|---:|---:|---:|---:|---:|
| 1 | 32 | 8 | 40 | 4480 |
| 2 | 32 | 16 | 48 | 5376 |
| 4 | 32 | 32 | 64 | 7168 |

B16 Prefetch Workspace results:

| History | Request-state offset/stride | Bitmap offset/stride | Candidate offset/stride | Total bytes |
|---:|---:|---:|---:|---:|
| 32K | 128 / 128 | 2176 / 4096 | 67712 / 8192 | 198784 |
| 64K | 128 / 128 | 2176 / 8192 | 133248 / 8192 | 264320 |
| 128K | 128 / 128 | 2176 / 16384 | 264320 / 8192 | 395392 |
| 256K | 128 / 128 | 2176 / 32768 | 526464 / 8192 | 657536 |
| 512K | 128 / 128 | 2176 / 65536 | 1050752 / 8192 | 1181824 |

This closes the Host ABI Preflight gate only. It does not allocate device buffers, validate device pointer contents, execute Candidate/Service/Resolver, prove all-resolved Q counts, submit WQEs, or drain CQEs.

Next gate is the full Host Fixture Allocation Manifest and pointer/capacity/alignment preflight. Only after that manifest passes may the All-resolved Pipeline Eager fixture be implemented and launched.


## 11. Critical source audit correction before the full Resolver fixture

The full Pipeline's NoWork fixture must not set `ctx->reservedHot = nullptr`.

1. `nextgen_prefetch_service.cpp::ValidateServiceArgs` explicitly requires non-null `ctx->reservedHot`, along with `rows`, `mapping`, `args`, `locations`, `lruSlots`, `changes` and `changeSlots`.
2. `streaming.cpp::Producer` selects `streamQueries = (ctx->reservedHot != 0)`. Therefore a valid full Pipeline fixture necessarily takes the streaming-query Resolver path.
3. `indexer_vector.h::BeginFinalMetadata` and `EmitFinalClassification` read the resident-valid and reserved-hot metadata when running `FinalizeExternalTopK`.

For the proposed all-resident fixture:
- allocate `ctx->hotValid[B][resident]` and initialize every slot to 1;
- allocate `ctx->reservedHot[B][resident]` and initialize every entry to -1 (unreserved);
- allocate `ctx->mapping[B][history]` and `ctx->lruSlots[B][2048]` with valid backing storage; initialize the LRU list to a valid identity/permutation;
- initialize `ctx->changes` and `ctx->changeSlots` to -1, and `ctx->changeCount[b]` to `kLruSlots=2048`, matching `InitializeTailMappings`;
- keep each Row's pending/error/slot/request/suppressed state zero before the run.

### 11.1 Do not reuse the P0 Candidate-only all-resolved image

The P0 runtime test's `all_resolved` case (in `nextgen_prefetch_p0_device_runtime_test.py`) injects TopK IDs above `resident` and manually supplies non-`UINT32_MAX` Locations. That is a valid isolated Candidate test because it bypasses Finalize classification.

The full Pipeline first calls `FinalizeExternalTopK`, which recomputes `ctx->locations` from Global TopK IDs and the Context residency metadata. It overwrites the manually supplied Location image. A TopK ID above the resident window is therefore not all-resolved unless its mapping/tail state is also valid.

For the first full-pipeline NoWork fixture, use TopK IDs inside the resident range. With B=16, Q=4, K=2048, resident=16384, a deterministic image is:

```text
global_topk_ids[b][q][rank] = q * 2048 + rank
visible_lengths[b][q] = history
```

All IDs are in [0,8192), so they are inside the resident window. With `hotValid=1` and `reservedHot=-1`, Finalize should classify every non-padding TopK entry as resident and Candidate should produce zero candidates. Do not prefill `ctx->locations` as the source of truth; inspect the locations written by the real Finalize kernel.

### 11.2 Service NoWork is not URMA validation

`RunPrefetchServiceKernel` validates the request state and then checks `candidate_count == 0`. It publishes `kTransportFlagNoWork` and returns before the non-empty path validates/uses live Entity, SQ/CQ, doorbell and output fields.

The Resolver still calls `CompletePrefetch`: with `row->pending == 0`, `DrainQueue` returns before dereferencing Entity, but QueueState and primary/spare CoreStatus are read/written. `FinalizeStreaming` also reads the Q3 QueueState and final status storage.

Therefore this test proves the full NoWork control-flow and zero-WQE path only. It does not prove a live URMA Entity, SQ/CQ, doorbell or non-empty WQE path. Keep that distinction in the result name and report.

## 12. Proposed first full-Pipeline fixture parameters

Use the previously exercised A5 geometry as the first controlled case:

| Parameter | Value | Reason |
|---|---:|---|
| Batch | 16 | Required by NextGen Prefetch Service |
| History | 131072 | Existing A5 long-history baseline and supported by the current LIFetch binding |
| Resident | 16384 | Required NextGen resident window |
| Token bytes | 656 | Existing A5 Index transfer geometry |
| Final workers | 4 | Required four-Q publication layout |
| Resolver Fetch workers | 4 | Exercises the maximum 64-view queue matrix |
| Prefetch limit | 2048 | Non-zero maximum capacity; distinguishes NoWork from budget-zero |
| Resolver blocks | 64 | `16*3 + 4*4`, exactly the `32*2` AIV budget |

The three prefetch budget values must agree:
`NextgenPrefetchArgs.prefetch_limit == Context.prefetchLimit == (StreamingArgs.prefetchCount & 0xffff)`.
For this case, `StreamingArgs.prefetchCount = 2048 | (4 << 16)`.

The 64-view NextGen array is 64 * 112 = 7168 bytes. Its 32 queue pairs each need valid backing for two Entity records, two QueueState records, and primary/spare CoreStatus destinations. The minimum pair mapping remains:
- 16 Prefetch pairs: `2*b`;
- 16 Fetch pairs: `32 + 2*(q*4 + lane)`.

The source-derived Index update ABI must be created with the existing `DirectIndexUpdate` contract, not a shortened ad-hoc pointer array: keys are contiguous uint8 `[owner, history, 128]`; scales are float32 `[owner, history]`; addresses and logical IDs are int64 `[owner, history]`; row owners are int32 `[B]`; and the binding contains exactly 28 uint64 words. With `query_inputs=None`, words 20..23 remain zero and OutputWorker's optional logical-output path is disabled. The status pointer (word 6), address stride (word 7), row-owner pointer (word 9), hot-valid pointer (word 16), history/resident (words 24/25), and change-count pointer (word 26) must still be correct.

Do not launch yet. First create and run a device-allocation-only fixture preflight that records every buffer's pointer, capacity, alignment, owner, initialization pattern and alias relationships. It must not call Finalize, Candidate, Service, Resolver or any kernel. Only after this preflight passes should the All-resolved Eager launch be added.
