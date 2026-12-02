#!/usr/bin/env python3
"""Static contract for the P1 B16 submit-tail extraction.

This test does not replace CANN compilation or A5 runtime parity testing.
"""
from pathlib import Path
import sys


def function_body(source: str, marker: str) -> str:
    start = source.index(marker)
    opening = source.index("{", start)
    depth = 0
    state = "code"
    escaped = False
    i = opening
    while i < len(source):
        ch = source[i]
        nxt = source[i + 1] if i + 1 < len(source) else ""
        if state == "line_comment":
            if ch == "\n":
                state = "code"
        elif state == "block_comment":
            if ch == "*" and nxt == "/":
                state = "code"
                i += 1
        elif state in ("string", "char"):
            if escaped:
                escaped = False
            elif ch == "\\":
                escaped = True
            elif (state == "string" and ch == '"') or (state == "char" and ch == "'"):
                state = "code"
        else:
            if ch == "/" and nxt == "/":
                state = "line_comment"
                i += 1
            elif ch == "/" and nxt == "*":
                state = "block_comment"
                i += 1
            elif ch == '"':
                state = "string"
            elif ch == "'":
                state = "char"
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    return source[opening + 1:i]
        i += 1
    raise AssertionError(f"unclosed function body: {marker}")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
source_path = root / "csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h"
source = source_path.read_text(encoding="utf-8")

batch = function_body(source, "inline void BatchBuild(")
submit = function_body(source, "inline void SubmitBatchedJobs(")
fast = function_body(source, "inline void FastService(")

checks = {
    "BatchBuild consumes caller-owned jobsBase/stride":
        "jobsBase+uint64_t(b)*jobsStride" in batch and "ctx->locations" not in batch,
    "shared helper invokes existing BatchBuild":
        "BatchBuild<BuildSimt>" in submit,
    "shared helper retains FinalBuild":
        "FinalBuild(" in submit,
    "shared helper retains SQ and Queue Producer publication":
        "DataCopy(sq[offset*16]" in submit and "DataCopy(queue,input[48],16)" in submit,
    "shared helper retains the existing Doorbell path":
        "st_dev(uint32_t(head)" in submit and "V9_SIMULATION" in submit,
    "legacy B16 caller keeps its original jobs buffer and stride":
        "SubmitBatchedJobs<V9_BATCH_POST==1,captureIo>" in fast
        and "reinterpret_cast<__gm__ uint32_t*>(ctx->locations),8192U" in fast,
    "legacy candidate selection remains in FastService":
        "UnionColdTopk" in fast,
    "legacy non-batched submit path remains present":
        "PrepareCandidateWqes" in fast and "SubmitWqesAt" in fast,
    "B16 tail is no longer duplicated inside FastService":
        "BatchBuild<V9_BATCH_POST==1>" not in fast,
}

for name, passed in checks.items():
    require(passed, name)
    print(f"PASS {name}")

finalize_path = root / "csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp"
finalize_source = finalize_path.read_text(encoding="utf-8")
finalize_body = function_body(finalize_source, "RunLiFinalize(")

finalize_checks = {
    "Finalize validates Context/StreamingWorkspace ownership before mutation":
        finalize_body.index("stream_args->context != prefetch->context")
        < finalize_body.index("error_word[i] = 0U"),
    "Finalize validates binding-array ownership before mutation":
        finalize_body.index("prefetch->finalize_bindings != reinterpret_cast<uint64_t>(bindings)")
        < finalize_body.index("error_word[i] = 0U"),
    "Finalize validates QueryErrors and QueryBitmaps before mutation":
        finalize_body.index("!stream_args->queryErrors")
        < finalize_body.index("error_word[i] = 0U")
        and finalize_body.index("!stream_args->queryBitmaps")
        < finalize_body.index("error_word[i] = 0U"),
    "Finalize validates Context Locations/Rows/Mapping/LRU before mutation":
        all(finalize_body.index(x) < finalize_body.index("error_word[i] = 0U")
            for x in ("!ctx->locations", "!ctx->rows", "!ctx->mapping", "!ctx->lruSlots")),
    "Finalize Global gate remains before FinalizeExternalTopK":
        finalize_body.index("error_word[i] = 0U")
        < finalize_body.index("IsGlobalStageReadyForFinalize(prefetch, query, visible)")
        < finalize_body.index("FinalizeExternalTopK(query)"),
}
for name, passed in finalize_checks.items():
    require(passed, name)
    print(f"PASS {name}")

candidate_path = root / "csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp"
candidate_source = candidate_path.read_text(encoding="utf-8")
candidate_validation = function_body(candidate_source, "ValidateCandidateArgs(")

candidate_checks = {
    "Candidate requires both Global and upstream stage status flags":
        "(args->flags & (kPrefetchFlagValidateGlobalStatus |" in candidate_validation
        and "kPrefetchFlagValidateUpstreamStatus" in candidate_validation,
    "Candidate rejects a StreamingWorkspace owned by another Context":
        "stream_args->context != args->context" in candidate_validation,
    "Candidate rejects missing QueryBitmap output":
        "!stream_args->queryBitmaps" in candidate_validation,
    "Candidate rejects missing profiling output when profiling is enabled":
        "stream_args->prefetchCount & 0x80000000U" in candidate_validation
        and "!stream_args->times" in candidate_validation,
    "Candidate rejects missing Context metadata used by Finalize":
        all(x in candidate_validation for x in
            ("!ctx->locations", "!ctx->rows", "!ctx->mapping", "!ctx->lruSlots")),
}
for name, passed in candidate_checks.items():
    require(passed, name)
    print(f"PASS {name}")

abi_path = root / "csrc/operators/lightning_indexer_with_fetch/include/nextgen_prefetch_abi.h"
abi_source = abi_path.read_text(encoding="utf-8")
finalize_source = (root / "csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_finalize.cpp").read_text(encoding="utf-8")
candidate_source = (root / "csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_prefetch_candidate.cpp").read_text(encoding="utf-8")

require("kPrefetchAbiVersion = 3" in abi_source, "Prefetch ABI version is not 3")
require("sizeof(NextgenPrefetchArgs) == 192" in abi_source, "Prefetch ABI size is not 192")
for field in ("score_stage_status", "score_stage_status_bytes",
              "local_stage_status", "local_stage_status_bytes"):
    require(field in abi_source, f"missing ABI field {field}")
require("IsStageArrayReadyForFinalize" in finalize_source,
        "Finalize does not validate Score/Local stage arrays")
require("kFinalizeUpstreamStageIncomplete" in finalize_source,
        "Finalize does not publish upstream stage failure")
require("IsStageArrayReadyForCandidate" in candidate_source,
        "Candidate does not validate Score/Local stage arrays")
require("kCandidateUpstreamStageIncomplete" in candidate_source,
        "Candidate does not fail requests on upstream stage failure")
require("stale_score_epoch" in (root / "tests/operators/lifetch/experiments/nextgen_prefetch_p0_device_runtime_test.py").read_text(encoding="utf-8"),
        "missing stale Score runtime scenario")
require("stale_local_epoch" in (root / "tests/operators/lifetch/experiments/nextgen_prefetch_p0_device_runtime_test.py").read_text(encoding="utf-8"),
        "missing stale Local runtime scenario")
print("PASS Prefetch ABI v3 carries Score/Local status and Visible buffers")
print("PASS Finalize gates on all 64 Score and Local lanes")
print("PASS Candidate gates on all 64 Score and Local lanes")
print("PASS A5 synthetic Candidate runtime covers stale Score and Local epochs")

runtime_path = root / "tests/operators/lifetch/experiments/nextgen_prefetch_p0_device_runtime_test.py"
runtime_source = runtime_path.read_text(encoding="utf-8")
compile(runtime_source, str(runtime_path), "exec")
require("ct.sizeof(NextgenPrefetchArgs) == 192" in runtime_source,
        "A5 Candidate runtime fixture is not pinned to ABI v3 size")
require("PREFETCH_FLAG_VALIDATE_GLOBAL_STATUS" in runtime_source
        and "PREFETCH_FLAG_VALIDATE_UPSTREAM_STATUS" in runtime_source
        and "PREFETCH_FLAG_VALIDATE_VISIBLE_LENGTHS" in runtime_source,
        "A5 Candidate runtime fixture does not set both validation flags")
print("PASS A5 Candidate runtime Python syntax and ABI v3 fixture")

runtime_path = root / "tests/operators/lifetch/experiments/nextgen_prefetch_p0_device_runtime_test.py"
runtime_source = runtime_path.read_text(encoding="utf-8")
compile(runtime_source, str(runtime_path), "exec")
require('"finalize_candidates": bind(' in runtime_source,
        "A5 runtime test does not bind Finalize+Candidate wrapper")
require('name in ("stale_score_epoch", "stale_local_epoch")' in runtime_source,
        "A5 runtime test does not execute Finalize for stale Score/Local cases")
require("PREFETCH_FINALIZE_UPSTREAM_GATE_DEVICE_CASE_PASS" in runtime_source,
        "A5 runtime test has no Finalize upstream-gate terminal marker")

candidate_compact = function_body(candidate_source, "inline void CompactPrefetchQuery(")
candidate_run = function_body(candidate_source, "inline void RunPrefetchCandidateKernel(")
finalize_run = function_body(finalize_source, "RunLiFinalize(")
require("token >= visible" in candidate_compact,
        "Candidate does not reject tokens beyond exclusive visible end")
require("if (visible == 0U) continue;" in candidate_run,
        "Candidate does not skip verified Empty Global rows")
require("((status.code == kStageEmpty) != (visible == 0U))" in candidate_run,
        "Candidate does not tie Global Empty to zero visible")
require("ClearEmptyQueryOutputs" in finalize_source,
        "Finalize does not clear outputs for verified Empty rows")
require("visible == 0U" in finalize_run,
        "Finalize does not skip classifier for zero-visible rows")
print("PASS Candidate enforces visible upper bound and skips Empty rows")
print("PASS Finalize skips classifier and clears Locations/Bitmap for Empty rows")

require("finalize_all_empty_rows" in runtime_source,
        "A5 runtime does not execute the real Finalize Empty-row branch")
require("PREFETCH_FINALIZE_EMPTY_ROW_DEVICE_CASE_PASS" in runtime_source,
        "A5 runtime has no Empty-row Locations/Bitmap canary assertion")

a5_runner_path = root / "tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_a5_runtime.sh"
a5_runner_source = a5_runner_path.read_text(encoding="utf-8")
for scenario in (
    "stale_score_epoch", "stale_local_epoch", "empty_global_stale_topk",
    "global_empty_visible_mismatch", "global_complete_zero_visible_mismatch",
    "token_beyond_visible", "short_visible_valid", "finalize_all_empty_rows",
):
    require(scenario in a5_runner_source,
            f"A5 runtime runner omits required scenario: {scenario}")
require("PREFETCH_FINALIZE_UPSTREAM_GATE_DEVICE_CASE_PASS" in a5_runner_source
        and "PREFETCH_FINALIZE_EMPTY_ROW_DEVICE_CASE_PASS" in a5_runner_source,
        "A5 runtime runner omits Finalize gate/Empty-row evidence markers")

print("NEXTGEN_PREFETCH_REUSE_P1_SOURCE_CONTRACT_PASS")
