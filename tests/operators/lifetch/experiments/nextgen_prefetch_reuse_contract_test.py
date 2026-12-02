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

print("NEXTGEN_PREFETCH_REUSE_P1_SOURCE_CONTRACT_PASS")
