#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Static source-contract checks for NextGen Prefetch cache visibility."""

from pathlib import Path
import re
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(f"CACHE_VISIBILITY_CONTRACT_FAILED: {message}")


root = Path(sys.argv[1]).resolve()
streaming_path = (
    root
    / "csrc/operators/lightning_indexer_with_fetch/op_kernel/streaming.cpp"
)
stage_path = (
    root
    / "csrc/operators/lightning_indexer_with_fetch/op_kernel/nextgen_stage_status.h"
)
launch_path = (
    root
    / "csrc/operators/lightning_indexer_with_fetch/op_host/nextgen_launch.cpp"
)
workspace_path = root / "python/kvip/operators/lifetch/workspace.py"

streaming = streaming_path.read_text(encoding="utf-8")
stage = stage_path.read_text(encoding="utf-8")
launch = launch_path.read_text(encoding="utf-8")
workspace = workspace_path.read_text(encoding="utf-8")

producer_start = streaming.find("__aicore__ inline void Producer(")
require(producer_start >= 0, "Producer() declaration not found")
producer_end = streaming.find(" TPipe pipe;", producer_start)
require(producer_end > producer_start, "Producer() error-path boundary not found")
producer_body = streaming[producer_start:producer_end]

error_match = re.search(
    r"if\\s*\\(inputError\\)\\s*\\{(?P<body>.*?)return;\\s*\\}",
    producer_body,
    flags=re.DOTALL,
)
require(error_match is not None, "Producer inputError branch not found")
error_body = error_match.group("body")

count_store = "WriteGmByPassDCache<uint32_t>(count,kLruSlots);"
status_clean = (
    "CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(status),128);"
)
publish_barrier = "DataSyncBarrier<MemDsbT::DDR>();"

require(count_store in error_body,
        "changeCount error path must bypass DCache")
require(
    not re.search(r"\bcount\s*\[\s*0\s*\]\s*=", error_body),
    "changeCount error path still contains a normal scalar store",
)
require(
    not re.search(
        r"CleanCacheLines\s*\([^;]*\bcount\b",
        error_body,
        flags=re.DOTALL,
    ),
    "changeCount error path must not DCCI its shared packed cache line",
)
require(status_clean in error_body, "rowStatus publication clean is missing")
require(publish_barrier in error_body, "DDR publication barrier is missing")
require(
    error_body.index(count_store)
    < error_body.index(status_clean)
    < error_body.index(publish_barrier)
    < error_body.index("for(uint32_t q=0;q<kFlagCount"),
    "count/status must become visible before error-ready flags are published",
)
require(
    streaming.count(
        "asc_stcg(reinterpret_cast<__gm__ uint32_t*>(ctx->changeCount)+b"
    ) >= 2,
    "normal Resolver changeCount writers no longer use asc_stcg",
)
print("CHANGE_COUNT_BYPASS_WRITE_PASS")

require(
    re.search(
        r"const\s+uint32_t\s+epoch\s*=\s*"
        r"ReadGmByPassDCache<uint32_t>\(p\)\s*;",
        stage,
    )
    is not None,
    "StageStatus expected_epoch must be read through the DCache-bypass API",
)
payload_write = "WriteGmByPassDCache<uint32_t>(p + 5, error);"
published_write = "WriteGmByPassDCache<uint32_t>(p + 1, epoch);"
require(payload_write in stage, "StageStatus payload publication changed")
require(published_write in stage, "StageStatus published_epoch write missing")
barriers = [m.start() for m in re.finditer(re.escape(publish_barrier), stage)]
require(len(barriers) >= 2, "StageStatus requires payload and epoch barriers")
require(
    stage.index(payload_write) < barriers[0]
    < stage.index(published_write) < barriers[1],
    "StageStatus must publish payload, barrier, epoch, barrier",
)
require("static_assert(sizeof(StageLaneStatus) == 64" in stage,
        "StageLaneStatus 64-byte ABI changed")
require("static_assert(alignof(StageLaneStatus) == 64" in stage,
        "StageLaneStatus alignment ABI changed")

require("status[lane].expected_epoch = expected_epoch;" in launch,
        "Host StageStatus initialization no longer writes expected_epoch")
require("ACL_MEMCPY_HOST_TO_DEVICE" in launch,
        "StageStatus H2D staging contract changed")
print("STAGE_STATUS_EPOCH_BYPASS_READ_PASS")

require("change_count=(batch,)" in workspace,
        "change_count workspace shape changed; P0 fix must preserve ABI")
print("CACHE_VISIBILITY_ABI_UNCHANGED_PASS")
print("NEXTGEN_CACHE_VISIBILITY_CONTRACT_PASS")
