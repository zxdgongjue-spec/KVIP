#!/usr/bin/env python3
"""Static source contract for the P0-C6B-1 NextGen Prefetch Service build."""
from pathlib import Path
import re
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
base = root / "csrc/operators/lightning_indexer_with_fetch"
service_path = base / "op_kernel/nextgen_prefetch_service.cpp"
cmake_path = base / "CMakeLists.txt"
host_runner_path = root / "tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_host_tests.sh"
device_runner_path = root / "tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_device_build.sh"

service = service_path.read_text(encoding="utf-8")
candidate_path = base / "op_kernel/nextgen_prefetch_candidate.cpp"
candidate = candidate_path.read_text(encoding="utf-8")
cmake = cmake_path.read_text(encoding="utf-8")
host_runner = host_runner_path.read_text(encoding="utf-8")
device_runner = device_runner_path.read_text(encoding="utf-8")

submit_at = service.index("rotating::SubmitBatchedJobs")
submit_end = service.index(");", submit_at)
submit_call = service[submit_at:submit_end + 2]
service_target_at = cmake.index("ascendc_library(nextgen_prefetch_service_kernel STATIC")
service_target_end = cmake.index("add_library(nextgen_host_planner OBJECT", service_target_at)
service_target = cmake[service_target_at:service_target_end]

checks = {
    "CandidateIds base points to the complete B16 matrix":
        "workspace + header->candidate_ids_offset);" in service
        and "candidate_ids_base" in service,
    "SubmitBatchedJobs receives the matrix base, not a pre-offset request slice":
        "candidate_ids_base" in submit_call and "candidates" not in submit_call,
    "Submit jobsStride remains expressed in uint32 elements":
        "header->candidate_ids_stride_bytes / sizeof(uint32_t)" in service,
    "BatchBuild remains responsible for Row.pending":
        re.search(r"\brow->pending\s*=", service) is None,
    "Service does not reuse legacy per-window admission":
        "ctx->windowLimit" not in service,
    "Service validates the exact KVAF Direct-URMA Entity magic":
        "kServiceEntityMagic = 0x4b564155U" in service
        and "entity_magic != kServiceEntityMagic" in service,
    "Service pins the KVAF SQ depth used by its WQE ring mask":
        "kServiceSqDepthWqebbs = 1U << 15" in service
        and "sq_depth != kServiceSqDepthWqebbs" in service,
    "Service validates the CQE probe stride":
        "kServiceCqeProbeBytes = 32U" in service
        and "cqe_size < kServiceCqeProbeBytes" in service,
    "Service validates the remote and local token registration fields":
        all(x in service for x in (
            "!remote_host_ddr_address", "remote_host_ddr_size < args->token_bytes",
            "!remote_token_id", "!remote_token_value", "!local_token_id",
            "!registered_base", "remote_host_ddr_size > UINT64_MAX - registered_base",
            "local_hbm_size < args->token_bytes",
        )),
    "Service rejects poisoned KVAF queues before submission":
        "queue_poisoned != 0U" in service,
    "CMake compiles the independent Service kernel":
        "op_kernel/nextgen_prefetch_service.cpp" in service_target
        and "ascendc_compile_options(nextgen_prefetch_service_kernel PRIVATE" in service_target,
    "Service target uses the same verified B16 posting configuration":
        "-DV9_BATCH_POST=2" in service_target
        and "-mllvm -user-reserved-ub-size=223232" in service_target,
    "Service kernel is a dependency of the v9 bridge build":
        "nextgen_prefetch_service_kernel" in cmake[cmake.rfind("target_link_libraries(v9_bridge PRIVATE"):],
    "Host test runner executes this contract":
        "nextgen_prefetch_service_contract_test.py" in host_runner
        and "NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS" in host_runner,
    "A5 device runner requires the Service kernel artifact":
        "*nextgen_prefetch_service*" in device_runner
        and 'grep -F "nextgen_prefetch_service"' in device_runner,
    "A5 device runner hashes the Service source":
        "op_kernel/nextgen_prefetch_service.cpp" in device_runner,
    "Candidate CANN GM bypass reads cast away const only at the read API boundary":
        "const_cast<__gm__ uint32_t*>(visible_lengths + q)" in candidate
        and "const_cast<__gm__ uint32_t*>(visible_lengths + query)" in candidate,
}

for name, passed in checks.items():
    require(passed, name)
    print(f"PASS {name}")

print("NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS")
