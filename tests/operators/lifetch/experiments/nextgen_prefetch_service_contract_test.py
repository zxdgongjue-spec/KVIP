#!/usr/bin/env python3
"""Static source contract for the independent NextGen Prefetch submit Service."""
from pathlib import Path
import re
import sys

def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)

root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
base = root / "csrc/operators/lightning_indexer_with_fetch"
service_path = base / "op_kernel/nextgen_prefetch_service.cpp"
launch_path = base / "op_host/nextgen_launch.cpp"
cmake_path = base / "CMakeLists.txt"
host_runner_path = root / "tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_host_tests.sh"
device_runner_path = root / "tests/operators/lifetch/experiments/run_nextgen_prefetch_p0_device_build.sh"

service = service_path.read_text(encoding="utf-8")
launch = launch_path.read_text(encoding="utf-8")
service_flat = " ".join(service.split())
candidate = (base / "op_kernel/nextgen_prefetch_candidate.cpp").read_text(encoding="utf-8")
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
        re.search(r"\brow->pending\s*=", service) is None
        and "rotating::SubmitBatchedJobs" in service,
    "Service does not reuse legacy per-window admission":
        "ctx->windowLimit" not in service,
    "Service validates KVAF V1 Entity magic/version":
        "entity_magic != kvaf_device::kEntityMagic" in service
        and "entity_version != kvaf_device::kEntityVersion" in service
        and "KVAF_AIV_DIRECT_URMA_ENTITY_VERSION" not in service,
    "Service uses the KVAF SQ depth ABI constant":
        "kServiceSqDepthWqebbs = kvaf_device::kSqDepthWqebbs" in service
        and "sq_depth != kServiceSqDepthWqebbs" in service,
    "Service uses the KVAF CQE probe ABI constant":
        "kServiceCqeProbeBytes = kvaf_device::kCqeProbeBytes" in service
        and "cqe_size < kServiceCqeProbeBytes" in service,
    "Service validates KVAF V1 remote/local registration fields":
        all(x in service_flat for x in (
            "!remote_host_ddr_address",
            "remote_host_ddr_size < args->token_bytes",
            "remote_host_ddr_size > UINT64_MAX - remote_host_ddr_address",
            "!remote_token_id", "!remote_token_value", "!local_token_id",
            "local_hbm_size < args->token_bytes",
        )),
    "Service rejects token-address base addition overflow":
        "address_offset > UINT64_MAX - ctx->tokenAddresses" in service_flat,
    "Service validates the complete token-address table interval":
        "addresses > UINT64_MAX - address_table_bytes" in service_flat,
    "Service validates the complete output address interval":
        "required_output_bytes > UINT64_MAX - output_base" in service_flat,
    "Service rejects poisoned KVAF queues before submission":
        "queue_poisoned != 0U" in service,
    "CMake compiles the independent Service kernel":
        "op_kernel/nextgen_prefetch_service.cpp" in service_target
        and "ascendc_compile_options(nextgen_prefetch_service_kernel PRIVATE" in service_target,
    "Service device-only headers are excluded from Host Bisheng compilation":
        service.index('#include "kernel_operator.h"') <
            service.index("#if defined(__CCE_AICORE__)")
        and all(
            service.index(f'#include "{header}"') >
                service.index("#if defined(__CCE_AICORE__)")
            for header in (
                "context.h",
                "pipeline_types.h",
                "nextgen_prefetch_abi.h",
                "kvaf_batch_get_device.h",
                "simt_api/asc_simt.h",
                "simt_api/device_atomic_functions.h",
                "simt_api/device_sync_functions.h",
                "simt_api/device_functions.h",
                "prefetch.h",
            )
        )
        and service.rfind("#endif  // defined(__CCE_AICORE__)") <
            service.index('extern "C" __global__ __aicore__ void v9_nextgen_prefetch_service_kernel'),
    "AscendC CMake root is configurable for isolated CANN overlay builds":
        'KVIP_ASCENDC_CMAKE_ROOT' in cmake
        and 'CACHE PATH "AscendC CMake module root"' in cmake
        and 'if(NOT EXISTS "${KVIP_ASCENDC_CMAKE_ROOT}/ascendc.cmake")' in cmake
        and 'include("${KVIP_ASCENDC_CMAKE_ROOT}/ascendc.cmake")' in cmake,
    "Service target uses the verified B16 posting configuration":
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
    "Service uses non-deprecated CANN GM bypass API":
        "ReadGmBypassDCache" in service
        and "ReadGmByPassDCache" not in service,
    "Service const-casts only the read-only Workspace status field":
        "const_cast<__gm__ uint32_t*>(&header->validation_status)" in service,
    "Service does not reference absent KVAF V1 registered_base":
        "registered_base" not in service,
    "Service target does not enable V2 registered-base extension":
        "KVIP_KVAF_URMA_REGISTERED_BASE" not in service_target,
    "Candidate CANN GM bypass reads cast away const only at the read API boundary":
        "const_cast<__gm__ uint32_t*>(visible_lengths + q)" in candidate
        and "const_cast<__gm__ uint32_t*>(visible_lengths + query)" in candidate,
    "Host Service Launch uses the generated CANN ABI declaration":
        re.search(
            r'extern "C" uint32_t\s+'
            r'aclrtlaunch_v9_nextgen_prefetch_service_kernel\s*\('
            r'\s*uint32_t\s*,\s*void\s*\*,\s*void\s*\*,\s*void\s*\*\s*\)\s*;',
            launch) is not None,
    "Host Service Launch uses the fixed B16 grid":
        "constexpr uint32_t kServiceBlocks = 16U;" in launch
        and re.search(
            r'kServiceBlocks\s*,\s*stream\s*,\s*'
            r'device_prefetch_args\s*,\s*finalize_bindings',
            launch) is not None,
    "Host Service Launch validates required pointers and alignment":
        "kvip_nextgen_prefetch_service_launch(" in launch
        and "!device_prefetch_args" in launch
        and "!finalize_bindings" in launch
        and "!stream" in launch
        and "alignof(nextgen::NextgenPrefetchArgs)" in launch
        and "alignof(uint64_t)" in launch,
    "Host Service Launch preserves stream ordering without synchronization":
        "return aclrtlaunch_v9_nextgen_prefetch_service_kernel(" in launch
        and "aclrtSynchronizeStream" not in launch
        and "aclrtSynchronizeDevice" not in launch,
}
for name, passed in checks.items():
    require(passed, name)
    print(f"PASS {name}")
print("NEXTGEN_PREFETCH_SERVICE_CONTRACT_PASS")
