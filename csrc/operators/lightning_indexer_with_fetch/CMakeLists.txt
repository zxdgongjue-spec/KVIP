cmake_minimum_required(VERSION 3.16)
project(kvip_lifetch LANGUAGES C CXX)
set(CMAKE_BUILD_TYPE Release)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
set(RUN_MODE npu CACHE STRING "NPU build")
set(SOC_VERSION Ascend950PR_9599 CACHE STRING "Target SoC, not runtime device ordinal")
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann CACHE PATH "CANN installation")
set(KVAF_INCLUDE "" CACHE PATH "KVAF device interface headers")
if(NOT EXISTS "${KVAF_INCLUDE}/kvaf_batch_get_device.h")
  message(FATAL_ERROR "Set KVAF_INCLUDE to the patched KVAF aiv_batch_get/include directory")
endif()
set(KVIP_FUSE_QUERY_WORK ON)
set(KVIP_ASCENDC_CMAKE_ROOT
    "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake"
    CACHE PATH "AscendC CMake module root")

if(NOT EXISTS "${KVIP_ASCENDC_CMAKE_ROOT}/ascendc.cmake")
    message(FATAL_ERROR
        "Invalid KVIP_ASCENDC_CMAKE_ROOT: "
        "${KVIP_ASCENDC_CMAKE_ROOT}")
endif()

include("${KVIP_ASCENDC_CMAKE_ROOT}/ascendc.cmake")
set(KVIP_OUTPUT_WORKER ON)
if(KVIP_OUTPUT_WORKER AND NOT KVIP_FUSE_QUERY_WORK)
  message(FATAL_ERROR "KVIP_OUTPUT_WORKER requires KVIP_FUSE_QUERY_WORK")
endif()
set(_base "${CMAKE_CURRENT_SOURCE_DIR}")
ascendc_library(v9_kernel STATIC op_kernel/indexer.cpp op_kernel/lifecycle.cpp op_kernel/streaming.cpp)
ascendc_include_directories(v9_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel
  ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/indexer ${KVAF_INCLUDE}
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
ascendc_compile_options(v9_kernel PRIVATE -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=$<BOOL:${KVIP_OUTPUT_WORKER}> -DKVIP_FUSE_QUERY_WORK=$<BOOL:${KVIP_FUSE_QUERY_WORK}> -O2 -g --cce-auto-sync=off
  -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
  -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0 -DV9_INTERMEDIATE_PROFILING=0
  -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0 -DROTATION_PUBLISH_TILES=1)
add_library(v9_bridge SHARED op_host/launch.cpp)
target_include_directories(v9_bridge PRIVATE ${KVAF_INCLUDE} ${CMAKE_CURRENT_SOURCE_DIR}/include ${_base}/include)
target_compile_definitions(v9_bridge PRIVATE KVIP_OUTPUT_WORKER=$<BOOL:${KVIP_OUTPUT_WORKER}>)
target_link_libraries(v9_bridge PRIVATE v9_kernel host_intf_pub ascendcl)

# Independent compile options preserve the retained four-AIV terminal code.
ascendc_library(parallel_terminal_kernel STATIC op_kernel/terminal/kernel.cpp)
ascendc_include_directories(parallel_terminal_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include
  ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel ${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/indexer
  ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
ascendc_compile_options(parallel_terminal_kernel PRIVATE -DKVIP_PARALLEL_TERMINAL=1
  -O2 -g --cce-auto-sync=off -mllvm -user-reserved-ub-size=223232
  -DV9_USER_UB_BYTES=223232 -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1
  -DV9_SIMULATION=0 -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DROTATION_PUBLISH_TILES=1)
target_link_libraries(v9_bridge PRIVATE parallel_terminal_kernel)
# NextGen V4-C2 unified, opt-in build. Generic LI and SequenceSplit remain
# the default path; no NextGen source is compiled unless explicitly enabled.
option(KVIP_ENABLE_NEXTGEN_DYNAMIC "Build the unified NextGen Score/TopK/Finalizer path" OFF)
if(KVIP_ENABLE_NEXTGEN_DYNAMIC)
  # The Prefetch ABI uses C++17 type-traits and over-aligned POD assertions.
  set_target_properties(v9_bridge PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)

  # V2 Score requires a scoreOnly-specific QScale release lifetime. Generate
  # a private include overlay; never patch the production indexer_vector.h.
  set(_nextgen_score_fix_dir "${CMAKE_CURRENT_BINARY_DIR}/nextgen_score_include")
  file(MAKE_DIRECTORY "${_nextgen_score_fix_dir}")
  file(READ "${_base}/op_kernel/indexer/indexer_vector.h" _nextgen_vec_orig)
  set(_nextgen_old_release [=[
#if !V9_UBMEM
    if (info.LoadQuery()) {
#else
    if (info.isFirstS2InnerLoop) {
#endif
        SetFlag<HardEvent::V_MTE2>(VEC1_V_MTE2_EVENT_QSCALE + qScalepingpong);
    }]=])
  set(_nextgen_new_release [=[
#if !V9_UBMEM
    if (scoreOnly ? info.ReleaseQuery() : info.LoadQuery()) {
#else
    if (info.isFirstS2InnerLoop) {
#endif
        SetFlag<HardEvent::V_MTE2>(VEC1_V_MTE2_EVENT_QSCALE + qScalepingpong);
    }]=])
  string(FIND "${_nextgen_vec_orig}" "${_nextgen_old_release}" _nextgen_anchor)
  if(_nextgen_anchor EQUAL -1)
    message(FATAL_ERROR "NextGen Score QScale release anchor missing; refusing an unreviewed source overlay")
  endif()
  string(REPLACE "${_nextgen_old_release}" "${_nextgen_new_release}"
    _nextgen_vec_fixed "${_nextgen_vec_orig}")
  if(_nextgen_vec_fixed STREQUAL _nextgen_vec_orig)
    message(FATAL_ERROR "NextGen Score QScale source overlay was not applied")
  endif()
  file(WRITE "${_nextgen_score_fix_dir}/indexer_vector.h" "${_nextgen_vec_fixed}")

  ascendc_library(nextgen_score_kernel STATIC
    experiments/nextgen_v2_score_queue/b16_score_queue.cpp)
  ascendc_include_directories(nextgen_score_kernel PRIVATE
    ${_nextgen_score_fix_dir}
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_score_kernel PRIVATE
    -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DKVIP_FUSE_QUERY_WORK=1
    -DKVIP_URMA_WINDOW_LI=1 -DV9_UBMEM=0
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0 -DV9_INTERMEDIATE_PROFILING=0
    -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0
    -DROTATION_PUBLISH_TILES=1)

  ascendc_library(nextgen_local_topk_kernel STATIC
    experiments/nextgen_v3_local_topk/b16_local_topk.cpp)
  ascendc_include_directories(nextgen_local_topk_kernel PRIVATE
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_local_topk_kernel PRIVATE
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_RESOLVER_COMPARE=0 -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0
    -DV9_INTERMEDIATE_PROFILING=0 -DV9_BATCH_POST=2 -DSIM_Q=4
    -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0 -DROTATION_PUBLISH_TILES=1
    -DV9_S2_SCORE_PROBE=0 -DV9_S2_SCORE_CORES=1)

  ascendc_library(nextgen_global_topk_kernel STATIC
    experiments/nextgen_v3_global_topk/b16_global_topk.cpp)
  ascendc_include_directories(nextgen_global_topk_kernel PRIVATE
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_global_topk_kernel PRIVATE
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_RESOLVER_COMPARE=0 -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0
    -DV9_INTERMEDIATE_PROFILING=0 -DV9_BATCH_POST=2 -DSIM_Q=4
    -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0 -DROTATION_PUBLISH_TILES=1
    -DV9_S2_SCORE_PROBE=0 -DV9_S2_SCORE_CORES=1)

  ascendc_library(nextgen_finalize_kernel STATIC op_kernel/nextgen_finalize.cpp)
  ascendc_include_directories(nextgen_finalize_kernel PRIVATE
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_finalize_kernel PRIVATE
    -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DKVIP_FUSE_QUERY_WORK=1
    -DKVIP_URMA_WINDOW_LI=1 -DV9_UBMEM=0 -DKVIP_ENABLE_NEXTGEN_DYNAMIC=1
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0 -DV9_INTERMEDIATE_PROFILING=0
    -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0
    -DROTATION_PUBLISH_TILES=1)

  # P0-B: independent candidate collection after FinalizeExternalTopK.
  # This kernel only reads the raw Global TopK and finalized ctx->locations;
  # it does not submit WQEs or modify the production mapping.
  ascendc_library(nextgen_prefetch_candidate_kernel STATIC
    op_kernel/nextgen_prefetch_candidate.cpp)
  ascendc_include_directories(nextgen_prefetch_candidate_kernel PRIVATE
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_prefetch_candidate_kernel PRIVATE
    -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DKVIP_FUSE_QUERY_WORK=1
    -DKVIP_URMA_WINDOW_LI=1 -DV9_UBMEM=0 -DKVIP_ENABLE_NEXTGEN_DYNAMIC=1
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0 -DV9_INTERMEDIATE_PROFILING=0
    -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0
    -DROTATION_PUBLISH_TILES=1)

  # P0-C6B-1: compile the independent NextGen submit Service separately.
  # The Host launch API and CQ state bridge are intentionally added in C6B-2.
  ascendc_library(nextgen_prefetch_service_kernel STATIC
    op_kernel/nextgen_prefetch_service.cpp)
  ascendc_include_directories(nextgen_prefetch_service_kernel PRIVATE
    ${_base}/include ${_base}/op_kernel ${_base}/op_kernel/indexer
    ${KVAF_INCLUDE} ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
  ascendc_compile_options(nextgen_prefetch_service_kernel PRIVATE
    -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DKVIP_FUSE_QUERY_WORK=1
    -DKVIP_URMA_WINDOW_LI=1 -DV9_UBMEM=0 -DKVIP_ENABLE_NEXTGEN_DYNAMIC=1
    -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232 -DV9_USER_UB_BYTES=223232
    -DV9_PARTIAL_SCAN_SIMD=1 -DV9_PROBE_EPOCH=0 -DV9_INTERMEDIATE_PROFILING=0
    -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1 -DV9_SIMULATION=0
    -DROTATION_PUBLISH_TILES=1)

  # Host-only planner and checked DevicePlan packer use normal C++ compilation.
  add_library(nextgen_host_planner OBJECT
    op_host/nextgen/mtp_planner.cpp op_host/nextgen/device_plan.cpp)
  set_target_properties(nextgen_host_planner PROPERTIES
    CXX_STANDARD 17 CXX_STANDARD_REQUIRED YES CXX_EXTENSIONS OFF)
  target_compile_options(nextgen_host_planner PRIVATE
    -O3 -ffp-contract=off -Wall -Wextra -Werror)

  target_include_directories(v9_bridge PRIVATE
    ${ASCEND_CANN_PACKAGE_PATH}/include)
  target_sources(v9_bridge PRIVATE
    $<TARGET_OBJECTS:nextgen_host_planner>
    op_host/nextgen_launch.cpp)
  target_compile_definitions(v9_bridge PRIVATE KVIP_ENABLE_NEXTGEN_DYNAMIC=1)
  target_link_libraries(v9_bridge PRIVATE
    nextgen_score_kernel
    nextgen_local_topk_kernel
    nextgen_global_topk_kernel
    nextgen_finalize_kernel
    nextgen_prefetch_candidate_kernel
    nextgen_prefetch_service_kernel)
endif()
