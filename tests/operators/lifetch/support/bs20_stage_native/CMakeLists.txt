cmake_minimum_required(VERSION 3.16)
project(kvip_bs20_stages LANGUAGES CXX C)
set(CMAKE_BUILD_TYPE Release)
set(KVIP_STAGE_BATCH 20 CACHE STRING "Captured fixed Q4 batch")
if(NOT KVIP_STAGE_BATCH MATCHES "^(20|24|28|32)$")
    message(FATAL_ERROR "Expected BS20, BS24, BS28 or BS32")
endif()
set(KVIP_STAGE_FINAL_BATCHES 4 CACHE STRING "Maximum private GET batches per Q in a long row")
set(KVIP_STAGE_FINAL_SHAPE original CACHE STRING "Prefix curve for long private final GET lists")
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/prepare_stages.py
    ${OP}/op_kernel/terminal ${CMAKE_CURRENT_BINARY_DIR} ${KVIP_STAGE_BATCH} ${KVIP_STAGE_FINAL_BATCHES}
    ${KVIP_STAGE_FINAL_SHAPE} RESULT_VARIABLE overlay_result)
if(overlay_result)
    message(FATAL_ERROR "Pinned row preparation does not match")
endif()
set(KVIP_STAGE_ORDER 0 CACHE STRING "Execute requests by stage order")
set(KVIP_STAGE_FLOW 0 CACHE STRING "Enable the BS20 first-Post flow comparison")
if(KVIP_STAGE_FLOW AND (NOT KVIP_STAGE_BATCH EQUAL 20 OR NOT KVIP_STAGE_ORDER EQUAL 2))
    message(FATAL_ERROR "The window gate requires the BS20 paired-stage image")
endif()
set(KVIP_FIXED_POST_CORES 0 CACHE STRING "Dedicated BS32 private-queue owners")
if(NOT KVIP_FIXED_POST_CORES MATCHES "^(0|4|8|16)$" OR
   (KVIP_FIXED_POST_CORES AND (NOT KVIP_STAGE_BATCH EQUAL 32 OR NOT KVIP_STAGE_ORDER EQUAL 2)))
    message(FATAL_ERROR "Invalid dedicated Post/CQ geometry")
endif()
set(KVIP_FIXED_ROW_PREFETCH 0 CACHE STRING "Drain row prefetch CQs on independent Index workers")
if(NOT KVIP_FIXED_ROW_PREFETCH MATCHES "^(0|1)$" OR
   (KVIP_FIXED_ROW_PREFETCH AND NOT KVIP_FIXED_POST_CORES EQUAL 8))
    message(FATAL_ERROR "Independent row prefetch requires eight private Post owners")
endif()
set(KVIP_FIXED_READY_PAIR 0 CACHE STRING "Retire the first completed row in each BS32 pair")
if(NOT KVIP_FIXED_READY_PAIR MATCHES "^(0|1)$" OR (KVIP_FIXED_READY_PAIR AND NOT KVIP_FIXED_ROW_PREFETCH))
    message(FATAL_ERROR "Ready-row retirement requires the eight-owner row-prefetch tail")
endif()
set(KVIP_FIXED_PRIVATE_TOKEN_CAP 0 CACHE STRING "Maximum outstanding batch tokens per private Post owner")
if(NOT KVIP_FIXED_PRIVATE_TOKEN_CAP MATCHES "^(0|128)$" OR
   (KVIP_FIXED_PRIVATE_TOKEN_CAP AND (NOT KVIP_FIXED_ROW_PREFETCH OR KVIP_FIXED_READY_PAIR)))
    message(FATAL_ERROR "The private token cap requires the original eight-owner row-prefetch tail")
endif()
set(KVIP_FIXED_PRIVATE_PIPE 0 CACHE STRING "Allow two original batches in flight on each private Q")
if(NOT KVIP_FIXED_PRIVATE_PIPE MATCHES "^(0|1)$" OR
   (KVIP_FIXED_PRIVATE_PIPE AND (NOT KVIP_FIXED_ROW_PREFETCH OR KVIP_FIXED_READY_PAIR OR KVIP_FIXED_PRIVATE_TOKEN_CAP)))
    message(FATAL_ERROR "Two private batches require the original eight-owner row-prefetch tail")
endif()
set(RUN_MODE npu)
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(staged_kernel STATIC kernel.cpp)
ascendc_include_directories(staged_kernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR} ${OP}/op_kernel/terminal
  ${OP}/include ${OP}/op_kernel ${OP}/op_kernel/indexer ${KVAF_INCLUDE}
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
ascendc_compile_options(staged_kernel PRIVATE -DKVIP_PARALLEL_TERMINAL=1 -DKVIP_FIXED_POST_CORES=${KVIP_FIXED_POST_CORES}
  -DKVIP_FIXED_ROW_PREFETCH=${KVIP_FIXED_ROW_PREFETCH} -DKVIP_FIXED_READY_PAIR=${KVIP_FIXED_READY_PAIR}
  -DKVIP_FIXED_PRIVATE_TOKEN_CAP=${KVIP_FIXED_PRIVATE_TOKEN_CAP}
  -DKVIP_FIXED_PRIVATE_PIPE=${KVIP_FIXED_PRIVATE_PIPE}
  -DKVIP_STAGE_ORDER=${KVIP_STAGE_ORDER} -DKVIP_STAGE_BATCH=${KVIP_STAGE_BATCH} -DKVIP_STAGE_FLOW=${KVIP_STAGE_FLOW}
  -O2 -g --cce-auto-sync=off -mllvm -user-reserved-ub-size=223232
  -DV9_USER_UB_BYTES=223232 -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1
  -DV9_SIMULATION=0 -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DROTATION_PUBLISH_TILES=1)
add_library(bs20_stages SHARED bridge.cpp)
target_compile_definitions(bs20_stages PRIVATE KVIP_STAGE_ORDER=${KVIP_STAGE_ORDER} KVIP_STAGE_BATCH=${KVIP_STAGE_BATCH})
target_link_libraries(bs20_stages PRIVATE staged_kernel host_intf_pub ascendcl)
