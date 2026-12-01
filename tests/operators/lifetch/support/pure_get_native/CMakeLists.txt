cmake_minimum_required(VERSION 3.16)
project(kvip_private_pure_get LANGUAGES CXX C)
set(CMAKE_BUILD_TYPE Release)
set(KVIP_PURE_P8 0 CACHE STRING "Use eight BS32 private queue owners")
set(RUN_MODE npu)
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(pure_get_kernel STATIC kernel.cpp)
ascendc_include_directories(pure_get_kernel PRIVATE ${CMAKE_CURRENT_SOURCE_DIR} ${OP}/op_kernel/terminal
  ${OP}/include ${OP}/op_kernel ${OP}/op_kernel/indexer ${KVAF_INCLUDE}
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
ascendc_compile_options(pure_get_kernel PRIVATE -DKVIP_PARALLEL_TERMINAL=1
  -DKVIP_PURE_P8=${KVIP_PURE_P8}
  -O2 -g --cce-auto-sync=off -mllvm -user-reserved-ub-size=223232
  -DV9_USER_UB_BYTES=223232 -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1
  -DV9_SIMULATION=0 -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DROTATION_PUBLISH_TILES=1)
add_library(pure_get_bridge SHARED bridge.cpp)
target_compile_definitions(pure_get_bridge PRIVATE KVIP_PURE_P8=${KVIP_PURE_P8})
target_link_libraries(pure_get_bridge PRIVATE pure_get_kernel host_intf_pub ascendcl)
