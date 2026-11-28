cmake_minimum_required(VERSION 3.16)
project(kvip_bs20_overlap LANGUAGES CXX C)
set(CMAKE_BUILD_TYPE Release)
find_package(Python3 REQUIRED COMPONENTS Interpreter)
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/prepare.py
    ${OP}/op_kernel/terminal ${CMAKE_CURRENT_BINARY_DIR} RESULT_VARIABLE overlay_result)
if(overlay_result)
    message(FATAL_ERROR "Pinned row preparation does not match")
endif()
set(KVIP_BS20_PAIR 1 CACHE STRING "Enable short-row overlap")
set(KVIP_BS20_CREDIT 1 CACHE STRING "Enable second prefix after Index")
set(RUN_MODE npu)
include(${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake)
ascendc_library(overlap_kernel STATIC kernel.cpp)
ascendc_include_directories(overlap_kernel PRIVATE ${CMAKE_CURRENT_BINARY_DIR} ${CMAKE_CURRENT_SOURCE_DIR} ${OP}/op_kernel/terminal
  ${OP}/include ${OP}/op_kernel ${OP}/op_kernel/indexer ${KVAF_INCLUDE}
  ${ASCEND_CANN_PACKAGE_PATH}/aarch64-linux/asc/include)
ascendc_compile_options(overlap_kernel PRIVATE -DKVIP_PARALLEL_TERMINAL=1
  -DKVIP_BS20_PAIR=${KVIP_BS20_PAIR} -DKVIP_BS20_CREDIT=${KVIP_BS20_CREDIT}
  -O2 -g --cce-auto-sync=off -mllvm -user-reserved-ub-size=223232
  -DV9_USER_UB_BYTES=223232 -DV9_BATCH_POST=2 -DSIM_Q=4 -DSIM_CAPTURE_HITS=1
  -DV9_SIMULATION=0 -DKVIP_STREAMING_LI=1 -DKVIP_OUTPUT_WORKER=1 -DROTATION_PUBLISH_TILES=1)
add_library(bs20_overlap SHARED bridge.cpp)
target_link_libraries(bs20_overlap PRIVATE overlap_kernel host_intf_pub ascendcl)
