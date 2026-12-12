cmake_minimum_required(VERSION 3.16)
project(lifetchv2 LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(RUN_MODE npu CACHE STRING "NPU build")
set(SOC_VERSION Ascend950PR_9599 CACHE STRING "Target SoC")
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann CACHE PATH "CANN installation")
include("${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
set(CCU_INCLUDE "${KVAF_INCLUDE}/../../urma_ccu/include")
set(KERNEL_SOURCES op_kernel/score.cpp)
if(EXISTS "${CCU_INCLUDE}/kvaf_ccu_mix_device.h")
    list(APPEND KERNEL_SOURCES op_kernel/reset_mix_ccu.cpp)
endif()
ascendc_library(lifetchv2 STATIC ${KERNEL_SOURCES})
ascendc_include_directories(lifetchv2 PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${KVAF_INCLUDE}"
    "${CMAKE_CURRENT_SOURCE_DIR}/op_kernel/score/attention/quant_lightning_indexer/op_kernel")
# The SIMD VF call stack must sit beyond the TPipe-owned UB tensors.
ascendc_compile_options(lifetchv2 PRIVATE -O2 -g --cce-auto-sync=off
    -mllvm -user-reserved-ub-size=223232)

add_library(lifetchv2_bridge SHARED op_host/launch.cpp)
target_include_directories(lifetchv2_bridge PRIVATE
    "${CMAKE_CURRENT_SOURCE_DIR}/include" "${ASCEND_CANN_PACKAGE_PATH}/include")
target_link_libraries(lifetchv2_bridge PRIVATE lifetchv2 host_intf_pub ascendcl)

if(EXISTS "${CCU_INCLUDE}/kvaf_ccu_mix_device.h")
    ascendc_include_directories(lifetchv2 PRIVATE "${CCU_INCLUDE}")
    ascendc_compile_options(lifetchv2 PRIVATE -DLIFETCH_V2_MIX_CCU)
    target_compile_definitions(lifetchv2_bridge PRIVATE LIFETCH_V2_MIX_CCU)
endif()
