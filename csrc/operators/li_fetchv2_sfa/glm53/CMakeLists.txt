cmake_minimum_required(VERSION 3.16)
project(glm53_serial_sfa LANGUAGES C CXX)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release)
endif()

set(RUN_MODE npu CACHE STRING "NPU build")
set(SOC_VERSION Ascend950PR_9599 CACHE STRING "Target SoC")
set(ASCEND_CANN_PACKAGE_PATH /usr/local/Ascend/cann CACHE PATH "CANN installation")
set(ASCENDC_CMAKE "${ASCEND_CANN_PACKAGE_PATH}/compiler/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
if(NOT EXISTS "${ASCENDC_CMAKE}")
    set(ASCENDC_CMAKE "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/tikcpp/ascendc_kernel_cmake/ascendc.cmake")
endif()
include("${ASCENDC_CMAKE}")
ascendc_library(glm53_serial_sfa STATIC glm53_hybrid_sparse_mla.cpp)
ascendc_include_directories(glm53_serial_sfa PRIVATE
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/asc/include"
    "${ASCEND_CANN_PACKAGE_PATH}/${CMAKE_SYSTEM_PROCESSOR}-linux/include")
ascendc_compile_options(glm53_serial_sfa PRIVATE -O2 --cce-auto-sync=off
    -Wno-deprecated-declarations -mllvm -cce-vf-remove-membar=false)

add_library(glm53_serial_sfa_bridge SHARED launch.cpp)
target_link_libraries(glm53_serial_sfa_bridge PRIVATE glm53_serial_sfa host_intf_pub ascendcl)
