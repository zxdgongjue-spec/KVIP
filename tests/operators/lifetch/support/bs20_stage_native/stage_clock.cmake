# SPDX-License-Identifier: Apache-2.0
# Included only by the isolated, private-CQ diagnostic build.
if(NOT KVIP_STAGE_CLOCKS EQUAL 1 OR NOT KVIP_STAGE_ORDER EQUAL 2 OR KVIP_STAGE_FLOW)
    message(FATAL_ERROR "Private CQ clocks require the native fine-order policy without a flow gate")
endif()
execute_process(COMMAND ${Python3_EXECUTABLE} ${CMAKE_CURRENT_SOURCE_DIR}/clock_overlay.py
    ${OP}/op_kernel/terminal ${CMAKE_CURRENT_SOURCE_DIR} ${CMAKE_CURRENT_BINARY_DIR}
    RESULT_VARIABLE stage_clock_status)
if(stage_clock_status)
    message(FATAL_ERROR "Cannot attach private CQ clocks to the pinned single-row and paired-row implementation")
endif()
