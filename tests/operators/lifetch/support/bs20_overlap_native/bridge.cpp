// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
extern "C" uint32_t aclrtlaunch_v9_parallel_terminal_large_bs20_overlap(uint32_t,void*,void*);
extern "C" uint32_t kvip_bs20_tail(uint32_t cores,void* stream,void* binding){
    if(cores!=64 || !stream || !binding) return 1;
    return aclrtlaunch_v9_parallel_terminal_large_bs20_overlap(cores,stream,binding);
}
