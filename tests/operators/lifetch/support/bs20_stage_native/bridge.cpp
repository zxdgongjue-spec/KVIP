// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#if KVIP_STAGE_ORDER==2
#define HOST_ENTRY aclrtlaunch_v9_parallel_terminal_large_bs20_fine_order
#elif KVIP_STAGE_ORDER==1
#define HOST_ENTRY aclrtlaunch_v9_parallel_terminal_large_bs20_stage_order
#else
#define HOST_ENTRY aclrtlaunch_v9_parallel_terminal_large_bs20_row_order
#endif
extern "C" uint32_t HOST_ENTRY(uint32_t,void*,void*);
extern "C" uint32_t kvip_bs20_tail(uint32_t cores,void* stream,void* binding){
    if(cores!=64 || !stream || !binding)return 1;
    return HOST_ENTRY(cores,stream,binding);
}
