// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
#define STAGE_NAME_RAW(bs, mode) aclrtlaunch_v9_parallel_terminal_large_bs##bs##_##mode
#define STAGE_NAME(bs, mode) STAGE_NAME_RAW(bs, mode)
#if KVIP_STAGE_ORDER==2
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, fine_order)
#elif KVIP_STAGE_ORDER==1
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, stage_order)
#else
#define ENTRY STAGE_NAME(KVIP_STAGE_BATCH, row_order)
#endif
extern "C" uint32_t ENTRY(uint32_t,void*,void*);
extern "C" uint32_t kvip_bs20_tail(uint32_t cores,void* stream,void* binding){
    if(cores!=64 || !stream || !binding)return 1;
    return ENTRY(cores,stream,binding);
}
