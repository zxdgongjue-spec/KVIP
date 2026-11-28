// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#if defined(__CCE_AICORE__)
#define B20_STAGE __aicore__ inline
#else
#define B20_STAGE inline
#endif
namespace stage_route {
B20_STAGE uint32_t SecondRank(uint32_t batch,uint32_t team) {
    return batch>=16 && batch<=32 && team<16 && team>=32-batch ? 31-team : batch;
}
}
#undef B20_STAGE
