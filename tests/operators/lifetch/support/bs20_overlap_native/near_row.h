// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "resume.h"

// Only the first 16 row teams vote. All members agree before a different
// request starts. Long/error lanes never wait for this scheduling vote.
namespace bs20_tail {
constexpr uint32_t kBatch = 20;
constexpr uint32_t kPublished = 1U << 31;
using Schedule = terminal_runtime::TerminalRowSchedule;

// The host checks all allocation extents once. The captured graph may still
// change row owners and public output routing each invocation. One warp checks
// all 20 owners and all 80 routes while initializing the existing schedule.
__simt_callee__ inline bool LiveDirect(__gm__ pipeline_ab::Args* a,__gm__ rotating::Context* c){
    if(!a) return false;
    auto u=reinterpret_cast<__gm__ uint64_t*>(a->updateBindings);
    if(!u || !u[9] || !u[20] || !u[21] || !u[22] || !u[23] ||
       c->shape.batch!=kBatch || (c->rowOwners && c->rowOwners!=u[9]) ||
       c->outputStride<c->shape.resident || u[7]<c->shape.history) return false;
    auto owners=reinterpret_cast<__gm__ int32_t*>(u[9]);
    auto unpack=reinterpret_cast<__gm__ int64_t*>(u[20]);
    auto valid=reinterpret_cast<__gm__ int64_t*>(u[21]);
    const int32_t offset=asc_ldcg(owners);
    auto args=reinterpret_cast<__gm__ KvafExecuteBatchGetKernelArgs*>(c->args);
    if(offset!=0 && offset!=1) return false;
    if(!args || uint64_t(args->output_rows)<uint64_t(kBatch+offset)*c->outputStride) return false;
    bool direct=true;
    const uint32_t row=threadIdx.x;
    if(row<kBatch){
        direct=asc_ldcg(owners+row)==int32_t(row)+offset;
        for(uint32_t q=0;q<4;++q){
            const uint32_t i=row*4+q;
            if(!asc_ldcg(valid+i) || asc_ldcg(unpack+i)!=int64_t(i)) direct=false;
        }
    }
    return asc_ballot(!direct)==0;
}


__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Vote(__gm__ Schedule* schedule,
        uint32_t team, bool eligible) {
    if (threadIdx.x) return;
    auto word = schedule->reserved + team;
    const uint32_t add = 1 + (eligible ? 16 : 0);
    const uint32_t votes = asc_atomic_add(word, add) + add;
    if ((votes & 15U) == 4) {
        uint32_t next = kBatch;
        if (votes / 16 == 4) {
            const uint32_t rank = asc_atomic_add(&schedule->next, 1U);
            if (rank < kBatch) next = asc_ldcg(schedule->order + rank);
        }
        asc_stcg(word, kPublished | next);
        asc_threadfence();
    }
}

__aicore__ inline uint32_t TryClaim(__gm__ Schedule* schedule, uint32_t team, bool eligible) {
    Simt::VF_CALL<Vote>(Simt::Dim3{32,1,1},schedule,team,eligible);
    SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);
    if (!eligible) return kBatch;
    auto word = schedule->reserved + team;
    uint32_t value;
    do {
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(word),sizeof(*word));
        value = *reinterpret_cast<__gm__ volatile uint32_t*>(word);
    } while (!(value & kPublished));
    return value & ~kPublished;
}
}
