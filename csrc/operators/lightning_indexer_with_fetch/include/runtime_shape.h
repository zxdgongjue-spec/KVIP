#pragma once
#include <stdint.h>
// Immutable per-launch geometry, prepared before graph capture. No device discovery here.
namespace rotating {
struct RuntimeShape {
    uint32_t batch;
    uint32_t history;
    uint32_t resident;
    uint32_t indexHeads;
    uint32_t aicCount;
    uint32_t splitQ;
    uint32_t liCores;
    uint32_t rounds;
    uint32_t serviceAics;
    uint32_t serviceLanes;
    uint32_t finalWorkers;
    uint32_t finalCores;
    uint32_t finalPostOffset;
    uint32_t finalOwnerBytes;
    uint32_t tokenBytes;
    uint32_t postGroups;
    uint32_t postThreads;
    uint32_t postBank;
    uint32_t batchedRows;
    uint32_t scanTokens;
};
static_assert(sizeof(RuntimeShape)==80,"Runtime shape ABI");
// Same geometry formulas formerly evaluated by CMake. Called on the host once.
inline uint32_t PrepareShape(RuntimeShape* s) {
    if (!s || !s->batch || s->batch>32 || !s->aicCount || s->aicCount>32 ||
        s->batch>s->aicCount || (s->indexHeads!=32 && s->indexHeads!=64) ||
        (s->tokenBytes!=656 && s->tokenBytes!=2624) || s->history%256 ||
        s->resident%256 || s->resident<2048 || s->history<=s->resident ||
        s->history>210944 || !s->rounds || s->rounds>32 || s->splitQ>1) return 100000;
    s->splitQ = s->splitQ && 2*s->batch<=s->aicCount;
    s->liCores = s->batch*(1+s->splitQ);
    if(s->rounds>s->liCores)s->rounds=s->liCores;
    if((s->history-s->resident)/128<=s->rounds)return 100000;
    if(!s->serviceAics)s->serviceAics=s->liCores/s->rounds;
    if(s->serviceAics>s->liCores/s->rounds)return 100000;
    s->serviceLanes=2*s->serviceAics;
    if(!s->finalWorkers)s->finalWorkers=s->splitQ?4:2;
    if((s->finalWorkers!=1 && s->finalWorkers!=2 && s->finalWorkers!=4) ||
        s->finalWorkers*s->batch>2*s->liCores)return 100000;
    s->finalCores=s->batch*s->finalWorkers;
    s->finalPostOffset=s->batch*128+s->finalCores*288*4;
    s->finalOwnerBytes=s->finalPostOffset+s->finalCores*128;
    s->postGroups=(s->batch+s->serviceLanes-1)/s->serviceLanes;
    s->postThreads=s->postGroups<=1?512:(s->postGroups<=2?256:(s->postGroups<=4?128:64));
    s->postBank=s->postGroups<=1?448:(s->postGroups<=2?240:(s->postGroups<=4?120:56));
    s->batchedRows=s->batch<=16;
    s->scanTokens=s->batchedRows?23808:28672;
    if(s->batchedRows && (s->postGroups*1024>8448 ||
        ((s->postGroups-1)*s->postBank+((s->postBank+63)/64)*64)*64>32000))return 100000;
    return 0;
}
}

namespace fixed_score {
#if defined(__CCE_AICORE__)
#define KVIP_FIXED_DEVICE __aicore__
#else
#define KVIP_FIXED_DEVICE
#endif
// liCores is deliberately the original two groups per row. It defines window
// timing, progress halves and the queue schedule, even with extra producers.
KVIP_FIXED_DEVICE inline uint32_t GroupsPerRow(uint32_t batch) {
    return batch == 8 ? 4U : 8U;
}
KVIP_FIXED_DEVICE inline uint32_t LaunchGroups(const rotating::RuntimeShape& s) {
    const uint32_t b = s.batch;
    if ((b != 1 && b != 2 && b != 4 && b != 8) || !s.splitQ || s.aicCount != 32 ||
        s.indexHeads != 32 || s.resident != 16384 || (s.history != 131072 && s.history != 131328) ||
        s.rounds != (b == 1 ? 2U : 4U) || s.finalWorkers != 4 || s.liCores != 2 * b ||
        s.tokenBytes != 656) return 0;
    return b * GroupsPerRow(b);
}
struct Slice { uint32_t begin, end; };
KVIP_FIXED_DEVICE inline Slice Split(uint32_t begin, uint32_t end, uint32_t part, uint32_t count) {
    const uint32_t tiles = end - begin;
    return {begin + tiles * part / count, begin + tiles * (part + 1) / count};
}
#undef KVIP_FIXED_DEVICE
} // namespace fixed_score

namespace fixed_score_reassign {
#if defined(__CCE_AICORE__)
#define KVIP_REASSIGN_DEVICE __aicore__
#else
#define KVIP_REASSIGN_DEVICE
#endif

KVIP_REASSIGN_DEVICE inline uint32_t ColdGroups(const rotating::RuntimeShape& shape) {
    const uint32_t hotGroups = fixed_score::LaunchGroups(shape);
    if (!hotGroups || shape.history != 131072 || shape.serviceAics != (shape.batch + 1) / 2 ||
        shape.serviceLanes != 2 * shape.serviceAics) {
        return 0;
    }
    return shape.batch <= 2 ? 2 * hotGroups : hotGroups;
}

KVIP_REASSIGN_DEVICE inline uint32_t FirstPart(bool reassign, uint32_t ownerEpoch, uint32_t epoch) {
    return reassign && (epoch == 2 || epoch == 3) && ownerEpoch + 1 == epoch ? 1U : 0U;
}

#undef KVIP_REASSIGN_DEVICE
} // namespace fixed_score_reassign
