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
// Shared geometry formulas formerly evaluated by CMake. Called on the host once.
// Keep the legacy LI history admission separate from the opt-in NextGen path.
inline uint32_t PrepareShapeWithHistoryLimit(RuntimeShape* s,uint32_t maxHistory) {
    if (!s || !s->batch || s->batch>32 || !s->aicCount || s->aicCount>32 ||
        s->batch>s->aicCount || (s->indexHeads!=32 && s->indexHeads!=64) ||
        (s->tokenBytes!=656 && s->tokenBytes!=2624) || s->history%256 ||
        s->resident%256 || s->resident<2048 || s->history<=s->resident ||
        s->history>maxHistory || !s->rounds || s->rounds>32 || s->splitQ>1) return 100000;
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

// Legacy Generic LI admission is intentionally unchanged: H <= 210944.
inline uint32_t PrepareShape(RuntimeShape* s) {
    return PrepareShapeWithHistoryLimit(s,210944);
}

// NextGen is a separate opt-in geometry contract. This prepares RuntimeShape
// only; it does not allocate H-sized Mapping, incremental, or resolver buffers.
inline uint32_t PrepareNextgenShape(RuntimeShape* s) {
    if (!s || s->batch!=16 || s->resident!=16384 || s->indexHeads!=32 ||
        s->aicCount!=32 || s->splitQ!=1 ||
        (s->finalWorkers && s->finalWorkers!=4)) return 100000;
    const uint32_t result=PrepareShapeWithHistoryLimit(s,524288);
    if (result) return result;
    if (s->liCores!=32 || s->finalWorkers!=4 || s->finalCores!=64) return 100000;
    return 0;
}
}
