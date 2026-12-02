#pragma once
#include <stdint.h>
// Immutable per-launch geometry, prepared before graph capture. No device discovery here.
namespace rotating {
// BSND decode carries four query positions; the three lookahead positions
// share the model-length row, padded to the streaming 256-token alignment.
constexpr uint32_t kMaxSequenceTokens = 512U * 1024;
constexpr uint32_t kMaxHistoryTokens = (kMaxSequenceTokens + 3U + 255U) / 256U * 256U;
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
constexpr uint32_t kAutoWindows = 33;
constexpr uint32_t kWindowPostRows = 4;
constexpr uint32_t kColdTokensPerWindow = 16 * 1024;
inline uint32_t AutoWindows(const RuntimeShape& shape);

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline bool UseBalancedScore(const RuntimeShape& s) {
    return s.batch && s.aicCount >= 2 && !s.rounds && s.indexHeads == 32 && s.finalWorkers == 4;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline bool UseSingleShardStages(const RuntimeShape& s) {
    return !s.splitQ && s.indexHeads == 32 && s.aicCount >= 2;
}

constexpr uint32_t kPlannedColdWindows = 1;
constexpr uint32_t kPlannedServiceAics = 4;

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline bool PlannedColdGeometry(const RuntimeShape& s) {
    return s.batch == 32 && s.aicCount == 32 && s.indexHeads == 32 &&
        s.history == 128 * 1024 && s.resident == 16 * 1024 && s.tokenBytes == 656;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline bool UsePlannedCold(const RuntimeShape& s) {
    return PlannedColdGeometry(s) && s.rounds == kPlannedColdWindows &&
        s.serviceAics == kPlannedServiceAics;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline uint32_t PlannedColdEnd(const RuntimeShape& s, uint32_t phase) {
    // All 32 AICs score the first 58K before handing four groups to prefetch.
    return phase == 0 ? s.resident + 58 * 1024 : s.history;
}

#if defined(__CCE_AICORE__)
__aicore__
#endif
inline uint32_t PlannedWindowEnd(const RuntimeShape& s) {
    // The measured window workload covers only the first 32K of Cold.
    return s.resident + 32 * 1024;
}

// Same geometry formulas formerly evaluated by CMake. Called on the host once.
inline uint32_t PrepareShape(RuntimeShape* s) {
    if (!s || !s->batch || s->batch>32 || !s->aicCount || s->aicCount>32 ||
        s->batch>s->aicCount || (s->indexHeads!=32 && s->indexHeads!=64) ||
        (s->tokenBytes!=656 && s->tokenBytes!=2624) || s->history%256 ||
        s->resident%256 || s->resident<2048 || s->resident>131072 || s->history<=s->resident ||
        s->history>kMaxHistoryTokens || s->rounds>kAutoWindows || s->splitQ>1) return 100000;
    s->splitQ = s->splitQ && 2*s->batch<=s->aicCount;
    s->liCores = s->batch*(1+s->splitQ);
    if(s->rounds==kAutoWindows)s->rounds=AutoWindows(*s);
    if(s->rounds>s->liCores)s->rounds=s->liCores;
    if((s->history-s->resident)/128<=s->rounds)return 100000;
    const uint32_t maxService = s->rounds ? s->liCores / s->rounds : 1;
    if(!s->rounds)s->serviceAics=1;
    if (!s->serviceAics) {
        s->serviceAics = PlannedColdGeometry(*s) && s->rounds == kPlannedColdWindows
            ? kPlannedServiceAics : maxService;
    }
    if(s->serviceAics>maxService)return 100000;
    s->serviceLanes=2*s->serviceAics;
    if(!s->finalWorkers)s->finalWorkers=(s->splitQ || (s->indexHeads==32 && s->aicCount >= 2))?4:2;
    if((s->finalWorkers!=1 && s->finalWorkers!=2 && s->finalWorkers!=4) ||
        (!UseBalancedScore(*s) && !UseSingleShardStages(*s) && s->finalWorkers*s->batch>2*s->liCores))return 100000;
    s->finalCores=s->batch*s->finalWorkers;
    s->finalPostOffset=s->batch*128+s->finalCores*288*4;
    s->finalOwnerBytes=s->finalPostOffset+s->finalCores*128;
    const uint32_t rowsPerLane = (s->batch + s->serviceLanes - 1) / s->serviceLanes;
    s->postGroups = rowsPerLane < kWindowPostRows ? rowsPerLane : kWindowPostRows;
    s->postThreads=s->postGroups<=1?512:(s->postGroups<=2?256:128);
    s->postBank=s->postGroups<=1?448:(s->postGroups<=2?240:120);
    // Keep these fields in the runtime ABI for existing bindings.
    s->batchedRows = 1;
    s->scanTokens = 23808;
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
        s.indexHeads != 32 || s.resident != 16384 ||
        (s.finalWorkers && s.finalWorkers != 4) || s.liCores != 2 * b ||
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
    if (!hotGroups || shape.history - shape.resident < 4096) {
        return 0;
    }
    return shape.batch <= 2 ? 2 * hotGroups : hotGroups;
}

#undef KVIP_REASSIGN_DEVICE
} // namespace fixed_score_reassign

namespace rotating {
inline uint32_t AutoWindows(const RuntimeShape& shape) {
    if (PlannedColdGeometry(shape)) return kPlannedColdWindows;
    const uint32_t cold = shape.history - shape.resident;
    const uint32_t fixedGroups = fixed_score_reassign::ColdGroups(shape);
    // The generic Q-split path makes each group scan the full history.
    const bool sequenceSplit = shape.splitQ && shape.indexHeads == 32 &&
        shape.resident % 512 == 0 && cold % 256 == 0 && cold >= 512;
    const uint32_t groups = fixedGroups ? fixedGroups / shape.batch : (sequenceSplit ? 2 : 1);
    const uint32_t tiles = (cold + 127) / 128;
    const uint32_t longest = ((tiles + groups - 1) / groups) * 128;
    return longest / kColdTokensPerWindow;
}
} // namespace rotating
