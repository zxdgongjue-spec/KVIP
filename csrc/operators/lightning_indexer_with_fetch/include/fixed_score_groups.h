#pragma once
#include "runtime_shape.h"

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

KVIP_FIXED_DEVICE inline uint32_t MatrixColdGroups(const rotating::RuntimeShape& s) {
    const uint32_t b = s.batch;
    if (s.history != 131072 || s.serviceAics != (b + 1) / 2 ||
        s.serviceLanes != 2 * s.serviceAics) return 0;
    if (b == 16) {
        return s.splitQ && s.aicCount == 32 && s.indexHeads == 32 && s.resident == 16384 &&
            s.rounds == 4 && s.finalWorkers == 4 && s.liCores == 32 && s.tokenBytes == 656 ? 32U : 0U;
    }
    const uint32_t groups = LaunchGroups(s);
    return b <= 2 ? 2 * groups : groups;
}

KVIP_FIXED_DEVICE constexpr bool LeavesNextWindow(uint32_t serviceEpoch, uint32_t window) {
    return (window == 2 || window == 3) && serviceEpoch + 1 == window;
}

KVIP_FIXED_DEVICE constexpr uint32_t NativeServiceEpoch(uint32_t row, uint32_t half) {
    // P2/W4 at BS16 gives eight logical MIX groups to each epoch.
    return 2 * half + row / 8;
}

KVIP_FIXED_DEVICE constexpr bool NativeHalfMoves(uint32_t row, uint32_t half, uint32_t window) {
    return LeavesNextWindow(NativeServiceEpoch(row, half), window);
}
struct Slice { uint32_t begin, end; };
KVIP_FIXED_DEVICE inline Slice Split(uint32_t begin, uint32_t end, uint32_t part, uint32_t count) {
    const uint32_t tiles = end - begin;
    return {begin + tiles * part / count, begin + tiles * (part + 1) / count};
}
#undef KVIP_FIXED_DEVICE
} // namespace fixed_score
