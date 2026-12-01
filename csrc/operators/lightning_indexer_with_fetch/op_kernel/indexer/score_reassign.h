#pragma once

#include "fixed_score_groups.h"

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
