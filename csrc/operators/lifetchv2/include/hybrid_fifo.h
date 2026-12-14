// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#include "score_bindings.h"

namespace lifetchv2 {
#if defined(__CCE_AICORE__)
#define HYBRID_INLINE __aicore__ inline
#else
#define HYBRID_INLINE inline
#endif

// Ticket order, not row number, defines the contiguous ranges reserved by
// PushFetchPlan. All four lanes observe the same prefix in FIFO order.
struct HybridFifo {
    uint32_t total = 0, first = 0, published = 0, skipped = 0;
    bool deferSkip = false;

    HYBRID_INLINE static uint32_t LaneEnd(uint32_t n, uint32_t lane) {
        return (n + 3U - lane) / 4U;
    }

    // A full SQ does not block CCU publication. A previous AIV range can
    // even be partly unsent. Only the jump *over* a CCU span must then wait.
    HYBRID_INLINE bool Advance(uint32_t& cursor, uint32_t& end, uint32_t lane) {
        if (!deferSkip) return true;
        if (cursor != end) return false;
        const uint32_t next = LaneEnd(total, lane);
        skipped += next - end;
        cursor = end = next;
        deferSkip = false;
        return true;
    }

    enum Action : uint32_t { Invalid, Prefix, Release, Direct };
    HYBRID_INLINE Action Accept(uint32_t ticket, uint32_t quota, uint32_t batch,
        uint32_t limit, uint32_t value, uint32_t lane, uint32_t& end) {
        const uint32_t next = (value & 0x7fffffffU) - 1;
        if (next < total || next > limit || next - total > kFetchRequestsPerRow ||
            ticket >= batch || (value >> 31) != uint32_t(ticket + 1 == batch)) return Invalid;
        const uint32_t sub = ticket % 4;
        if (!sub) first = total;
        total = next;
        if (sub >= quota) {
            end = LaneEnd(total, lane);
            return Direct;
        }
        if (sub + 1 < quota) return Prefix;
        deferSkip = true;
        ++published;
        return Release;
    }
};
#undef HYBRID_INLINE
}  // namespace lifetchv2
