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

    // Both consumers derive the same immutable suffix from a single
    // reservation. Dual leaves an immediate direct prefix on the first
    // ticket. Lead starts with a wholly direct ticket, then offloads W64s
    // on the second. A short or empty suffix still opens its CCU gate.
    static constexpr uint32_t Dual = 4, Lead = 5;
    HYBRID_INLINE static uint32_t Suffix(uint32_t policy, uint32_t count) {
        const uint32_t waves = policy == Dual ? (count < 96 ? 0 : (count + 64) / 128) : count / 64;
        return (waves < 7 ? waves : 7) * 64;
    }

    // A per-lane issuance target, not a claim about live NIC occupancy.
    // Reserve space for this stripe while feeding the early part of its
    // group. Preserve the queue depth and never revoke outstanding work.
    HYBRID_INLINE static uint32_t Target(uint32_t budget, uint32_t depth, uint32_t stripe) {
        return stripe >= 256 && budget >= depth + stripe / 4 ? budget - stripe / 4 : budget;
    }

    // Once only direct tickets remain, no new stripe can consume credits.
    // A single Jetty needs one CQE per group, even across multiple 128-WQE
    // doorbells. Never borrow a live request's slot from an earlier group.
    template <typename Group>
    HYBRID_INLINE static uint32_t TailCount(uint32_t ready, uint32_t capacity, uint32_t budget,
        const Group* groups, uint32_t depth, uint32_t oldest, uint32_t pending) {
        if (budget) {
            for (uint32_t i = 0; i < pending; ++i) {
                const uint32_t live = groups[(oldest + i) % depth].count;
                if (live >= budget) return 0;
                budget -= live;
            }
            if (capacity > budget) capacity = budget;
        }
        return ready < capacity ? ready : capacity;
    }

    // Under AIV backpressure the unique owner may publish an independent
    // future gate using just the two boundary tickets. No cursor mutation.
    HYBRID_INLINE static bool Lookahead(uint32_t policy, uint32_t prev, uint32_t value,
        uint32_t limit, uint32_t& start, uint32_t& count) {
        if (!prev || !value || (prev | value) >> 31) return false;
        const uint32_t end = value - 1;
        if (value < prev || end > limit || value - prev > kFetchRequestsPerRow) return false;
        count = Suffix(policy, value - prev);
        start = end - count;
        return true;
    }

    enum Action : uint32_t { Invalid, Prefix, Release, Direct };
    HYBRID_INLINE Action Accept(uint32_t ticket, uint32_t quota, uint32_t batch,
        uint32_t limit, uint32_t value, uint32_t lane, uint32_t& end) {
        const uint32_t next = (value & 0x7fffffffU) - 1;
        if (next < total || next > limit || next - total > kFetchRequestsPerRow ||
            ticket >= batch || (value >> 31) != uint32_t(ticket + 1 == batch)) return Invalid;
        const uint32_t sub = ticket % 4;
        if (quota >= Dual) {
            const uint32_t count = next - total;
            total = next;
            if (sub != quota - Dual) {
                end = LaneEnd(total, lane);
                return Direct;
            }
            first = next - Suffix(quota, count);
            end = LaneEnd(first, lane);
            deferSkip = true;
            ++published;
            return Release;
        }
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
