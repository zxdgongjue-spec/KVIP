#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_QUEUE_DEVICE __aicore__
#else
#define LIFETCH_V2_QUEUE_DEVICE
#endif

namespace lifetchv2_queue_detail {

constexpr uint32_t kQueueRequestWindow = 2;

// Per-Post-Group SQ/CQ cursor. It is local to the single Q0 submitter and is
// shared by FinalMiss and future Prefetch operations. KVAF's GM queue state
// remains authoritative across invocations and Graph Replay.
struct QueueLedgerCursor {
    uint64_t nextSq;
    uint64_t retiredSq;
    uint64_t completionSqEnd[kQueueRequestWindow];
    uint32_t pendingCount;
    uint32_t oldestPending;

    LIFETCH_V2_QUEUE_DEVICE inline void Init(uint64_t initialSq) {
        nextSq = initialSq;
        retiredSq = initialSq;
        pendingCount = 0;
        oldestPending = 0;
        for (uint32_t i = 0; i < kQueueRequestWindow; ++i) {
            completionSqEnd[i] = 0;
        }
    }

    LIFETCH_V2_QUEUE_DEVICE inline uint64_t OutstandingSq() const {
        return nextSq - retiredSq;
    }

    LIFETCH_V2_QUEUE_DEVICE inline bool ShouldStage() const {
        return pendingCount >= kQueueRequestWindow;
    }

    // Called only after DrainQueue successfully reclaims the oldest CQE.
    LIFETCH_V2_QUEUE_DEVICE inline void RetireOldest() {
        retiredSq = completionSqEnd[oldestPending];
        oldestPending = (oldestPending + 1) % kQueueRequestWindow;
        --pendingCount;
    }

    // Called only after the batch has been doorbelled (including a staged
    // batch after the oldest completion has been reclaimed).
    LIFETCH_V2_QUEUE_DEVICE inline void CommitBatch(uint64_t sqEnd) {
        const uint32_t tail = (oldestPending + pendingCount) % kQueueRequestWindow;
        completionSqEnd[tail] = sqEnd;
        nextSq = sqEnd;
        ++pendingCount;
    }
};

}  // namespace lifetchv2_queue_detail

#undef LIFETCH_V2_QUEUE_DEVICE
