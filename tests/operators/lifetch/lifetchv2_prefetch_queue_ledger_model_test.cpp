#include <assert.h>
#include <stdint.h>

#include "prefetch_contract.h"
#include "urma/queue_ledger.h"

namespace {

constexpr uint32_t kRequestWindow = 2;

struct QueueModel {
    uint32_t sqDepth;
    uint32_t cqDepth;
    uint32_t finalFetchSqReserve;
    uint32_t finalFetchCqReserve;

    uint64_t nextSq = 0;
    uint64_t retiredSq = 0;
    uint64_t cqConsumer = 0;
    uint32_t pendingCount = 0;
    uint32_t pendingPrefetch = 0;
    bool poisoned = false;
    bool stagedValid = false;
    lifetchv2::PrefetchQueueLedgerRecord pending[kRequestWindow]{};
    lifetchv2::PrefetchQueueLedgerRecord staged{};

    bool Valid() const {
        return sqDepth >= 2 && (sqDepth & (sqDepth - 1)) == 0 &&
            cqDepth > kRequestWindow && finalFetchCqReserve <= kRequestWindow;
    }

    uint32_t MaxPrefetchInFlight() const {
        return kRequestWindow - finalFetchCqReserve;
    }

    void Publish(const lifetchv2::PrefetchQueueLedgerRecord& record) {
        assert(pendingCount < kRequestWindow);
        assert(record.sqBegin == nextSq);
        assert(record.cqBegin == cqConsumer + pendingCount);
        nextSq = record.sqEnd;
        pending[pendingCount++] = record;
        if (record.operation == static_cast<uint32_t>(lifetchv2::PrefetchOperation::Prefetch)) {
            ++pendingPrefetch;
        }
    }

    bool CompleteOldestSuccess() {
        if (poisoned || pendingCount == 0) return false;
        const auto record = pending[0];
        assert(record.cqBegin == cqConsumer);
        ++cqConsumer;
        retiredSq = record.sqEnd;
        if (record.operation == static_cast<uint32_t>(lifetchv2::PrefetchOperation::Prefetch)) {
            assert(pendingPrefetch > 0);
            --pendingPrefetch;
        }
        for (uint32_t i = 1; i < pendingCount; ++i) pending[i - 1] = pending[i];
        --pendingCount;
        return true;
    }

    bool CompleteOldestError() {
        if (pendingCount == 0 || poisoned) return false;
        // V2 DrainCq commits an observed error CQE before the caller poisons
        // the queue. No later batch may be submitted on this queue.
        ++cqConsumer;
        poisoned = true;
        return true;
    }

    bool Submit(lifetchv2::PrefetchOperation operation, uint32_t wqeCount,
                uint32_t row, uint32_t epoch) {
        if (!Valid() || poisoned || stagedValid || wqeCount == 0) return false;

        const uint64_t used = nextSq - retiredSq;
        if (used >= sqDepth || wqeCount >= sqDepth - used) return false;

        const bool prefetch =
            operation == lifetchv2::PrefetchOperation::Prefetch;
        if (prefetch) {
            if (pendingPrefetch >= MaxPrefetchInFlight()) return false;
            const uint64_t freeAfter = sqDepth - used - wqeCount;
            if (freeAfter < finalFetchSqReserve) return false;
        }

        lifetchv2::PrefetchQueueLedgerRecord record{};
        record.sqBegin = nextSq;
        record.sqEnd = nextSq + wqeCount;
        record.cqBegin = cqConsumer + pendingCount;
        record.cqEnd = record.cqBegin + 1;  // One CQE per submitted batch.
        record.epoch = epoch;
        record.row = row;
        record.tokenBegin = 0;
        record.tokenCount = wqeCount;
        record.slotBegin = 0;
        record.operation = static_cast<uint32_t>(operation);
        record.state = 1;  // Submitted.

        if (pendingCount < kRequestWindow) {
            Publish(record);
            return true;
        }

        // Mirrors V2's stageOnly path: WQEs are built in the SQ memory but
        // are not doorbelled until the oldest completion has been reclaimed.
        staged = record;
        stagedValid = true;
        if (!CompleteOldestSuccess()) return false;
        Publish(staged);
        stagedValid = false;
        return true;
    }

    uint32_t SqSlot(uint64_t monotonicIndex) const {
        return static_cast<uint32_t>(monotonicIndex) & (sqDepth - 1);
    }
};

void TestQueueLedgerCursor() {
    lifetchv2_queue_detail::QueueLedgerCursor cursor{};
    cursor.Init(10);
    assert(cursor.nextSq == 10 && cursor.retiredSq == 10);
    assert(cursor.pendingCount == 0 && !cursor.ShouldStage());

    cursor.CommitBatch(13);
    cursor.CommitBatch(16);
    assert(cursor.nextSq == 16);
    assert(cursor.OutstandingSq() == 6);
    assert(cursor.pendingCount == 2 && cursor.ShouldStage());

    cursor.RetireOldest();
    assert(cursor.retiredSq == 13);
    assert(cursor.oldestPending == 1);
    assert(cursor.pendingCount == 1 && !cursor.ShouldStage());

    cursor.CommitBatch(20);
    assert(cursor.pendingCount == 2 && cursor.ShouldStage());
    cursor.RetireOldest();
    cursor.RetireOldest();
    assert(cursor.pendingCount == 0);
    assert(cursor.retiredSq == 20);
    assert(cursor.OutstandingSq() == 0);
}

void TestOneCqePerBatchAndMixedOperations() {
    QueueModel q{8, 4, 3, 1};
    assert(q.Valid());
    assert(q.Submit(lifetchv2::PrefetchOperation::Prefetch, 2, 0, 1));
    assert(q.pendingCount == 1 && q.pendingPrefetch == 1);
    assert(q.pending[0].cqEnd - q.pending[0].cqBegin == 1);
    assert(!q.Submit(lifetchv2::PrefetchOperation::Prefetch, 1, 0, 2));
    assert(q.Submit(lifetchv2::PrefetchOperation::FinalMiss, 2, 0, 0));
    assert(q.pendingCount == 2 && q.pendingPrefetch == 1);

    // A third batch is staged, the oldest CQE is drained, then the staged
    // batch is published. This is the V2 requestWindow=2 behavior.
    assert(q.Submit(lifetchv2::PrefetchOperation::FinalMiss, 2, 1, 0));
    assert(!q.stagedValid);
    assert(q.pendingCount == 2);
    assert(q.pendingPrefetch == 0);
    assert(q.cqConsumer == 1);
    assert(q.retiredSq == 2);
    assert(q.nextSq == 6);

    assert(q.CompleteOldestSuccess());
    assert(q.CompleteOldestSuccess());
    assert(q.pendingCount == 0);
    assert(q.cqConsumer == 3);
    assert(q.retiredSq == q.nextSq);
}

void TestFinalFetchReserve() {
    QueueModel q{8, 4, 3, 1};
    assert(q.Submit(lifetchv2::PrefetchOperation::Prefetch, 5, 0, 1));
    assert(q.nextSq == 5);
    // Two SQ entries remain, less than the three-entry final-fetch reserve.
    assert(!q.Submit(lifetchv2::PrefetchOperation::Prefetch, 1, 0, 2));
    // Final miss repair may consume the reserved capacity.
    assert(q.Submit(lifetchv2::PrefetchOperation::FinalMiss, 2, 0, 0));
}

void TestSqRingWrapUsesMonotonicIndices() {
    QueueModel q{8, 4, 1, 0};
    q.nextSq = 6;
    q.retiredSq = 6;
    q.cqConsumer = 9;
    assert(q.Submit(lifetchv2::PrefetchOperation::FinalMiss, 3, 2, 0));
    assert(q.nextSq == 9);
    assert(q.pending[0].sqBegin == 6 && q.pending[0].sqEnd == 9);
    assert(q.SqSlot(6) == 6);
    assert(q.SqSlot(7) == 7);
    assert(q.SqSlot(8) == 0);
}

void TestObservedCqErrorPoisonsQueue() {
    QueueModel q{8, 4, 2, 1};
    assert(q.Submit(lifetchv2::PrefetchOperation::FinalMiss, 2, 0, 0));
    assert(q.CompleteOldestError());
    assert(q.cqConsumer == 1);
    assert(q.poisoned);
    assert(!q.Submit(lifetchv2::PrefetchOperation::Prefetch, 1, 0, 1));
}

void TestInvalidQueueGeometry() {
    QueueModel badSq{6, 4, 1, 1};
    QueueModel badCq{8, 2, 1, 1};
    assert(!badSq.Valid());
    assert(!badCq.Valid());
}

}  // namespace

int main() {
    TestQueueLedgerCursor();
    TestOneCqePerBatchAndMixedOperations();
    TestFinalFetchReserve();
    TestSqRingWrapUsesMonotonicIndices();
    TestObservedCqErrorPoisonsQueue();
    TestInvalidQueueGeometry();
    return 0;
}
