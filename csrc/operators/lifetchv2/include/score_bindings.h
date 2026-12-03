#pragma once

#include <stdint.h>

namespace lifetchv2 {

// All addresses are device pointers. Keep ready storage private to each
// in-flight invocation and zero it before launch, including graph replay.
struct JettyBinding {
    uint64_t entity;
    uint64_t queue;
    uint64_t registeredAddressDelta;
};

// One cache line per row. TopK begins after all score producers publish.
struct alignas(128) PostTrace {
    uint64_t ready, topkDone, liduDone, postDone, outputDone, cqDone, commitDone, classifyDone;
    uint64_t scoreBegin, scoreEnd;
    uint64_t topkLoad, topkSelect, topkMerge, topkWrite;
    uint64_t reserved;
    uint64_t topkDetail;  // Caller-owned diagnostic switch.
};
static_assert(sizeof(PostTrace) == 128);

struct ScoreBindings {
    uint64_t query;
    uint64_t key;
    uint64_t weights;
    uint64_t queryScale;
    uint64_t keyScale;
    uint64_t queryLengths;
    uint64_t keyLengths;
    uint64_t blockTable;
    uint64_t scores;
    uint64_t ready;
    uint64_t selected;
    uint64_t queryEnds;  // Optional exclusive visibility limit for each query.
    uint64_t tokenToSlot; // Resident tokens map one-to-one to slots within each row.
    uint64_t lru;
    uint64_t pendingSlots;
    uint64_t uniqueTokens;
    uint64_t destinations;
    uint64_t outputSlots;
    uint64_t rowStatus;
    uint64_t missCounts;
    uint64_t addresses;   // Canonical DDR address per row and history position.
    uint64_t slotToToken;
    uint64_t jettys;      // Exactly one JettyBinding per post AIV.
    uint64_t postTrace;  // Optional PostTrace[batch].
    uint32_t tokenBytes;
    uint32_t outputStride;
    uint32_t resident;    // At most 65,536 slots per request.
    uint32_t lruCount;
};

static_assert(sizeof(ScoreBindings) == 26 * sizeof(uint64_t));

}  // namespace lifetchv2
