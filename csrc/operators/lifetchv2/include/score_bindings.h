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

// A cache line per Q avoids sharing flags or trace writes across AIVs.
struct alignas(128) PostTrace {
    uint64_t ready, start, topkDone, liduDone, postDone, cqDone, commitDone;
    uint64_t scoreBegin, scoreEnd;
    uint64_t topkLoad, topkSelect, topkMerge, topkWrite;
    uint64_t firstWqe, creditStats, topkDetail;
};
static_assert(sizeof(PostTrace) == 128);

constexpr uint32_t kPostQueries = 4;
constexpr uint32_t kPostLineWords = 32;
enum PostWord : uint32_t { Stage, Error, MissCount, CqError };
enum PostStage : uint32_t { Classified = 1, Compacted, Validated, Posted, Completed };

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
    uint64_t uniqueTokens;  // Dense list per row, partitioned for mapping updates.
    uint64_t destinations;  // Physical slots in the same row-wide order.
    uint64_t outputSlots;
    uint64_t rowStatus;
    uint64_t missCounts;
    uint64_t addresses;   // Canonical DDR address per row and history position.
    uint64_t slotToToken;
    uint64_t jettys;      // Exactly one JettyBinding per post AIV.
    uint64_t postTrace;  // Optional PostTrace[batch][4].
    uint64_t postState;  // uint32[batch][29][32].
    uint64_t terminalArgs;  // Per-AIV V1 queue arguments.
    uint64_t templates;     // Per-AIV V1 WQE templates.
    uint64_t terminalPosts; // Per-row/Q V1 publish records.
    uint64_t routes;        // V1 output routing descriptor with inactive routes for V2.
    uint32_t tokenBytes;
    uint32_t outputStride;
    uint32_t resident;    // At most 65,536 slots per request.
    uint32_t lruCount;
    uint64_t maxInflightWqes; // Total READ credits across the post AIVs. Zero disables the cap.
};

static_assert(sizeof(ScoreBindings) == 32 * sizeof(uint64_t));

}  // namespace lifetchv2
