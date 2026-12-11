#pragma once

#include <stdint.h>

namespace lifetchv2 {

// All addresses are device pointers. Keep ready storage private to each
// in-flight invocation and zero it before launch, including graph replay.
// A cache line per Q avoids sharing flags or trace writes across AIVs.
struct alignas(128) PostTrace {
    uint64_t ready, start, topkDone, liduDone, postDone, cqDone, commitDone;
    uint64_t scoreBegin, scoreEnd;
    uint64_t topkLoad, topkSelect, topkMerge, topkWrite;
    uint64_t reserved[2], topkDetail;
};
static_assert(sizeof(PostTrace) == 128);

// One row can contribute at most one miss per selected entry in the four Qs.
constexpr uint32_t kFetchRequestsPerRow = 4 * 2048;

// Post reserves a ticket and global descriptor range in one atomic operation.
constexpr uint32_t kFetchOffsetBits = 19;
constexpr uint32_t kFetchOffsetMask = (1U << kFetchOffsetBits) - 1;
// Convert the end of a global striped descriptor range into this lane's
// exclusive completion cursor. FIFO positions start at zero per invocation.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr uint32_t FetchLaneEnd(uint32_t end, uint32_t lanes, uint32_t lane) {
    return end / lanes + (lane < end % lanes);
}

// A lane participates only if the row actually placed a descriptor on it.
#if defined(__CCE_AICORE__)
__aicore__
#endif
constexpr bool FetchLaneCoversRow(uint32_t first, uint32_t end, uint32_t lanes,
                                  uint32_t lane, uint32_t completed) {
    const uint32_t required = FetchLaneEnd(end, lanes, lane);
    return required == FetchLaneEnd(first, lanes, lane) || completed >= required;
}

constexpr uint32_t kFetchTraceCapacity = 4096;
enum FetchPhase : uint64_t { FifoWait = 1, SubmitReads, WaitCq, SubmitGap };

struct FetchBindings {
    uint64_t remote, slots, indices, offsets;
    uint64_t tail, fifo, completion, trace;
    uint64_t entities, queues, output;
    uint32_t jettysPerCore, inflightTotal, laneStride, pipelineConfig; // Low 8 bits: depth. Upper 24 bits: submit gap in ticks.
};
static_assert(sizeof(FetchBindings) == 104);

constexpr uint32_t kPostLineWords = 32;
enum PostWord : uint32_t { Stage, Error, MissCount, CqError, };
enum PostStage : uint32_t { SlotsExpanded = 1, Validated = 3, Posted, Completed };

// Device pointers. Each output column is int32[capacity], count is int32[1].
// The compact count is published once conversion finishes. Consumers must
// also observe the invocation's final row statuses before using the plan.
struct GatherBindings {
    uint64_t indices, offsets, outputIndices, count;
    uint32_t capacity, layerGroups, ownerGroup, qcap;
};
static_assert(sizeof(GatherBindings) == 6 * sizeof(uint64_t));

// Strides in elements. These three persistent tables use rowOwners.
// If modelRows is set, it maps every packed Q, including padding, to a unique
// model row. logicalOutput and lruOutput replace ScoreBindings::selected and
// ScoreBindings::outputSlots. Each holds batch * 4 rows of 2048 int32 values.
// If sfaOutput is null, SFA and LRU share lruOutput. Otherwise, SFA stores the
// interleaved slot numbers and LRU stores request-local slots. statusOutput
// is a compact int32[batch] with final statuses in graph-row order.
// Bits 0–8 carry post status, bits 9–15 the CQ error, and bits 16–31 the CQE status bytes.
// tokenStride stores element stride and reserves its high bit for int16 maps.
constexpr uint32_t kCompactTokenMap = 1U << 31;
struct OwnerStateLayout {
    uint32_t tokenStride, slotStride, addressStride, tokenCapacity;
    uint64_t modelRows, logicalOutput, lruOutput, sfaOutput, statusOutput;
    uint32_t sfaWidth, sfaLane;
};
static_assert(sizeof(OwnerStateLayout) == 64);

// A flag in addressStride marks service launches with graph-row Target pages.
constexpr uint32_t kPagedTarget = 1U << 31;
constexpr uint32_t kPagedDdr = 1U << 30;
struct PagedOwnerStateLayout {
    OwnerStateLayout owner;
    uint64_t blockTable, entries;
    uint64_t blockStride;
    uint64_t ddrTokenStride;  // Present when kPagedDdr is set.
};

// Initial fused C8 ABI uses dense request-local pages and full Q4.
struct SfaBindings {
    uint64_t query, pageTable, queryEnds, output, trace;
    float scale;
    uint32_t attentionHeads;
    uint64_t physicalIndices;  // Workspace used by the GLM53 SFA backend.
};
static_assert(sizeof(SfaBindings) == 56);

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
    uint64_t outputSlots;  // Per-query row-local slots (including the ABC ring).
    uint64_t rowStatus;
    uint64_t missCounts;
    uint64_t addresses;   // Canonical DDR address per row and history position.
    uint64_t slotToToken;
    uint64_t sfaBindings;  // Optional SfaBindings pointer.
    uint64_t postTrace;  // Optional PostTrace[batch][4].
    uint64_t postState;  // uint32[batch][29][32].
    uint64_t sfaDependencies;  // Optional uint32[(batch + fetchAivs) * kPostLineWords].
    // Each row line is {one-based global READ end, one-based READ count}.
    // Each subsequent Fetch lane line contains its exclusive completed READ cursor.
    uint32_t tokenBytes;
    uint32_t outputStride;
    uint32_t resident;    // At most 65,536 slots per request.
    uint32_t lruCount;
    uint64_t lruBitmap;  // Optional per-row uint32 bitmap of occupied eviction candidates.
    uint64_t rowOwners;   // Optional uint32[batch]: output pool owner, defaults to graph row.
    uint64_t tailBounds;  // Optional uint32[batch][2]: [committed, writeEnd) per graph row.
    uint64_t outputSlotStep;  // 0/1 for dense KV; 4 for one layer in interleaved HBM.
};

static_assert(sizeof(ScoreBindings) == 32 * sizeof(uint64_t));

}  // namespace lifetchv2
