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
constexpr uint32_t kFetchTraceCapacity = 4096;
enum FetchPhase : uint64_t { FifoWait = 1, SubmitReads, WaitCq, SubmitGap, PackCcu };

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

// lifetch_v2_launch_model_export uses this layout. Reserved Fetch AIVs remain idle.
// Destination indices are measured in 656-byte slots in the bound HBM tensor.
struct ExportGatherBindings {
    GatherBindings gather;
    uint64_t outputCapacity;
};
static_assert(sizeof(ExportGatherBindings) == 7 * sizeof(uint64_t));
// One entry per score round, in schedule order. Repeat the same (gather, ready)
// pair across consecutive rounds to publish them together as one GET list.
// Lists have disjoint gather storage, counters and private 128-byte signal lines.
// The consumer waits for uint64 value 1 in word 0. Trace writes the release tick
// in word 1. Clear the lines before forking the consumer on every replay.
struct RoundExportBinding {
    uint64_t gather;  // device address of one ExportGatherBindings
    uint64_t ready;   // base of the private 128-byte line, kept alive through join
};
static_assert(sizeof(RoundExportBinding) == 2 * sizeof(uint64_t));
// An opted-in export assigns descriptor ranges as rows become ready. The
// low bits still give the number of bound output slots. Each row reports
// its actual range through ExportFirst/ExportCount in postState.
constexpr uint64_t kExportUnorderedRows = uint64_t{1} << 63;
// Ordered persistent exports only. The first two int32[capacity] columns now
// share one uint64[capacity] allocation for raw, unregistered block addresses.
// The last column is uint32: 25-bit destination slot and 7-bit token in page.
// KVAF still checks both registered memory regions when translating addresses.
constexpr uint64_t kExportPreResolved = uint64_t{1} << 62;
// Only the embedded, ordered six- or seven-worker striped Post can delegate Q1's map
// slice to the other three Qs. Eager exports still see the same capacity.
constexpr uint64_t kExportFastPublish = uint64_t{1} << 61;
// Extended bindings require full four-row striped Post groups. A boundary
// is a 64-byte count line and (remote, destination) pairs. Six workers use
// 384 slots. All seven-worker modes allocate room for two complete stripes.
// UINT64_MAX in the count poisons subsequent lists in the same replay.
constexpr uint64_t kExportAligned = uint64_t{1} << 60;
constexpr uint32_t kExportStripeReads = 6 * 64;
constexpr uint32_t kExportCarryWords = 8 + 2 * kExportStripeReads;
constexpr uint32_t kExportCarryWords7 = 8 + 2 * (2 * 7 * 64);
struct AlignedGatherBindings {
    ExportGatherBindings output;
    uint64_t prevCarry, nextCarry;
};
static_assert(sizeof(AlignedGatherBindings) == 9 * sizeof(uint64_t));
constexpr uint32_t kPackedSlotLimit = 1U << 25;
struct PreResolvedGatherBindings {
    ExportGatherBindings output;
    uint64_t addresses; // uint64[tableCapacity] page bases
    uint64_t valid;     // uint8[tableCapacity]
    uint64_t tableCapacity;
};
static_assert(sizeof(PreResolvedGatherBindings) == 10 * sizeof(uint64_t));

// postState[row][26][1..3] describes this row's range in the three output columns.
// Ready is published only after all writes. A ready empty row has count zero.
constexpr uint32_t kGatherPrefixLine = 26;
enum ExportRowWord : uint32_t { ExportFirst = 1, ExportCount, ExportState };
enum ExportRowState : uint32_t { ExportPending, ExportReady, ExportFailed };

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
    uint64_t reservedTransport;
    uint64_t postTrace;  // Optional PostTrace[batch][4].
    uint64_t postState;  // uint32[batch][29][32].
    uint64_t reservedTemplates;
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
