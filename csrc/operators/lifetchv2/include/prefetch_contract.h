#pragma once

#include <stddef.h>
#include <stdint.h>

namespace lifetchv2 {

// "LPF2" in little-endian byte order. The extension is intentionally separate
// from ScoreBindings so the existing 224-byte Native ABI remains unchanged.
constexpr uint32_t kPrefetchExtensionMagic = 0x3246504cU;
constexpr uint32_t kPrefetchExtensionLegacyVersion = 1;
constexpr uint32_t kPrefetchExtensionVersion = 2;

// Version 2 uses one bounded classification window per Query. Each record
// stores {token, class}; the four disjoint Query slices follow a 16-word header.
constexpr uint32_t kPrefetchScanWindow = 256;
constexpr uint32_t kPrefetchClassScratchHeaderWords = 16;
constexpr uint32_t kPrefetchClassScratchQueryCount = 4;
constexpr uint32_t kPrefetchClassScratchRecordWords = 2;
constexpr uint32_t kPrefetchClassScratchRowWords =
    kPrefetchClassScratchHeaderWords +
    kPrefetchClassScratchQueryCount * kPrefetchScanWindow *
        kPrefetchClassScratchRecordWords;
constexpr uint32_t kPrefetchScratchScanLimitWord = 0;
constexpr uint32_t kPrefetchScratchWindowCountWord = 1;
constexpr uint32_t kPrefetchScratchMaxValidWord = 2;
constexpr uint32_t kPrefetchScratchPlanStatusWord = 3;
constexpr uint32_t kPrefetchScratchStopScanWord = 4;
constexpr uint32_t kPrefetchScratchBudgetTicksWord = 5;
constexpr uint32_t kPrefetchScratchRankBeginWord = 6;
constexpr uint32_t kPrefetchScratchRecordTokenWord = 0;
constexpr uint32_t kPrefetchScratchRecordClassWord = 1;
static_assert(kPrefetchClassScratchRowWords == 2064U,
    "Q-parallel Prefetch scratch geometry changed; update the host allocator");
static_assert((kPrefetchClassScratchRowWords * sizeof(uint32_t)) % 64U == 0,
    "Q-parallel Prefetch scratch rows must be cache-line aligned");

// Set when the rank-major scan stops after collecting the safe admission prefix.
constexpr uint32_t kPrefetchScanLimitedFlag = 1U << 31;

enum class PrefetchSchedulerMode : uint32_t {
    Native = 0,
    NextGen = 1,
};

enum class PrefetchMode : uint32_t {
    Disabled = 0,
    PostScoreChunk = 1,
    ScoreProgress = 2,
};

enum class PrefetchOperation : uint32_t {
    Prefetch = 1,
    FinalMiss = 2,
};

enum class PrefetchSlotState : uint32_t {
    Empty = 0,
    Reserved = 1,
    Submitted = 2,
    CqCompleted = 3,
    MappingCommitted = 4,
    Consumable = 5,
    Failed = 6,
};

enum class PrefetchLedgerState : uint32_t {
    Empty = 0,
    Submitted = 1,
    Completed = 2,
    Failed = 3,
};

// One cache-line header followed by a history-sized token deduplication bitmap.
// The bitmap starts immediately after this header; each row is 64-byte aligned.
struct alignas(64) PrefetchCandidateState {
    uint32_t generation;
    uint32_t epoch;
    uint32_t candidateCount;
    uint32_t admittedCount;
    uint32_t invalidCount;
    uint32_t duplicateCount;
    uint32_t truncatedCount;
    uint32_t status;
    uint32_t completedCount;
    uint32_t flags;
    uint32_t bitmapWords;
    uint32_t reserved[5];
};
static_assert(sizeof(PrefetchCandidateState) == 64);
static_assert(alignof(PrefetchCandidateState) == 64);

constexpr uint32_t PrefetchBitmapWords(uint32_t history) {
    return (history + 31U) / 32U;
}

constexpr uint32_t PrefetchStateStrideWords(uint32_t history) {
    const uint32_t words = 16U + PrefetchBitmapWords(history);
    return (words + 15U) & ~15U;
}

enum PrefetchWorkFlags : uint32_t {
    PrefetchWorkNone = 0,
    PrefetchWorkEmpty = 1U << 0,
    PrefetchWorkFinal = 1U << 1,
};

// One item describes one contiguous Score tile range owned by one producer.
// tileBegin/tileEnd and completedTileEnd are exclusive tile indices, not tokens.
struct alignas(64) PrefetchWorkItem {
    uint32_t workItemId;
    uint32_t row;
    uint32_t producer;
    uint32_t generation;
    uint32_t tileBegin;
    uint32_t tileEnd;
    uint32_t flags;
    uint32_t reserved[9];
};
static_assert(sizeof(PrefetchWorkItem) == 64);
static_assert(alignof(PrefetchWorkItem) == 64);

// One record per WorkItem. The producer is the sole writer. A progress update
// may advance completedTileEnd only after the corresponding Score writes are
// visible to the Prefetch consumer. Publication ordering is implemented by the
// device integration, not by this layout-only contract.
struct alignas(128) PrefetchProgressRecord {
    uint32_t generation;
    uint32_t workItemId;
    uint32_t row;
    uint32_t producer;
    uint32_t tileBegin;
    uint32_t tileEnd;
    uint32_t completedTileEnd;
    uint32_t flags;
    uint64_t publishSequence;
    uint64_t reserved[11];
};
static_assert(sizeof(PrefetchProgressRecord) == 128);
static_assert(alignof(PrefetchProgressRecord) == 128);

// Reservation state is separate from tokenToSlot and pendingSlots. In
// particular, an in-flight Prefetch must not become a visible Cache Hit.
struct alignas(64) PrefetchSlotRecord {
    uint32_t token;
    uint32_t physicalSlot;
    uint32_t victimToken;
    uint32_t generation;
    uint32_t epoch;
    uint32_t state;
    uint32_t operation;
    uint32_t flags;
    // In trace-only diagnostics, record[0].reserved[0] carries fused
    // address+slot validation ticks; [1] is zero; [2] is slot publication;
    // [3] is slot flush. These words are untouched in normal execution.
    uint32_t reserved[8];
};
static_assert(sizeof(PrefetchSlotRecord) == 64);

// One ledger record represents one submitted batch on the existing V2 Jetty.
// SQ/CQ indices are monotonic queue indices; end values are exclusive.
struct alignas(64) PrefetchQueueLedgerRecord {
    uint64_t sqBegin;
    uint64_t sqEnd;
    uint64_t cqBegin;
    uint64_t cqEnd;
    uint64_t epoch;
    uint32_t row;
    uint32_t tokenBegin;
    uint32_t tokenCount;
    uint32_t slotBegin;
    uint32_t operation;
    uint32_t state;
};
static_assert(sizeof(PrefetchQueueLedgerRecord) == 64);
static_assert(alignof(PrefetchQueueLedgerRecord) == 64);

// Passed separately from ScoreBindings by a future extended launch entry.
// Native legacy launch continues to pass only ScoreBindings.
struct alignas(128) PrefetchBindingsExt {
    uint32_t magic;
    uint32_t version;
    uint32_t bytes;
    uint32_t flags;

    uint32_t schedulerMode;
    uint32_t prefetchMode;
    uint32_t workItemCount;
    uint32_t progressRecordCount;

    uint64_t workPlan;
    uint64_t progressRecords;
    uint64_t candidateBuffer;
    uint64_t candidateState;
    uint64_t slotRecords;
    uint64_t queueLedger;

    uint32_t candidateCapacity;
    uint32_t slotCapacity;
    uint32_t requestLimit;
    uint32_t transportLimit;

    uint32_t windowLimit;
    uint32_t finalFetchSqReserve;
    uint32_t finalFetchCqReserve;
    uint32_t maxEpochs;

    uint32_t generation;
    uint32_t prefetchRankStart;
    // Version 1 requires zero. Version 2 points to [batch][scratchRowWords].
    uint64_t candidateClassScratch;
};
static_assert(sizeof(PrefetchBindingsExt) == 128);
static_assert(alignof(PrefetchBindingsExt) == 128);
static_assert(offsetof(PrefetchBindingsExt, workPlan) == 32);
static_assert(offsetof(PrefetchBindingsExt, queueLedger) == 72);
static_assert(offsetof(PrefetchBindingsExt, candidateCapacity) == 80);
static_assert(offsetof(PrefetchBindingsExt, generation) == 112);
static_assert(offsetof(PrefetchBindingsExt, prefetchRankStart) == 116);
static_assert(offsetof(PrefetchBindingsExt, candidateClassScratch) == 120);

}  // namespace lifetchv2
