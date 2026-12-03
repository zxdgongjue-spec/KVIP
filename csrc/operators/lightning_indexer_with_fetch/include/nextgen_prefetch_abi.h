#pragma once

#include <cstddef>
#include <cstdint>
#if !defined(__CCE_AICORE__)
#include <limits>
#include <type_traits>
#endif

namespace nextgen {

constexpr uint32_t kPrefetchMagic = 0x50524631U;  // "PRF1"
constexpr uint32_t kPrefetchAbiVersion = 3;
constexpr uint32_t kPrefetchAlignment = 128;
constexpr uint32_t kPrefetchQueries = 4;
constexpr uint32_t kPrefetchTopK = 2048;
constexpr uint32_t kPrefetchMaxCandidates = 2048;
constexpr uint32_t kPrefetchWqeBankSize = 256;
constexpr uint32_t kPrefetchQueryErrorStrideWords = 32;
constexpr uint32_t kPrefetchQueryFinalizeEpochWord = 2;
constexpr uint32_t kPrefetchFlagValidateGlobalStatus = 1U << 0;
constexpr uint32_t kPrefetchFlagValidateUpstreamStatus = 1U << 1;
constexpr uint32_t kPrefetchFlagValidateVisibleLengths = 1U << 2;

// Transport / completion state shared by the Service and unique Resolver CQ consumer.
constexpr uint32_t kPrefetchTransportFlagNoWork = 1U << 3;
constexpr uint32_t kPrefetchCompletionErrorDescriptor = 1U << 21;
constexpr uint32_t kPrefetchCompletionErrorState = 1U << 22;
constexpr uint32_t kPrefetchCompletionErrorQueue = 1U << 23;


enum PrefetchPhase : uint32_t {
    kPrefetchPhaseEmpty = 0,
    kPrefetchPhaseFiltered = 1,
    kPrefetchPhaseSubmitted = 2,
    kPrefetchPhaseFailed = 3,
    // CQ has been drained by the unique Generic LI Resolver (or no work existed).
    kPrefetchPhaseCompleted = 4,
};

enum PrefetchDeviceStatus : uint32_t {
    kPrefetchDeviceStatusUninitialized = 0,
    kPrefetchDeviceStatusRunning = 1,
    kPrefetchDeviceStatusSuccess = 2,
    kPrefetchDeviceStatusBadArgs = 4,
};

enum PrefetchLayoutStatus : int32_t {
    kPrefetchLayoutOk = 0,
    kPrefetchLayoutBadBatch = -1,
    kPrefetchLayoutBadHistory = -2,
    kPrefetchLayoutBadCapacity = -3,
    kPrefetchLayoutOverflow = -4,
    kPrefetchLayoutBadOutput = -5,
};

// Device-visible launch descriptor. All pointers are 64-bit addresses in the
// device address space. The descriptor is immutable while its stream consumes it.
struct alignas(64) NextgenPrefetchArgs {
    uint64_t context;              // rotating::Context*
    uint64_t global_topk_ids;      // int32[B][4][2048], read-only
    uint64_t workspace;            // PrefetchWorkspaceHeader + payload
    uint64_t streaming_workspace;  // pipeline_ab::Args; queryErrors must be valid
    uint64_t finalize_bindings;    // same device pointer array passed to Finalize

    uint32_t magic;
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t expected_global_epoch; // shared invocation epoch for Score/Local/Global

    uint32_t batch;
    uint32_t history;
    uint32_t resident;
    uint32_t token_bytes;

    uint32_t topk_row_stride;     // 2048 elements
    uint32_t topk_k;              // 2048
    uint32_t prefetch_limit;      // 0..2048 per request
    uint32_t candidate_capacity;  // P0: 2048 per request

    uint32_t service_blocks;      // P0: equals batch
    uint32_t wqe_bank_size;       // P0: 256
    uint32_t flags;               // Requires Global, Upstream and Visible validation
    uint32_t reserved0;

    uint64_t workspace_bytes;       // caller-provided allocation size in bytes
    uint64_t global_stage_status;   // Global StageLaneStatus[64]
    uint64_t global_stage_status_bytes; // exactly kStageStatusBytes

    // Score and Local publish physical AIV-lane status; Global publishes
    // logical query-row status. All three arrays use expected_global_epoch.
    uint64_t score_stage_status;       // Score StageLaneStatus[64]
    uint64_t score_stage_status_bytes; // exactly kStageStatusBytes
    uint64_t local_stage_status;       // Local StageLaneStatus[64]
    uint64_t local_stage_status_bytes; // exactly kStageStatusBytes
    uint64_t visible_lengths;          // uint32[B][4], exclusive causal ends
    uint64_t visible_lengths_bytes;    // exactly batch * 4 * sizeof(uint32_t)
    uint64_t reserved[2];
};
#if !defined(__CCE_AICORE__)
static_assert(std::is_standard_layout_v<NextgenPrefetchArgs>);
static_assert(std::is_trivially_copyable_v<NextgenPrefetchArgs>);
#endif
static_assert(alignof(NextgenPrefetchArgs) == 64);
static_assert(sizeof(NextgenPrefetchArgs) == 192);
static_assert(offsetof(NextgenPrefetchArgs, context) == 0);
static_assert(offsetof(NextgenPrefetchArgs, magic) == 40);
static_assert(offsetof(NextgenPrefetchArgs, batch) == 56);
static_assert(offsetof(NextgenPrefetchArgs, topk_row_stride) == 72);
static_assert(offsetof(NextgenPrefetchArgs, service_blocks) == 88);
static_assert(offsetof(NextgenPrefetchArgs, workspace_bytes) == 104);
static_assert(offsetof(NextgenPrefetchArgs, global_stage_status) == 112);
static_assert(offsetof(NextgenPrefetchArgs, global_stage_status_bytes) == 120);
static_assert(offsetof(NextgenPrefetchArgs, score_stage_status) == 128);
static_assert(offsetof(NextgenPrefetchArgs, score_stage_status_bytes) == 136);
static_assert(offsetof(NextgenPrefetchArgs, local_stage_status) == 144);
static_assert(offsetof(NextgenPrefetchArgs, local_stage_status_bytes) == 152);
static_assert(offsetof(NextgenPrefetchArgs, visible_lengths) == 160);
static_assert(offsetof(NextgenPrefetchArgs, visible_lengths_bytes) == 168);
static_assert(offsetof(NextgenPrefetchArgs, reserved) == 176);

// The header and all payload sections are independently 128-byte aligned.
// Offsets are relative to the beginning of the Workspace allocation.
struct alignas(128) PrefetchWorkspaceHeader {
    uint32_t magic;
    uint32_t abi_version;
    uint32_t struct_bytes;
    uint32_t flags;

    uint32_t batch;
    uint32_t history;
    uint32_t bitmap_words_per_request;
    uint32_t candidate_capacity;

    uint32_t request_state_offset;
    uint32_t request_state_stride_bytes;
    uint32_t bitmap_offset;
    uint32_t bitmap_stride_bytes;

    uint32_t candidate_ids_offset;
    uint32_t candidate_ids_stride_bytes;
    uint32_t total_bytes;
    uint32_t reserved0;

    // Written only by AIV block 0. This fixed header field remains addressable
    // even when the variable payload layout is invalid.
    uint32_t validation_status;
    uint32_t reserved1;
    uint64_t reserved[7];
};
#if !defined(__CCE_AICORE__)
static_assert(std::is_standard_layout_v<PrefetchWorkspaceHeader>);
static_assert(std::is_trivially_copyable_v<PrefetchWorkspaceHeader>);
#endif
static_assert(alignof(PrefetchWorkspaceHeader) == 128);
static_assert(sizeof(PrefetchWorkspaceHeader) == 128);

// One request has exactly one writer in the P0 Prefetch Kernel.
// CQ completion is written by the existing unique CompletePrefetch consumer;
// the Prefetch Kernel must not claim DATA_READY on Doorbell success.
struct alignas(128) PrefetchRequestState {
    uint32_t generation;
    uint32_t phase;
    uint32_t error;
    uint32_t candidate_count;
    uint32_t accepted_count;
    uint32_t submitted_wqes;
    uint32_t submitted_batches;
    uint32_t completed_batches;

    // Candidate prefix scan reuses this 64-byte region during P0-B.
    // P0-C initializes the transport view after candidate generation.
    union {
        uint32_t prefix_scratch[16];
        struct {
            uint64_t sq_head_begin;
            uint64_t sq_head_end;
            uint64_t cq_consumer_begin;
            uint64_t cq_consumer_end;
            uint32_t flags;
            uint32_t owner;
            uint32_t service_block;
            uint32_t reserved0;
        } transport;
    };
    uint32_t reserved[8];
};
#if !defined(__CCE_AICORE__)
static_assert(std::is_standard_layout_v<PrefetchRequestState>);
static_assert(std::is_trivially_copyable_v<PrefetchRequestState>);
#endif
static_assert(alignof(PrefetchRequestState) == 128);
static_assert(sizeof(PrefetchRequestState) == 128);

#if !defined(__CCE_AICORE__)
// Checked host-side layout calculation. It performs no allocation and does not
// mutate output on failure. The returned offsets describe:
//   Header[1], RequestState[B], Bitmap[B][ceil(H/32)], CandidateIds[B][capacity].
inline int32_t ComputePrefetchWorkspaceLayout(
    uint32_t batch,
    uint32_t history,
    uint32_t candidate_capacity,
    PrefetchWorkspaceHeader* output) noexcept {
    if (!output) {
        return kPrefetchLayoutBadOutput;
    }
    if (batch != 16) {
        return kPrefetchLayoutBadBatch;
    }
    if (history < 32768 || history > 524288 || (history % 256) != 0) {
        return kPrefetchLayoutBadHistory;
    }
    if (candidate_capacity != kPrefetchMaxCandidates) {
        return kPrefetchLayoutBadCapacity;
    }

    const uint64_t bitmap_words = (uint64_t(history) + 31U) / 32U;
    const uint64_t bitmap_bytes = bitmap_words * sizeof(uint32_t);
    const uint64_t bitmap_stride =
        (bitmap_bytes + kPrefetchAlignment - 1U) &
        ~uint64_t(kPrefetchAlignment - 1U);
    const uint64_t state_stride = sizeof(PrefetchRequestState);
    const uint64_t candidate_stride =
        uint64_t(candidate_capacity) * sizeof(int32_t);

    const uint64_t state_offset = sizeof(PrefetchWorkspaceHeader);
    const uint64_t bitmap_offset = state_offset + uint64_t(batch) * state_stride;
    const uint64_t candidate_offset = bitmap_offset + uint64_t(batch) * bitmap_stride;
    const uint64_t total_unaligned =
        candidate_offset + uint64_t(batch) * candidate_stride;
    const uint64_t total =
        (total_unaligned + kPrefetchAlignment - 1U) &
        ~uint64_t(kPrefetchAlignment - 1U);

    if (bitmap_words > std::numeric_limits<uint32_t>::max() ||
        bitmap_stride > std::numeric_limits<uint32_t>::max() ||
        state_offset > std::numeric_limits<uint32_t>::max() ||
        bitmap_offset > std::numeric_limits<uint32_t>::max() ||
        candidate_offset > std::numeric_limits<uint32_t>::max() ||
        candidate_stride > std::numeric_limits<uint32_t>::max() ||
        total > std::numeric_limits<uint32_t>::max()) {
        return kPrefetchLayoutOverflow;
    }

    PrefetchWorkspaceHeader layout{};
    layout.magic = kPrefetchMagic;
    layout.abi_version = kPrefetchAbiVersion;
    layout.struct_bytes = sizeof(PrefetchWorkspaceHeader);
    layout.batch = batch;
    layout.history = history;
    layout.bitmap_words_per_request = static_cast<uint32_t>(bitmap_words);
    layout.candidate_capacity = candidate_capacity;
    layout.request_state_offset = static_cast<uint32_t>(state_offset);
    layout.request_state_stride_bytes = static_cast<uint32_t>(state_stride);
    layout.bitmap_offset = static_cast<uint32_t>(bitmap_offset);
    layout.bitmap_stride_bytes = static_cast<uint32_t>(bitmap_stride);
    layout.candidate_ids_offset = static_cast<uint32_t>(candidate_offset);
    layout.candidate_ids_stride_bytes = static_cast<uint32_t>(candidate_stride);
    layout.total_bytes = static_cast<uint32_t>(total);

    *output = layout;
    return kPrefetchLayoutOk;
}
#endif  // !defined(__CCE_AICORE__)

}  // namespace nextgen
