#include "nextgen_prefetch_abi.h"

#include <cstdint>
#include <cstdio>
#include <cstring>

namespace {

bool CheckLayout(uint32_t batch, uint32_t history, uint32_t expectedBytes) {
    nextgen::PrefetchWorkspaceHeader layout{};
    const int32_t rc = nextgen::ComputePrefetchWorkspaceLayout(
        batch, history, nextgen::kPrefetchMaxCandidates, &layout);
    if (rc != nextgen::kPrefetchLayoutOk) {
        std::fprintf(stderr, "layout rejected: batch=%u history=%u rc=%d\n",
                     batch, history, rc);
        return false;
    }

    const uint64_t stateBegin = layout.request_state_offset;
    const uint64_t stateEnd = stateBegin +
        uint64_t(batch) * layout.request_state_stride_bytes;
    const uint64_t bitmapBegin = layout.bitmap_offset;
    const uint64_t bitmapEnd = bitmapBegin +
        uint64_t(batch) * layout.bitmap_stride_bytes;
    const uint64_t candidateBegin = layout.candidate_ids_offset;
    const uint64_t candidateEnd = candidateBegin +
        uint64_t(batch) * layout.candidate_ids_stride_bytes;

    if (layout.magic != nextgen::kPrefetchMagic ||
        layout.abi_version != nextgen::kPrefetchAbiVersion ||
        layout.struct_bytes != sizeof(layout) ||
        layout.batch != batch || layout.history != history ||
        layout.bitmap_words_per_request != (history + 31U) / 32U ||
        layout.candidate_capacity != nextgen::kPrefetchMaxCandidates ||
        layout.validation_status != nextgen::kPrefetchDeviceStatusUninitialized ||
        layout.request_state_offset != sizeof(layout) ||
        layout.request_state_stride_bytes != sizeof(nextgen::PrefetchRequestState) ||
        layout.candidate_ids_stride_bytes !=
            nextgen::kPrefetchMaxCandidates * sizeof(int32_t) ||
        stateEnd > bitmapBegin || bitmapEnd > candidateBegin ||
        candidateEnd > layout.total_bytes ||
        (layout.request_state_offset % nextgen::kPrefetchAlignment) != 0 ||
        (layout.bitmap_offset % nextgen::kPrefetchAlignment) != 0 ||
        (layout.bitmap_stride_bytes % nextgen::kPrefetchAlignment) != 0 ||
        (layout.candidate_ids_offset % nextgen::kPrefetchAlignment) != 0 ||
        (layout.total_bytes % nextgen::kPrefetchAlignment) != 0 ||
        layout.total_bytes != expectedBytes) {
        std::fprintf(stderr,
                     "layout invariant failed: batch=%u history=%u total=%u expected=%u\n",
                     batch, history, layout.total_bytes, expectedBytes);
        return false;
    }

    std::printf("LAYOUT_PASS batch=%u history=%u bitmap_stride=%u total=%u\n",
                batch, history, layout.bitmap_stride_bytes, layout.total_bytes);
    return true;
}

bool CheckReject(uint32_t batch, uint32_t history, uint32_t capacity,
                 int32_t expectedRc) {
    nextgen::PrefetchWorkspaceHeader output;
    std::memset(&output, 0xA5, sizeof(output));
    nextgen::PrefetchWorkspaceHeader before;
    std::memcpy(&before, &output, sizeof(output));

    const int32_t rc = nextgen::ComputePrefetchWorkspaceLayout(
        batch, history, capacity, &output);
    if (rc != expectedRc ||
        std::memcmp(&before, &output, sizeof(output)) != 0) {
        std::fprintf(stderr,
                     "reject invariant failed: batch=%u history=%u capacity=%u rc=%d expected=%d\n",
                     batch, history, capacity, rc, expectedRc);
        return false;
    }
    return true;
}

}  // namespace

int main() {
    if (nextgen::ComputePrefetchWorkspaceLayout(
            16, 32768, nextgen::kPrefetchMaxCandidates, nullptr) !=
        nextgen::kPrefetchLayoutBadOutput) {
        return 3;
    }

    static_assert(sizeof(nextgen::NextgenPrefetchArgs) == 192);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, score_stage_status) == 128);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, score_stage_status_bytes) == 136);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, local_stage_status) == 144);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, local_stage_status_bytes) == 152);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, visible_lengths) == 160);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, visible_lengths_bytes) == 168);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, workspace_bytes) == 104);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, global_stage_status) == 112);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, global_stage_status_bytes) == 120);
    static_assert(sizeof(nextgen::PrefetchWorkspaceHeader) == 128);
    static_assert(offsetof(nextgen::PrefetchWorkspaceHeader, validation_status) == 64);
    static_assert(sizeof(nextgen::PrefetchRequestState) == 128);

    if (!CheckLayout(16, 32768, 198784) ||
        !CheckLayout(16, 65536, 264320) ||
        !CheckLayout(16, 131072, 395392) ||
        !CheckLayout(16, 524288, 1181824)) {
        return 1;
    }

    if (!CheckReject(0, 32768, 2048, nextgen::kPrefetchLayoutBadBatch) ||
        !CheckReject(15, 32768, 2048, nextgen::kPrefetchLayoutBadBatch) ||
        !CheckReject(17, 32768, 2048, nextgen::kPrefetchLayoutBadBatch) ||
        !CheckReject(16, 0, 2048, nextgen::kPrefetchLayoutBadHistory) ||
        !CheckReject(16, 16384, 2048, nextgen::kPrefetchLayoutBadHistory) ||
        !CheckReject(16, 33000, 2048, nextgen::kPrefetchLayoutBadHistory) ||
        !CheckReject(16, 524544, 2048, nextgen::kPrefetchLayoutBadHistory) ||
        !CheckReject(16, 32768, 1024, nextgen::kPrefetchLayoutBadCapacity)) {
        return 2;
    }

    std::puts("NEXTGEN_PREFETCH_WORKSPACE_LAYOUT_PASS");
    return 0;
}
