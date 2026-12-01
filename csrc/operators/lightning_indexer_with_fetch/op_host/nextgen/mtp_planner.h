
#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

extern "C" {
struct MtpPacked {
    uint32_t label, mode, n, merge, gate;
    uint32_t offsets[33];
    uint32_t tasks[256][4];
    uint32_t visible[64];
    uint32_t row_offsets[65];
    uint32_t row_ids[512];
    uint32_t features[9];
    uint32_t loads[32];
    double predicted, base;
};

int mtp_plan(const uint32_t*, const uint32_t*, int, MtpPacked*);
uint32_t mtp_workspace_bytes();
}

static_assert(std::is_standard_layout_v<MtpPacked>);
static_assert(std::is_trivially_copyable_v<MtpPacked>);
static_assert(offsetof(MtpPacked, offsets) == 20);
static_assert(offsetof(MtpPacked, tasks) == 152);
static_assert(offsetof(MtpPacked, visible) == 4248);
static_assert(offsetof(MtpPacked, row_offsets) == 4504);
static_assert(offsetof(MtpPacked, row_ids) == 4764);
static_assert(offsetof(MtpPacked, features) == 6812);
static_assert(offsetof(MtpPacked, loads) == 6848);
static_assert(offsetof(MtpPacked, predicted) == 6976);
static_assert(offsetof(MtpPacked, base) == 6984);
static_assert(sizeof(MtpPacked) == 6992);
