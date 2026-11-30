#pragma once
#include <cstddef>
#include <cstdint>
#include <type_traits>

struct MtpPacked;
namespace nextgen {
constexpr uint32_t kScoreMagic=0x42313631U;
constexpr uint32_t kLocalMagic=0x42313632U;
constexpr uint32_t kGlobalMagic=0x42313633U;
constexpr uint32_t kStageVersion=2;

// Host staging image; current stage bindings point at its individual fields.
// No device pointer, diagnostics, Visible copy or completion state in this image.
// Padding is explicitly zeroed before upload. Fixed capacity preserves addresses.
struct alignas(32) DevicePlan {
    alignas(32) uint32_t score_control[5];  // magic, version, H, N, trace
    alignas(32) uint32_t local_control[4];  // magic, version, H, N
    alignas(32) uint32_t global_control[4];
    alignas(32) uint32_t queue_offsets[33];
    alignas(32) uint32_t tasks[256][4];     // request, Q2 group, begin/end tile
    alignas(32) uint32_t row_offsets[65];
    alignas(32) uint32_t row_ids[512];      // 2*task_id + lane
};
static_assert(std::is_standard_layout_v<DevicePlan>);
static_assert(std::is_trivially_copyable_v<DevicePlan>);
static_assert(alignof(DevicePlan)==32);
static_assert(offsetof(DevicePlan,score_control)==0);
static_assert(offsetof(DevicePlan,local_control)==32);
static_assert(offsetof(DevicePlan,global_control)==64);
static_assert(offsetof(DevicePlan,queue_offsets)==96);
static_assert(offsetof(DevicePlan,tasks)==256);
static_assert(offsetof(DevicePlan,row_offsets)==4352);
static_assert(offsetof(DevicePlan,row_ids)==4640);
static_assert(sizeof(DevicePlan)==6688);

// CPU-only checked pack. H is the common physical Score row stride/capacity;
// key_lengths[b] is request b's actual physical K_b and may be shorter than H.
// Require 2K <= K_b <= H <= 512K, K_b aligned to 128 and H aligned to 256.
// visible[64] contains per-query exclusive visible ends; zero denotes padding.
// Device consumers reuse their existing device buffers. Output must be
// disjoint from inputs. On rejection output is unchanged.
// This is stage geometry only, not admission to production Finalizer/RuntimeShape.
// Returns 0, -1 (geometry/metadata), -2 (descriptor), -3 (visibility).
int PackDevicePlan(const MtpPacked& src,uint32_t h,const uint32_t* key_lengths,
                   const uint32_t* visible,DevicePlan& dst);
} // namespace nextgen
