#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_LIDU_INLINE __simt_callee__ inline
#else
#define LIFETCH_V2_LIDU_INLINE inline
#endif

namespace lifetchv2 {

constexpr uint32_t kUnmapped = UINT32_MAX;

enum class LiduStatus : uint32_t {
    Ok,
    InvalidCandidate,
    InsufficientSlots,
    QueueCapacity,
    TransportFailure,
    InvalidTransportAddress,
};

// Read the resident mapping before any victim is replaced.
LIFETCH_V2_LIDU_INLINE uint32_t ResidentHit(uint32_t slot, uint32_t resident) {
    return slot < resident ? slot : kUnmapped;
}

}  // namespace lifetchv2

#undef LIFETCH_V2_LIDU_INLINE
