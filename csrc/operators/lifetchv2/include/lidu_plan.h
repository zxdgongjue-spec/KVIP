#pragma once

#include <stdint.h>

namespace lifetchv2 {

constexpr uint32_t kUnmapped = UINT32_MAX;

enum class LiduStatus : uint32_t {
    Ok,
    InvalidCandidate,
    InsufficientSlots,
    QueueCapacity,
    TransportFailure,
    InvalidTransportAddress,
    GatherCapacity = 1U << 8,
    SplitExportList = 1U << 9,
};

}  // namespace lifetchv2
