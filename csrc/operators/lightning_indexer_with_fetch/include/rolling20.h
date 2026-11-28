// Fixed-Q4, 20 request owners with one cube and two vector lanes per owner.
// The first window has no cold range. The other three retain the original boundaries.
#pragma once
#include "large_batch_li.h"

namespace rolling20 {
#if defined(__CCE_AICORE__)
#define ROLL_INLINE __aicore__ inline
#else
#define ROLL_INLINE inline
#endif
// Called only after the equal-length branch of Plan has been selected.
ROLL_INLINE constexpr bool Eligible(uint32_t batch, uint32_t rounds, uint32_t tiles) {
    return batch == 20 && rounds == 4 && tiles >= 24;
}
ROLL_INLINE constexpr uint32_t Row(uint32_t helper, uint32_t epoch, uint32_t visit) {
    const uint32_t shift = 4 * (epoch - 1);
    const uint32_t group = (helper + 12 - shift) % 12;
    const uint32_t index = group + 12 * visit;
    return index < 20 ? (index + shift) % 20 : 20;
}
ROLL_INLINE constexpr uint32_t Helper(uint32_t row, uint32_t epoch) {
    const uint32_t shift = 4 * (epoch - 1);
    const uint32_t group = ((row + 20 - shift) % 20) % 12;
    return (group + shift) % 12;
}
ROLL_INLINE constexpr uint32_t Suffix(uint32_t row, uint32_t epoch, uint32_t start, uint32_t end) {
    const uint32_t n = end - start;
    const auto span = large_li::Window(start, end, 4, epoch);
    const uint32_t length = span.end - span.begin;
    if (length < 8) return 0;
    const uint32_t shift = 4 * (epoch - 1);
    const uint32_t group = ((row + 20 - shift) % 20) % 12;
    const uint32_t clients = group < 8 ? 2 : 1;
    const uint32_t quota = n - large_li::CeilDiv(clients * n, clients + 1);
    const uint32_t proposed = large_li::LaterSuffix(span, start, n, quota, clients, epoch) + 4;
    return proposed < length - 4 ? proposed : length - 4;
}
#undef ROLL_INLINE
} // namespace rolling20
