// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

namespace post_fifo {
// Fast commit is row-wide. No lane-local status may enter this predicate.
// Keep the moving-hit and extended-LRU paths on the original two joins.
#if defined(__CCE_AICORE__)
__aicore__
#endif
inline bool Direct(bool bitmap, uint32_t unique, uint32_t capacity) {
    return !bitmap && unique <= capacity;
}

// Apply only after all four Qs validated their original four-way ranges.
// Q0 is the sole FIFO producer, Q1..Q3 own the disjoint map slices.
#if defined(__CCE_AICORE__)
__aicore__
#endif
inline void InstallSlice(uint32_t q, uint32_t unique, uint32_t& begin, uint32_t& count) {
    begin = q ? unique * (q - 1) / 3 : 0;
    count = unique * q / 3 - begin;
}
}  // namespace post_fifo
