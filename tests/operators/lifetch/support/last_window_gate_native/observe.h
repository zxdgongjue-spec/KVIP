// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>
#ifndef LAST_WINDOW_INLINE
#define LAST_WINDOW_INLINE inline
#endif
namespace last_window {
enum Status : uint32_t { Empty = 1, Retired, Pending, Visible, Invalid, BadCqe, TimedOut };
struct Sample {
    uint32_t status, polls, firstVisible, word;
};

// CQ cursors count CQEs, not WQEs. Only the terminal consumer is allowed to
// advance this cursor or ring its doorbell. The gate executes before that kernel.
template<class Reader>
LAST_WINDOW_INLINE Sample Observe(Reader& source, uint64_t sequence, uint32_t depth,
                                 bool wait, uint32_t maxPolls) {
    const uint32_t slot = sequence % depth;
    const uint32_t oldOwner = (sequence / depth) & 1U;
    Sample sample{Pending, 0, 0, 0};
    for (uint32_t i = 0; i < maxPolls; ++i) {
        sample.word = source.Read(slot);
        ++sample.polls;
        if (((sample.word >> 2) & 1U) != oldOwner) {
            sample.firstVisible = i == 0;
            sample.status = sample.word >> 16 ? BadCqe : Visible;
            return sample;
        }
        if (!wait) return sample;
    }
    sample.status = TimedOut;
    return sample;
}
}
