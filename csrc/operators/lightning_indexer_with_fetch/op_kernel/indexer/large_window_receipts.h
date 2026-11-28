// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace large_window {
constexpr uint32_t kAivs = 64;
constexpr uint32_t kQueries = 4;
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kLinesPerRow = kQueries + 1;

// Each query receipt has a private cache line. Q0 is ready only after W3 Post.
struct Receipt {
    uint32_t ready;
    uint32_t calls;
    uint32_t scanned;
    uint32_t candidates;
    uint32_t queriesPerWorker;
    uint32_t logicalBlockPlusOne;
    uint32_t launchBlockCount;
    uint32_t launchSubBlockCount;
};

static_assert(sizeof(Receipt) <= kLineBytes);

__aicore__ inline GM_ADDR Line(GM_ADDR scratch, uint32_t row, uint32_t q) {
    return scratch + (row * kLinesPerRow + q + 1) * kLineBytes;
}

__aicore__ inline __gm__ volatile Receipt* Entry(GM_ADDR scratch, uint32_t row, uint32_t q) {
    return reinterpret_cast<__gm__ volatile Receipt*>(Line(scratch, row, q));
}

__aicore__ inline void Publish(GM_ADDR scratch, uint32_t row, uint32_t q, uint32_t ready) {
    Entry(scratch, row, q)->ready = ready;
    kvaf_device::CleanCacheLines(Line(scratch, row, q), kLineBytes);
}

__aicore__ inline void Wait(GM_ADDR scratch, uint32_t row, uint32_t q) {
    auto entry = Entry(scratch, row, q);
    do {
        kvaf_device::CleanCacheLines(Line(scratch, row, q), kLineBytes);
    } while (!entry->ready);
}
} // namespace large_window
