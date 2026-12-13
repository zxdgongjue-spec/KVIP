// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_STRIPE __simt_callee__ inline
#else
#define LIFETCH_STRIPE inline
#endif

namespace lifetch_stripe {
// All offsets are in uint64_t words, including the cache-line padding.
constexpr uint32_t wave = 64, stride = 136, prologue = 144;

// The host verifies the original SDK lease has sequence == 0. In its private
// direct-Post copy only, this otherwise unused input selects the order of the
// address pairs. The live replay sequence always comes from CcuResolveStatus.
constexpr uint64_t orderTag = 0x504f535400000000ULL;
constexpr uint32_t sevenWidth = 7 * wave;
constexpr uint32_t ragged = 0x10, fastPost = 0x20;
LIFETCH_STRIPE uint32_t OrderBlock(uint64_t tag, uint32_t workers, uint32_t rows) {
    if (!tag) return 0;
    const uint32_t order = uint32_t(tag);
    if (workers == 7 && rows == 4 && tag == (orderTag | order) &&
        (order == 8 || (order & ~(ragged | fastPost)) == 1)) return order;
    return UINT32_MAX;
}

// Deal each complete 7 x W64 stripe to the workers in one- or eight-read
// packets. For ragged orders only, also deal the short stripe round-robin,
// skipping workers as their original slots run out. Its first 'partial'
// rows have an extra worker. The other rows have only full-wave workers.
// The fastPost bit affects only the writer, never the permutation.
LIFETCH_STRIPE uint32_t PairIndex(uint32_t i, uint32_t total, uint32_t block) {
    if (!block) return i;
    const uint32_t offset = i % sevenWidth, base = i - offset;
    if (base + sevenWidth > total) {
        const uint32_t remaining = total - base;
        if (!(block & ragged) || remaining <= wave) return i;
        const uint32_t full = remaining / wave, partial = remaining % wave;
        const uint32_t split = partial * (full + 1);
        if (offset < split) return base + (offset % (full + 1)) * wave + offset / (full + 1);
        const uint32_t next = offset - split;
        return base + (next % full) * wave + partial + next / full;
    }
    if (block == 8) return base + ((offset / 8) % 7) * wave + (offset / 56) * 8 + offset % 8;
    return base + (offset % 7) * wave + offset / 7;
}

struct Layout {
    uint32_t workers, sub, rem, words;

    LIFETCH_STRIPE uint32_t Body(uint32_t w) const {
        return workers * prologue + 8 + w * words;
    }
    LIFETCH_STRIPE uint32_t Count(uint32_t total, uint32_t w) const {
        const uint32_t full = total / wave;
        return ((full + workers - 1 - w) / workers) * wave + (full % workers == w ? total % wave : 0U);
    }
    LIFETCH_STRIPE uint32_t Worker(uint32_t i) const { return (i / wave) % workers; }
    LIFETCH_STRIPE uint32_t Local(uint32_t i) const { return ((i / wave) / workers) * wave + i % wave; }
    LIFETCH_STRIPE uint32_t FullBase(uint32_t w, uint32_t k) const {
        return k ? Body(w) + (k - 1) * stride : w * prologue + 8;
    }
    LIFETCH_STRIPE uint32_t Pair(uint32_t w, uint32_t n, uint32_t i) const {
        if (i / wave < n / wave) return FullBase(w, i / wave) + 2 * (i % wave);
        if (i / 16 < n / 16) return Body(w) + sub + 33 * ((i % wave) / 16) + 2 * (i % 16);
        // The binary tail has fixed slots for groups of 1, 2, 4 and 8.
        const uint32_t j = i % 16;
        const uint32_t bit = j < (n & 1) ? 1 : j < (n & 3) ? 2 : j < (n & 7) ? 4 : 8;
        return Body(w) + rem + 2 * (bit - 1 + j - (n & (bit - 1)));
    }
};

LIFETCH_STRIPE Layout Make(uint32_t workers, uint32_t capacity) {
    const uint32_t width = workers * wave;
    const uint32_t sub = ((capacity - 1) / width) * stride;
    return {workers, sub, sub + 104, sub + 144};
}
}  // namespace lifetch_stripe
#undef LIFETCH_STRIPE
