// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_STRIPE __simt_callee__ inline
#define LIFETCH_STRIPE_SCALAR __aicore__ inline
#else
#define LIFETCH_STRIPE inline
#define LIFETCH_STRIPE_SCALAR inline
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
constexpr uint32_t alignMask = 0xc0, earlyPost = 0x100;
constexpr uint32_t fullPost = 1 | ragged | fastPost;
constexpr uint32_t rotate128 = 0x331, staged448 = 0x371, staged896 = 0x3b1, stagedLocal = 0x731;
constexpr uint32_t postStep = 3, lastStart = (4 * postStep) % 7;

LIFETCH_STRIPE_SCALAR bool StagedPostTag(uint64_t tag) {
    return tag == (orderTag | rotate128) || tag == (orderTag | staged896) ||
           tag == (orderTag | staged448) || tag == (orderTag | stagedLocal);
}
LIFETCH_STRIPE bool StagedOrder(uint32_t order) {
    return order == rotate128 || order == staged896 || order == staged448 || order == stagedLocal;
}

// The alignment and early entry options are valid only for the fast,
// single-read order with round-robin tails. Reject every other tag bit.
LIFETCH_STRIPE_SCALAR bool EarlyPostTag(uint64_t tag) {
    return StagedPostTag(tag) ||
        (tag & ~uint64_t(alignMask)) == (orderTag | fullPost | earlyPost);
}
LIFETCH_STRIPE_SCALAR bool FullPostTag(uint64_t tag) {
    return StagedPostTag(tag) ||
        (tag & ~uint64_t(alignMask | earlyPost)) == (orderTag | fullPost);
}
LIFETCH_STRIPE_SCALAR bool AlignedPostTag(uint64_t tag) {
    return tag == (orderTag | rotate128) || (FullPostTag(tag) && (tag & alignMask));
}
LIFETCH_STRIPE uint32_t OrderBlock(uint64_t tag, uint32_t workers, uint32_t rows) {
    if (!tag) return 0;
    const uint32_t order = uint32_t(tag);
    if (workers == 7 && rows == 4 && tag == (orderTag | order) &&
        (StagedOrder(order) || order == 8 || (order & ~(ragged | fastPost)) == 1 ||
         (order & ~(alignMask | earlyPost)) == fullPost)) return order;
    return UINT32_MAX;
}

LIFETCH_STRIPE uint32_t CarryWidth(uint32_t order) {
    if (order == rotate128) return 128;
    if (order == staged448) return sevenWidth;
    if (order == staged896) return 2 * sevenWidth;
    if ((order & ~(alignMask | earlyPost)) != fullPost) return 0;
    const uint32_t kind = order & alignMask;
    return kind == 0x40 ? sevenWidth : kind == 0x80 ? 2 * sevenWidth : kind == 0xc0 ? wave : 0;
}

// Deal each complete 7 x W64 stripe to the workers in one- or eight-read
// packets. For ragged orders only, also deal the short stripe round-robin,
// skipping workers as their original slots run out. Its first 'partial'
// rows have an extra worker. The other rows have only full-wave workers.
// Alignment changes the list length before this permutation. Unissued
// pairs keep their original order in the carry buffer.
LIFETCH_STRIPE uint32_t PairIndex(uint32_t i, uint32_t total, uint32_t block) {
    if (!block || i >= total) return i;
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

// The header index of physical worker m in group g is (m + 3*g) % 7.
// A zero-read group advances the header rotation but not the physical
// quota. The first four groups issue only pairs of complete W64 waves.
LIFETCH_STRIPE uint32_t NextCursor(uint32_t cursor, uint32_t issued) {
    return (cursor + issued / 128 + postStep) % 7;
}

// In group 5, finish the current physical round before reverting to W64.
// A short final group may end inside that round, even inside a single pair.
LIFETCH_STRIPE uint32_t QuotaPrefix(uint32_t total, uint32_t cursor, bool finalGroup) {
    const uint32_t fill = ((lastStart + 7 - cursor) % 7) * 128;
    return finalGroup && fill < total ? fill : total;
}

LIFETCH_STRIPE uint32_t WorkerCount(const Layout& layout, uint32_t total, uint32_t worker,
                                   uint32_t order, uint32_t cursor, bool finalGroup) {
    if (order != rotate128) return layout.Count(total, worker);
    const uint32_t prefix = QuotaPrefix(total, cursor, finalGroup);
    const uint32_t rank = (worker + 7 - cursor) % 7;
    const uint32_t extra = prefix % 896;
    const uint32_t count = prefix / 896 * 128 + (extra / 128 > rank ? 128 :
        extra / 128 == rank ? extra % 128 : 0U);
    if (prefix == total) return count;
    return count + layout.Count(total - prefix, (worker + 7 - lastStart) % 7);
}

LIFETCH_STRIPE uint32_t ActiveWorkers(uint32_t total, uint32_t workers, uint32_t order,
                                     uint32_t cursor, bool finalGroup) {
    const uint32_t prefix = order == rotate128 ? QuotaPrefix(total, cursor, finalGroup) : 0;
    const uint32_t active = (prefix + 127) / 128 + (total - prefix + wave - 1) / wave;
    return active < workers ? active : workers;
}

struct Assignment { uint32_t worker, local; };

// Return the worker and its dense local position directly. A rotated
// worker's physical descriptor offset need not be below the list length.
LIFETCH_STRIPE Assignment RotatedPair(uint32_t i, uint32_t total, uint32_t cursor, bool finalGroup) {
    const uint32_t prefix = QuotaPrefix(total, cursor, finalGroup);
    if (i >= prefix) {
        const uint32_t position = PairIndex(i - prefix, total - prefix, fullPost);
        const uint32_t worker = (lastStart + position / wave) % 7;
        const uint32_t local = position / sevenWidth * wave + position % wave;
        const uint32_t fill = (worker + 7 - cursor) % 7 < prefix / 128 ? 128 : 0;
        return {worker, local + fill};
    }
    if (i < prefix / 896 * 896) return {(cursor + i % 7) % 7, i / 7};
    // Deal the residual quota column by column, skipping the partial
    // worker once it runs out. For intermediate groups partial is zero.
    const uint32_t offset = i % 896, full = prefix % 896 / 128, partial = prefix % 128;
    const uint32_t split = (full + 1) * partial;
    const uint32_t n = offset < split ? full + 1 : full;
    const uint32_t j = offset < split ? offset : offset - split;
    const uint32_t local = prefix / 896 * 128 + (offset < split ? 0 : partial) + j / n;
    return {(cursor + j % n) % 7, local};
}
}  // namespace lifetch_stripe
#undef LIFETCH_STRIPE
#undef LIFETCH_STRIPE_SCALAR
