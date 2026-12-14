// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <vector>

#include "post_stripe_layout.h"

namespace {
constexpr uint32_t empty = UINT32_MAX;

void CheckPacketOrder() {
    using namespace lifetch_stripe;
    constexpr uint32_t width = 7 * 64, capacity = 4 * 8192;
    constexpr uint64_t tag = 0x504f535400000000ULL;
    assert(OrderBlock(0, 7, 4) == 0 && OrderBlock(tag, 7, 4) == UINT32_MAX);
    for (uint32_t order = 0; order < 2048; ++order) {
        const bool early = order == 305 || order == 369 || order == 433 || order == 497 ||
                           order == 0x331 || order == 0x371 || order == 0x3b1 || order == 0x731;
        const bool full = order == 49 || order == 113 || order == 177 || order == 241 || early;
        const bool supported = order == 1 || order == 8 || order == 17 || order == 33 || full;
        const uint32_t n = order == 113 || order == 369 || order == 0x371 ? 448 :
            order == 177 || order == 433 || order == 0x3b1 ? 896 :
            order == 241 || order == 497 ? 64 : order == 0x331 ? 128 : 0;
        assert(OrderBlock(tag | order, 7, 4) == (supported ? order : UINT32_MAX));
        assert(EarlyPostTag(tag | order) == early && FullPostTag(tag | order) == full);
        assert(AlignedPostTag(tag | order) == (n != 0) && CarryWidth(order) == n);
        assert(!EarlyPostTag(order) && !AlignedPostTag(order));
    }
    for (uint32_t block : {1U, 8U, 17U, 33U, 49U, 113U, 177U, 241U, 305U, 369U, 433U, 497U}) {
        assert(OrderBlock(block, 7, 4) == UINT32_MAX);
        assert(OrderBlock(tag | block | (1ULL << 32), 7, 4) == UINT32_MAX);
        assert(OrderBlock(tag | block, 6, 4) == UINT32_MAX);
        assert(OrderBlock(tag | block, 7, 3) == UINT32_MAX);
        assert(OrderBlock(tag | block, 7, 4) == block);
        const uint32_t packet = block == 8 ? 8 : 1;
        // The expected position is the next free slot on this worker.
        for (uint32_t base = 0; base + width <= capacity; base += width) {
            uint32_t slot[7]{};
            for (uint32_t j = 0; j < width; ++j) {
                const uint32_t w = j / packet % 7;
                assert(PairIndex(base + j, capacity, block) == base + w * 64 + slot[w]++);
                assert(PairIndex(base + j, capacity, 0) == base + j);
            }
            for (auto n : slot) assert(n == 64);
        }
        for (uint32_t total = 0; total <= capacity; ++total) {
            const uint32_t base = total - total % width;
            assert(PairIndex(total, total, block) == total);
            assert(PairIndex(total + 895, total, block) == total + 895);
            if (block != 17 && block < 49) {
                for (uint32_t j = base; j < total; ++j) assert(PairIndex(j, total, block) == j);
                continue;
            }
            // Enumerate the extant slots one column at a time. This checks
            // every tail shape, including zero and a single partial worker.
            uint32_t j = base;
            for (uint32_t col = 0; col < 64; ++col)
                for (uint32_t slot = base + col; slot < total; slot += 64)
                    assert(PairIndex(j++, total, block) == slot);
            assert(j == total);
        }
    }
}

void CheckRotation() {
    using namespace lifetch_stripe;
    constexpr uint32_t capacity = 4 * 8192;
    constexpr uint32_t order = 0x331;
    const auto layout = Make(7, capacity);
    assert(OrderBlock(orderTag | order, 6, 4) == empty);
    assert(OrderBlock(orderTag | order, 7, 3) == empty);
    assert(OrderBlock(orderTag | order | (1ULL << 32), 7, 4) == empty);
    for (uint32_t cursor = 0; cursor < 7; ++cursor) {
        auto check = [&](uint32_t total, bool finalGroup) {
            // Walk physical columns, filling 128-read quotas until the
            // final group reaches physical worker zero, then 64 at a time.
            uint32_t i = 0, count[7]{};
            auto deal = [&](uint32_t n, uint32_t quota, uint32_t start) {
                for (uint32_t base = 0; base < n; base += 7 * quota)
                    for (uint32_t col = 0; col < quota; ++col)
                        for (uint32_t j = 0; j < 7 && base + j * quota + col < n; ++j) {
                            const auto pos = RotatedPair(i++, total, cursor, finalGroup);
                            const uint32_t w = (start + j) % 7;
                            assert(pos.worker == w && pos.local == count[w]++);
                        }
            };
            uint32_t prefix = 0;
            while (prefix < total && (!finalGroup || (cursor + prefix / 128) % 7 != 5))
                prefix = std::min(total, prefix + 128);
            deal(prefix, 128, cursor);
            deal(total - prefix, 64, 5);
            assert(i == total);
            uint32_t active = 0;
            for (uint32_t w = 0; w < 7; ++w) {
                assert(count[w] <= 74 * 64);
                assert(count[w] == WorkerCount(layout, total, w, order, cursor, finalGroup));
                active += count[w] != 0;
            }
            assert(active == ActiveWorkers(total, 7, order, cursor, finalGroup));
        };
        for (uint32_t n = 0; n <= capacity; n += 128) check(n, false);
        for (uint32_t n = 0; n <= 1792; ++n) check(n, true);
        for (uint32_t n = capacity - 896; n <= capacity; n += 7) check(n, true);
    }
}

void Check(uint32_t workers, const std::vector<uint32_t>& rows) {
    const uint32_t capacity = rows.size() * 8192;
    const auto layout = lifetch_stripe::Make(workers, capacity);
    std::vector<uint32_t> prefix{0};
    for (auto n : rows) {
        assert(n <= 8192);
        prefix.push_back(prefix.back() + n);
    }
    const auto total = prefix.back();

    // Independent assignment. Deal one 64-read packet to each worker in turn.
    std::vector<std::vector<uint32_t>> expected(workers);
    uint32_t next = 0, rounds = 0;
    while (next < capacity) {
        ++rounds;
        for (auto& list : expected)
            for (unsigned i = 0; i < 64 && next < capacity; ++i, ++next)
                if (next < total) list.push_back(next);
    }
    const uint32_t body = 144 * workers + 8;  // inline slots, then the shared gate
    const uint32_t bodyWords = (rounds - 1) * 136 + 104 + 40;
    assert(layout.workers == workers && layout.words == bodyWords);
    assert(layout.sub == bodyWords - 144 && layout.rem == bodyWords - 40);
    std::vector<uint32_t> image(body + workers * bodyWords, empty);
    assert(layout.Body(workers) == image.size());
    auto put = [&](uint32_t word, uint32_t value) {
        assert(word < image.size() && image[word] == empty);
        image[word] = value;
    };

    // Write in reverse row and lane order. Wave and tail boundaries need not
    // coincide with any of the four Post slices, or even with a row boundary.
    for (uint32_t r = rows.size(); r--;) {
        for (uint32_t q = 4; q--;) {
            const uint32_t begin = prefix[r] + rows[r] * q / 4;
            const uint32_t end = prefix[r] + rows[r] * (q + 1) / 4;
            for (uint32_t i = begin; i < end; ++i) {
                const auto w = layout.Worker(i), local = layout.Local(i);
                assert(w < workers && local < expected[w].size() && expected[w][local] == i);
                const auto n = layout.Count(total, w);
                const auto word = layout.Pair(w, n, local);
                put(word, 2 * i);
                put(word + 1, 2 * i + 1);
                // Only the slice with the first entry of a segment owns its flags.
                if (local < n - n % 64) {
                    if (local % 64 == 0) {
                        assert(word == layout.FullBase(w, local / 64));
                        put(word + 128, n - local >= 128);
                    }
                } else if (local % 16 == 0) {
                    if (n - local >= 16) {
                        put(word + 32, n - local >= 32);
                    } else {
                        for (unsigned b = 0; b < 4; ++b)
                            put(layout.Body(w) + layout.rem + 30 + b, (n >> b) & 1);
                    }
                }
            }
        }
    }
    for (uint32_t w = 0; w < workers; ++w) {
        assert(layout.Count(total, w) == expected[w].size() && layout.Body(w) == body + w * bodyWords);
    }

    // Decode from the CCU ABI alone. Consume each word exactly once and leave
    // all header, gate, inactive group and padding words untouched.
    auto take = [&](uint32_t word, uint32_t value) {
        assert(word < image.size() && image[word] == value);
        image[word] = empty;
    };
    for (uint32_t w = 0; w < workers; ++w) {
        const uint32_t start = body + w * bodyWords;
        const uint32_t sub = start + bodyWords - 144, rem = sub + 104;
        const auto& list = expected[w];
        uint32_t pos = 0;
        auto pairs = [&](uint32_t word, unsigned count) {
            for (unsigned j = 0; j < count; ++j) {
                assert(pos < list.size());
                take(word++, 2 * list[pos]);
                take(word++, 2 * list[pos++] + 1);
            }
        };
        for (uint32_t word = w * 144 + 8; list.size() - pos >= 64; ) {
            pairs(word, 64);
            take(word + 128, list.size() - pos >= 64);
            word = pos == 64 ? start : word + 136;
        }
        for (uint32_t word = sub; list.size() - pos >= 16; word += 33) {
            pairs(word, 16);
            take(word + 32, list.size() - pos >= 16);
        }
        const auto tail = list.size() - pos;
        constexpr uint32_t slots[] = {0, 2, 6, 14};
        for (unsigned b = 0; tail && b < 4; ++b) {
            const bool present = tail & (1U << b);
            take(rem + 30 + b, present);
            if (present) pairs(rem + slots[b], 1U << b);
        }
        assert(pos == list.size());
    }
    assert(std::all_of(image.begin(), image.end(), [](uint32_t x) { return x == empty; }));
}
}  // namespace

int main() {
    CheckPacketOrder();
    CheckRotation();
    for (uint32_t workers : {4U, 6U, 7U}) {
        for (uint32_t n = 1; n <= 4; ++n) {
            auto split = [&](uint32_t total) {
                std::vector<uint32_t> rows(n);
                for (unsigned r = 0; r < n; ++r) rows[r] = total * (r + 1) / n - total * r / n;
                Check(workers, rows);
            };
            split(n * 8192);
            for (uint32_t tail = 0; tail < 64; ++tail) {
                for (uint32_t waves = 0; waves <= 2 * workers; ++waves) split(waves * 64 + tail);
                split(n * 8192 - 64 + tail);
            }
        }
        Check(workers, {0, 1, 0, 8192});
        Check(workers, {63, 2, 14, 48});
        // Five captured BS20 group totals and maxima. The other three row
        // lengths are synthetic to exercise unaligned prefix boundaries.
        for (auto [total, peak] : std::array<std::array<uint32_t, 2>, 5>{{
                 {2953, 990}, {2981, 1171}, {2830, 1013}, {3271, 1036}, {2464, 1036}}}) {
            const auto rest = total - peak;
            Check(workers, {rest / 3, peak, rest / 3 + 1, rest - 2 * (rest / 3) - 1});
        }
    }
}
