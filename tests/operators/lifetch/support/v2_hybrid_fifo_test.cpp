// SPDX-License-Identifier: Apache-2.0
#include "hybrid_fifo.h"
#include "round_schedule.h"
#include <algorithm>
#include <array>
#include <cassert>
#include <random>
#include <vector>

using lifetchv2::HybridFifo;

// Vary FIFO arrivals, per-lane SQ credit and request issue granularity
// independently. Verify the union of all transfers by global ordinal.
static void Simulate(const std::vector<unsigned>& counts, unsigned quota, std::mt19937& rng) {
    std::vector<unsigned> fifo;
    std::vector<unsigned char> seen;
    for (unsigned i = 0; i < counts.size(); ++i) {
        seen.resize(seen.size() + counts[i]);
        fifo.push_back((seen.size() + 1) | (unsigned(i + 1 == counts.size()) << 31));
    }
    unsigned releases = 0;
    for (unsigned lane = 0; lane < 4; ++lane) {
        HybridFifo split;
        unsigned ticket = 0, cursor = 0, end = 0, posted = 0, owner = lane;
        auto publish = [&](unsigned begin, unsigned size) {
            ++releases;
            owner += 4;
            for (unsigned x = begin; x < begin + size; ++x) {
                assert(x < seen.size() && !seen[x]);
                seen[x] = 1;
            }
        };
        for (unsigned steps = 0; ticket < fifo.size() || cursor < end; ++steps) {
            assert(steps < 50000);
            if (quota >= 4 && owner < counts.size()/4 && rng() % 4 == 1) {
                unsigned idx = owner * 4 + quota - 4, start, n;
                if (idx > ticket) {
                    assert(HybridFifo::Lookahead(quota, fifo[idx-1], fifo[idx], fifo.size()*8192, start, n));
                    publish(start, n);
                }
            }
            if (split.Advance(cursor, end, lane) && ticket < fifo.size() && rng() % 4) {
                auto action = split.Accept(ticket, quota, fifo.size(), fifo.size()*8192, fifo[ticket], lane, end);
                assert(action != HybridFifo::Invalid);
                if (action == HybridFifo::Release && ticket / 4 == owner)
                    publish(split.first, split.total - split.first);
                ++ticket;
            }
            assert(cursor <= end);
            const unsigned budget = rng() % 2 ? 0 : 1 + rng() % 80;
            const unsigned past = std::min(end, cursor + budget);
            while (cursor < past) {
                unsigned x = 4 * cursor++ + lane;
                assert(x < seen.size() && !seen[x]);
                seen[x] = 2;
                ++posted;
            }
        }
        assert(posted == cursor - split.skipped && split.published == fifo.size()/4);
    }
    assert(releases == fifo.size()/4);
    unsigned pos = 0;
    for (unsigned i = 0; i < counts.size(); ++i) {
        unsigned n = i%4 < quota ? counts[i] : 0;
        if (quota >= 4) {
            n = 0;
            if (i%4 == quota - 4) {
                unsigned waves = quota == 4 ? (counts[i] < 96 ? 0 : (counts[i]/2 + 32)/64) : counts[i]/64;
                n = 64*std::min(7U, waves);
            }
        }
        for (unsigned j = 0; j < counts[i]; ++j) assert(seen[pos++] == (j >= counts[i]-n ? 1 : 2));
    }
}

static void CheckPair(unsigned a, unsigned b) {
    using namespace lifetchv2;
    RoundSchedule schedule{};
    assert(MakeRoundSchedule(32, 2, 32, 16, schedule, 4));
    for (unsigned r : {0U, 1U, 15U}) {
        const unsigned cores = schedule.ScoreCores(r), lengths[2] = {a, b};
        ScoreRow sorted[2], rows[2];
        const auto total = OrderScoreRows(schedule, r, lengths, sorted);
        for (unsigned cut = 0; cut < cores; ++cut) {
            ScorePair pair{};
            pair.Plan(schedule.FirstRow(r), a, b, cores, cut, rows);
            for (unsigned i : {0U, 1U}) {
                assert(sorted[i].row == rows[i].row && sorted[i].tiles == rows[i].tiles &&
                       sorted[i].start == rows[i].start);
                assert(pair.Boundary(pair.lo, rows[i]) == ScoreBoundary(total, cores, cut, sorted[i], 0));
                assert(pair.Boundary(pair.hi, rows[i]) == ScoreBoundary(total, cores, cut+1, sorted[i], 0));
            }
        }
    }
}

int main() {
    std::mt19937 rng(43);
    const unsigned lengths[] = {0,1,2048,2049,2176,2177,131072,UINT32_MAX};
    for (unsigned a : lengths) for (unsigned b : lengths) CheckPair(a, b);
    for (unsigned i = 0; i < 4096; ++i) CheckPair(rng(), rng());
    for (unsigned batch : {16U,24U,32U}) {
        for (unsigned n = 1; n <= 5; ++n) {
            for (unsigned fixed : {0U,1U,3U,4U,63U,64U,65U,95U,96U,128U,133U,267U,448U,532U,8192U})
                Simulate(std::vector<unsigned>(batch, fixed), n, rng);
            for (unsigned r = 0; r < 128; ++r) {
                std::vector<unsigned> counts(batch);
                for (auto& v : counts) v = rng() % 5 ? rng() % 8193 : 0;
                Simulate(counts, n, rng);
            }
        }
    }
    unsigned start, count;
    for (unsigned policy : {4U, 5U}) {
        for (unsigned n = 0; n <= 8192; ++n) {
            assert(HybridFifo::Lookahead(policy, 5, n + 5, 10000, start, count));
            assert(start + count == n + 4 && count <= n && count <= 448 && count % 64 == 0);
            if (policy == 4 && n) assert(count < n);
        }
        for (unsigned bad : {0U,1U,8198U,0x8000000aU}) {
            assert(!HybridFifo::Lookahead(policy, 5, bad, 10000, start, count));
            assert(!HybridFifo::Lookahead(policy, bad, 0U, 10000, start, count));
        }
    }
    assert(HybridFifo::Target(320,4,256) == 256 && HybridFifo::Target(320,4,448) == 208);
    assert(HybridFifo::Target(320,4,64) == 320 && HybridFifo::Target(0,4,448) == 0);
    struct Group { unsigned count; };
    Group groups[8] = {};
    assert(HybridFifo::TailCount(266, 8192, 320, groups, 4, 0, 0) == 266);
    for (unsigned depth = 1; depth <= 8; ++depth) {
        for (unsigned round = 0; round < 4096; ++round) {
            unsigned pending = rng() % depth, head = rng() % depth;
            unsigned ready = rng() % 4097, cap = 1 + rng() % 2048;
            unsigned credit = (round & 1) ? 320 : (rng() % 1025), live = 0;
            for (auto& g : groups) g.count = 1 + rng() % 180;
            for (unsigned i = 0; i < pending; ++i) live += groups[(head+i)%depth].count;
            unsigned expected = std::min(ready, cap);
            if (credit) expected = std::min(expected, credit > live ? credit-live : 0U);
            assert(HybridFifo::TailCount(ready, cap, credit, groups, depth, head, pending) == expected);
        }
    }
    HybridFifo f;
    unsigned end = 0;
    for (unsigned bad : {0U,0x80000001U,8194U})
        assert(f.Accept(0, 1, 16, 16384, bad, 0, end) == HybridFifo::Invalid);
    assert(f.Accept(0, 1, 16, 10, 12, 0, end) == HybridFifo::Invalid);
    assert(f.Accept(0, 1, 16, 10, 11, 0, end) == HybridFifo::Release);
    assert(f.Accept(1, 1, 16, 10, 10, 0, end) == HybridFifo::Invalid);
}
