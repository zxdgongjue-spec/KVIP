// SPDX-License-Identifier: Apache-2.0
#include "hybrid_fifo.h"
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
        unsigned ticket = 0, cursor = 0, end = 0, posted = 0;
        for (unsigned steps = 0; ticket < fifo.size() || cursor < end; ++steps) {
            assert(steps < 50000);
            if (split.Advance(cursor, end, lane) && ticket < fifo.size() && rng() % 4) {
                auto action = split.Accept(ticket, quota, fifo.size(), fifo.size()*8192, fifo[ticket], lane, end);
                assert(action != HybridFifo::Invalid);
                if (action == HybridFifo::Release && (ticket / 4) % 4 == lane) {
                    ++releases;
                    for (unsigned x = split.first; x < split.total; ++x) {
                        assert(x < seen.size() && !seen[x]);
                        seen[x] = 1;
                    }
                }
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
        for (unsigned j = 0; j < counts[i]; ++j) assert(seen[pos++] == (i%4 < quota ? 1 : 2));
    }
}

int main() {
    std::mt19937 rng(43);
    for (unsigned batch : {16U,24U,32U}) {
        for (unsigned n = 1; n < 4; ++n) {
            for (unsigned fixed : {0U,1U,3U,4U,63U,64U,65U,448U,8192U})
                Simulate(std::vector<unsigned>(batch, fixed), n, rng);
            for (unsigned r = 0; r < 128; ++r) {
                std::vector<unsigned> counts(batch);
                for (auto& v : counts) v = rng() % 5 ? rng() % 8193 : 0;
                Simulate(counts, n, rng);
            }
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
