#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>

#include "round_schedule.h"

using namespace lifetchv2;

static uint64_t Pack(const std::array<uint32_t, 8>& widths) {
    uint64_t word = 0;
    for (uint32_t round = 0; round < widths.size(); ++round) {
        word |= uint64_t(widths[round]) << (8 * round);
    }
    return word;
}

static void CheckPlan(const std::array<uint32_t, 8>& widths) {
    const uint64_t packed = Pack(widths);
    assert(IsValidWavePlan(packed, 32, 4, 32, 16));
    RoundSchedule schedule{};
    assert(MakeRoundSchedule(32, 4, 32, 16, schedule, packed));
    WavePlan plan{packed};
    std::array<uint32_t, 4> last{32, 32, 32, 32};
    for (uint32_t round = 0; round < 8; ++round) {
        assert(schedule.ScoreCores(round) == widths[round]);
        const uint32_t following = round < 7 ? round + 1 : round;
        const uint32_t groups = (32 - widths[following]) / 2;
        assert(plan.PostGroups(round) == groups);
        uint32_t lengths[4]{131072, 131072, 131072, 131072};
        ScoreRow rows[4];
        const auto tiles = OrderScoreRows(schedule, round, lengths, rows);
        uint32_t covered = 0;
        for (const auto& row : rows) {
            uint32_t previous = 0;
            uint32_t bias = ScoreAlignmentBias(round);
            for (uint32_t cut = 1; cut <= widths[round]; ++cut) {
                const auto next = ScoreBoundary(tiles, widths[round], cut, row, bias);
                assert(previous <= next && next <= row.tiles);
                covered += next - previous;
                previous = next;
            }
            assert(previous == 1024);
        }
        assert(covered == 4096);
        for (uint32_t local = 0; local < 4; ++local) {
            uint32_t owner = plan.PostOwner(round, local);
            assert(owner == local % groups);
            const uint32_t physical_start = 60 - 4 * owner;
            assert(physical_start >= widths[following] * 2);
            for (uint32_t q = 0; q < 4; ++q) {
                assert(plan.PostLane(physical_start + q) == 4 * owner + q);
            }
            last[owner] = 4 * round + local;
        }
    }
    for (uint32_t group = 0; group < 4; ++group) {
        assert(schedule.LastPostRow(group) == last[group]);
    }
}

int main() {
    RoundSchedule baseline{};
    assert(MakeRoundSchedule(32, 4, 32, 16, baseline));
    assert(baseline.ScoreCores(0) == 32 && baseline.ScoreCores(7) == 24);
    for (uint32_t group = 0; group < 4; ++group) {
        assert(baseline.LastPostRow(group) == 28 + group);
    }
    for (uint32_t a = 0; a < 8; ++a) {
        for (uint32_t b = 0; b < 8 - a; ++b) {
            std::array<uint32_t, 8> plan{32};
            for (uint32_t r = 1; r < 8; ++r) {
                plan[r] = r <= a ? 28 : r <= a + b ? 26 : 24;
            }
            CheckPlan(plan);
        }
    }
    assert(!IsValidWavePlan(Pack({32, 24, 24, 28, 28, 24, 24, 24}), 32, 4, 32, 16));
    assert(!IsValidWavePlan(Pack({32, 28, 28, 28, 24, 24, 24, 24}), 16, 4, 32, 16));
    assert(!IsValidWavePlan(Pack({32, 28, 28, 28, 24, 24, 24, 24}), 32, 8, 32, 16));
    assert(!IsValidWavePlan(Pack({32, 28, 28, 28, 24, 24, 24, 23}), 32, 4, 32, 16));
    std::puts("PASS: all 36 wave tables, shard coverage, Q4 owners, terminal rows and invalid tables");
}
