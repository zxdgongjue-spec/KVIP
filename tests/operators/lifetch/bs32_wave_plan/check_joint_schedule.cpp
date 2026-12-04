// SPDX-License-Identifier: Apache-2.0
#include "round_schedule.h"

#include <array>
#include <cassert>
#include <cstdio>

using lifetchv2::MakeJointRoundSchedule;
using lifetchv2::MakeRoundSchedule;
using lifetchv2::RoundSchedule;
using Owners = std::array<uint32_t, 32>;
using Schedule = std::array<uint32_t, 8>;

static std::array<uint64_t, 2> PackOwners(const Owners& owners) {
    std::array<uint64_t, 2> words{};
    for (uint32_t row = 0; row < owners.size(); ++row) {
        words[row / 16] |= uint64_t(owners[row]) << (3 * (row % 16));
    }
    return words;
}

static uint64_t PackWidths(const Schedule& score) {
    uint64_t widths = 0;
    for (uint32_t wave = 0; wave < score.size(); ++wave) {
        widths |= uint64_t(score[wave]) << (8 * wave);
    }
    return widths;
}

static uint32_t cases = 0;
static uint32_t widthsTested = 0;
static uint32_t idleCases = 0;
static uint32_t delayedRows = 0;
static uint32_t maxGroups = 0;

static void Verify(const Schedule& score, const Owners& owners) {
    const uint64_t widths = PackWidths(score);
    const auto words = PackOwners(owners);
    const uint32_t postAivs = 2 * (32 - score.back());
    const uint32_t groupCount = postAivs / 4;
    if (groupCount > maxGroups) maxGroups = groupCount;
    RoundSchedule schedule{};
    assert(MakeJointRoundSchedule(32, 4, 32, postAivs, schedule, widths, words[0], words[1]));
    assert(schedule.FirstPostVector() == 2 * score.back());
    for (uint32_t group = 0; group < groupCount; ++group) {
        uint32_t last = owners.size();
        uint32_t activated = 0;
        const uint32_t firstLane = 60 - 4 * group;
        while (firstLane < 2 * score[activated]) ++activated;
        assert(activated < score.size());
        for (uint32_t q = 0; q < 4; ++q) {
            assert(schedule.PostLane(firstLane + q) == 4 * group + q);
        }
        for (uint32_t row = 0; row < owners.size(); ++row) {
            assert(schedule.ExplicitPostOwner(row) == owners[row]);
            if (owners[row] == group) {
                last = row;
                if (row / 4 + 1 < activated) ++delayedRows;
            }
        }
        assert(schedule.LastPostRow(group, true) == last);
        if (last == owners.size()) ++idleCases;
    }
    assert(!MakeJointRoundSchedule(32, 4, 32, postAivs + 4, schedule, widths, words[0], words[1]));
    assert(!MakeJointRoundSchedule(32, 4, 32, postAivs, schedule, widths, words[0] | (1ULL << 48), words[1]));
    assert(!MakeJointRoundSchedule(32, 4, 32, postAivs, schedule, widths, words[0], words[1] | (1ULL << 48)));
    if (groupCount < 8) {
        auto bad = owners;
        for (const uint32_t row : {0u, 15u, 16u, 31u}) {
            bad[row] = groupCount;
            const auto badWords = PackOwners(bad);
            assert(!MakeJointRoundSchedule(32, 4, 32, postAivs, schedule, widths, badWords[0], badWords[1]));
            bad[row] = owners[row];
        }
    }
    ++cases;
}

static void Explore(Schedule& score, const uint32_t wave) {
    if (wave == score.size()) {
        const uint32_t groupCount = (32 - score.back()) / 2;
        // Distinguish both packed words at the split while permitting empty owners.
        Owners owners{};
        for (uint32_t kind = 0; kind < 4; ++kind) {
            for (uint32_t row = 0; row < owners.size(); ++row) {
                owners[row] = kind == 0 ? 0 : kind == 1 ? groupCount - 1 :
                              kind == 2 ? (row + row / 16) % groupCount :
                              (31 - row) % groupCount;
            }
            Verify(score, owners);
        }
        ++widthsTested;
        return;
    }
    for (uint32_t width = 16; width <= score[wave - 1] && width <= 28; width += 2) {
        score[wave] = width;
        Explore(score, wave + 1);
    }
}

int main() {
    Schedule widths{32, 0, 0, 0, 0, 0, 0, 0};
    Explore(widths, 1);
    assert(widthsTested == 1716 && cases == 6864 && maxGroups == 8 && idleCases > 0 && delayedRows > 0);
    printf("PRODUCTION_PLAN_PASS widths=%u maps=%u max_groups=%u idle_group_cases=%u delayed_row_cases=%u\n",
           widthsTested, cases, maxGroups, idleCases, delayedRows);
}
