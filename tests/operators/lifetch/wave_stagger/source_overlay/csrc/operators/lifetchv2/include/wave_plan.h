#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_WAVE_DEVICE __aicore__
#else
#define LIFETCH_V2_WAVE_DEVICE
#endif

namespace lifetchv2 {

// Packed widths, one byte per score wave starting at the least significant.
struct WavePlan {
    static constexpr uint32_t kWaves = 8;
    static constexpr uint32_t kCubes = 32;
    static constexpr uint32_t kVectors = 64;
    static constexpr uint32_t kPostWidth = 4;

    uint64_t packed;

    LIFETCH_V2_WAVE_DEVICE bool Enabled() const { return packed != 0; }

    LIFETCH_V2_WAVE_DEVICE uint32_t ScoreCores(uint32_t wave) const {
        return static_cast<uint32_t>((packed >> (8 * wave)) & 0xffU);
    }

    LIFETCH_V2_WAVE_DEVICE uint32_t PostGroups(uint32_t scoreWave) const {
        const uint32_t next = scoreWave + 1 < kWaves ? scoreWave + 1 : scoreWave;
        return (kCubes - ScoreCores(next)) / 2;
    }

    LIFETCH_V2_WAVE_DEVICE uint32_t PostOwner(uint32_t scoreWave, uint32_t local) const {
        return local % PostGroups(scoreWave);
    }

    // Reverse whole Q4 groups, preserving q. AIVs 60..63 always own
    // logical Post group 0, even after groups 1..3 leave Score.
    LIFETCH_V2_WAVE_DEVICE uint32_t PostLane(uint32_t aiv) const {
        return ((kVectors - 1 - aiv) / kPostWidth) * kPostWidth + aiv % kPostWidth;
    }
};

LIFETCH_V2_WAVE_DEVICE inline bool HasValidWaveWidths(uint64_t packed, uint32_t minimumWidth) {
    const WavePlan plan{packed};
    if (plan.ScoreCores(0) != WavePlan::kCubes) return false;
    uint32_t previous = WavePlan::kCubes;
    for (uint32_t wave = 1; wave < WavePlan::kWaves; ++wave) {
        const uint32_t next = plan.ScoreCores(wave);
        if (next < minimumWidth || next > 28 || next % 2 || next > previous) return false;
        previous = next;
    }
    return true;
}

LIFETCH_V2_WAVE_DEVICE inline bool IsValidWavePlan(uint64_t packed, uint32_t batch,
    uint32_t batchPerRound, uint32_t cubeCores, uint32_t postAivs) {
    return batch == 32 && batchPerRound == 4 && cubeCores == WavePlan::kCubes && postAivs == 16 &&
        HasValidWaveWidths(packed, 24);
}

}  // namespace lifetchv2

#undef LIFETCH_V2_WAVE_DEVICE
