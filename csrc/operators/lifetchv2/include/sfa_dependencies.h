#pragma once

#include "score_bindings.h"

namespace lifetchv2 {

constexpr uint32_t kSfaQueries = 4;
constexpr uint32_t kSfaDependencyFailed = UINT32_MAX;

// Separate cache lines for row publications, Fetch cursors and per-Q traces.
// Each Q trace holds wait-start, score-to-SFA handoff, and output writeback
// per AIV so the host can distinguish the two vector halves.
constexpr uint32_t kSfaTraceWordsPerVector = 16;

struct SfaHandoff {
    __gm__ uint32_t* state = nullptr;
    __gm__ uint64_t* trace = nullptr;
    uint32_t rows = 0;
    uint32_t fetchLanes = 0;
    uint32_t scoreCores = 0;
    uint32_t liCores = 0;

    __aicore__ uint32_t AssignedQuery(uint32_t core, uint32_t wave) const {
        return SfaAssignedQuery(rows * kSfaQueries, liCores, scoreCores, core, wave);
    }

    __aicore__ uint32_t Read(uint32_t line) const {
        using namespace AscendC;
        GlobalTensor<uint32_t> value;
        value.SetGlobalBuffer(state + line * kPostLineWords);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE,
            DcciDst::CACHELINE_OUT>(value[0]);
        // Invalidate the hardware cache and force a fresh scalar load on
        // every poll. The compiler may otherwise keep the first value live.
        return *reinterpret_cast<volatile __gm__ uint32_t*>(state + line * kPostLineWords);
    }

    __aicore__ bool IsReady(uint32_t row) const {
        const uint32_t published = Read(row);
        if (published == kSfaDependencyFailed) trap();
        if (!published) return false;
        const uint32_t count =
            reinterpret_cast<volatile __gm__ uint32_t*>(state)[row * kPostLineWords + 1] - 1;
        if (!count) return true;
        const uint32_t end = published - 1;
        const uint32_t first = end - count;
        for (uint32_t lane = 0; lane < fetchLanes; ++lane) {
            if (FetchLaneCoversRow(first, end, fetchLanes, lane, 0)) continue;
            const uint32_t completed = Read(rows + lane);
            if (completed == kSfaDependencyFailed) trap();
            if (!FetchLaneCoversRow(first, end, fetchLanes, lane, completed)) return false;
        }
        return true;
    }

    __aicore__ void Wait(uint32_t row) const {
        uint32_t end;
        do {
            end = Read(row);
        } while (!end);
        if (end == kSfaDependencyFailed) trap();

        const uint32_t count =
            reinterpret_cast<volatile __gm__ uint32_t*>(state)[row * kPostLineWords + 1] - 1;
        if (!count) return;
        --end;
        const uint32_t first = end - count;
        for (uint32_t lane = 0; lane < fetchLanes; ++lane) {
            if (FetchLaneCoversRow(first, end, fetchLanes, lane, 0)) continue;
            uint32_t completed;
            do {
                completed = Read(rows + lane);
                if (completed == kSfaDependencyFailed) trap();
            } while (!FetchLaneCoversRow(first, end, fetchLanes, lane, completed));
        }
    }

    __aicore__ void Stamp(uint32_t query, uint32_t phase) const {
        using namespace AscendC;
        if ASCEND_IS_AIV {
            if (!trace) return;
            GlobalTensor<uint64_t> times;
            times.SetGlobalBuffer(trace + (query * 2 + GetSubBlockIdx()) * kSfaTraceWordsPerVector);
            times.SetValue(phase, GetSystemCycle());
            if (phase == 2) times.SetValue(4, GetBlockIdx() / kVectorsPerCube + 1);
            DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE,
                DcciDst::CACHELINE_OUT>(times[0]);
        }
    }
};

}  // namespace lifetchv2
