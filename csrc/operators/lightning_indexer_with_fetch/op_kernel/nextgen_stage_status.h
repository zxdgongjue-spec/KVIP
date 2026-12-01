#pragma once
#include <stdint.h>
#if defined(__CCE_AICORE__)
#include "kernel_operator.h"
#endif

namespace nextgen {

// One cache-line record per AIV lane / logical query row.
// Host initializes expected_epoch and clears the remaining words before launch.
// Device publishes published_epoch last, after payload and output writes are visible.
constexpr uint32_t kStageStatusLanes = 64;
constexpr uint32_t kStageStatusWords = 16;
constexpr uint32_t kStageStatusBytes = kStageStatusLanes * kStageStatusWords * sizeof(uint32_t);

enum StageStatusCode : uint32_t {
    kStageNotRun = 0,
    kStageComplete = 1,
    kStageEmpty = 2,
    kStageErrorBase = 0x100
};

struct alignas(64) StageLaneStatus {
    uint32_t expected_epoch;
    uint32_t published_epoch;
    uint32_t code;
    uint32_t tasks;
    uint32_t tiles;
    uint32_t error;
    uint32_t reserved[10];
};
static_assert(sizeof(StageLaneStatus) == 64, "NextGen stage status lane ABI");
static_assert(alignof(StageLaneStatus) == 64, "NextGen stage status alignment");

#if defined(__CCE_AICORE__)
// Publish payload first, then the epoch as the commit record. A host or
// downstream stage must accept a record only when published_epoch matches
// the host-prepared expected_epoch.
__aicore__ inline void PublishStageStatus(__gm__ uint32_t* base,
                                          uint32_t lane,
                                          uint32_t code,
                                          uint32_t tasks,
                                          uint32_t tiles,
                                          uint32_t error) {
    using namespace AscendC;
    if (!base || lane >= kStageStatusLanes) return;
    auto p = base + lane * kStageStatusWords;
    // Host refreshes expected_epoch for each invocation / Graph Replay.
    // Bypass DCache so this publisher cannot consume a stale prior epoch.
    const uint32_t epoch = ReadGmByPassDCache<uint32_t>(p);
    if (epoch == 0) {
        code = kStageErrorBase + 1;
        error = 1;
    }
    WriteGmByPassDCache<uint32_t>(p + 2, code);
    WriteGmByPassDCache<uint32_t>(p + 3, tasks);
    WriteGmByPassDCache<uint32_t>(p + 4, tiles);
    WriteGmByPassDCache<uint32_t>(p + 5, error);
    DataSyncBarrier<MemDsbT::DDR>();
    WriteGmByPassDCache<uint32_t>(p + 1, epoch);
    DataSyncBarrier<MemDsbT::DDR>();
}
#endif

} // namespace nextgen
