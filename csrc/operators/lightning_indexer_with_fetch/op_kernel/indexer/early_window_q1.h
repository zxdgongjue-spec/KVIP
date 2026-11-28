// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "fixed_score_groups.h"

namespace fixed_early_q1 {
#if defined(__CCE_AICORE__)
#define KVIP_EARLY_Q1_DEVICE __aicore__
#else
#define KVIP_EARLY_Q1_DEVICE
#endif

KVIP_EARLY_Q1_DEVICE inline uint32_t ServiceGroups(const rotating::RuntimeShape& s) {
    return 2 * s.batch;
}

KVIP_EARLY_Q1_DEVICE inline bool Supported(const rotating::RuntimeShape& s, uint32_t epoch) {
    const uint32_t score = fixed_score::LaunchGroups(s);
    if (!score || s.history != 131072 || score + ServiceGroups(s) > s.aicCount ||
        s.serviceAics * s.rounds != s.liCores || s.serviceLanes != 2 * s.serviceAics) {
        return false;
    }
    return (s.batch == 1 && epoch == 0) || (s.batch == 2 && (epoch == 1 || epoch == 2));
}

#if defined(__CCE_AICORE__)
// The leading 5*batch cache lines use the existing Q1 snapshot and per-Q
// completion layout. Each tail cache line belongs to one request.
__aicore__ inline GM_ADDR TriggerLine(GM_ADDR state, uint32_t batch, uint32_t row) {
    return state + (5 * batch + row) * 128;
}

__aicore__ inline void ResetTrigger(GM_ADDR state, uint32_t batch, uint32_t row) {
    auto line = TriggerLine(state, batch, row);
    auto words = reinterpret_cast<__gm__ volatile uint32_t*>(line);
    words[0] = 0;
    words[1] = 0;
    kvaf_device::CleanCacheLines(line, 128);
}

__aicore__ inline void ReleaseTrigger(GM_ADDR state, uint32_t batch, uint32_t row) {
    auto line = TriggerLine(state, batch, row);
    auto words = reinterpret_cast<__gm__ volatile uint32_t*>(line);
    words[0] = 1;
    kvaf_device::CleanCacheLines(line, 128);
}

__aicore__ inline void WaitTrigger(GM_ADDR state, uint32_t batch, uint32_t row) {
    auto line = TriggerLine(state, batch, row);
    auto words = reinterpret_cast<__gm__ volatile uint32_t*>(line);
    do {
        kvaf_device::CleanCacheLines(line, 128);
    } while (!words[0]);
}

__aicore__ inline void Commit(GM_ADDR state, uint32_t batch, uint32_t row) {
    auto line = TriggerLine(state, batch, row);
    auto words = reinterpret_cast<__gm__ volatile uint32_t*>(line);
    words[1] = 1;
    kvaf_device::CleanCacheLines(line, 128);
}
#endif

#undef KVIP_EARLY_Q1_DEVICE
} // namespace fixed_early_q1
