#pragma once
#include <stdint.h>

namespace rotating {
#if defined(__CCE_AICORE__)
#define KVIP_TERMINAL_PLAN __aicore__
#else
#define KVIP_TERMINAL_PLAN
#endif

struct TerminalBatches {
    uint32_t ends[4]{};
    uint32_t count = 0;
    uint32_t stride = 0;
    uint32_t total = 0;

    KVIP_TERMINAL_PLAN uint32_t End(uint32_t segment) const {
        if (!stride) return ends[segment];
        const uint32_t end = (segment + 1) * stride;
        return end < total ? end : total;
    }
};

KVIP_TERMINAL_PLAN inline TerminalBatches PlanTerminalBatches(
    uint32_t own, uint32_t slots, uint32_t priorSlots, uint32_t limit = 0) {
    TerminalBatches plan{};
    if (limit && own > limit) {
        plan.count = 1 + (own - 1) / limit;
        plan.stride = limit;
        plan.total = own;
        return plan;
    }
    constexpr uint32_t kPacingThreshold = 256;
    if (!limit && own > 1 && slots >= priorSlots && slots - priorSlots >= kPacingThreshold) {
        // Start a long row with 1/16 of each Q's work, then release the rest in thirds.
        for (uint32_t numerator = 1; numerator < 16; numerator += 5) {
            const uint32_t end = (own * numerator + 15) / 16;
            if (end < own && (plan.count == 0 || end > plan.ends[plan.count - 1])) {
                plan.ends[plan.count++] = end;
            }
        }
    }
    plan.ends[plan.count++] = own;
    return plan;
}

#undef KVIP_TERMINAL_PLAN
}
