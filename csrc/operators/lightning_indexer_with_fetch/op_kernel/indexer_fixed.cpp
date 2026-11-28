// Extra K-page producers for small fixed batches. Original PR30 entry points
// are compiled independently and use the original scoring and service layout.
#define KVIP_FIXED_SCORE_SHARDS 1
#define KVIP_WINDOW_Q1 1
#define QLIKernel FixedScoreQLIKernel
#include "kernel_operator.h"
#include "fixed_score_groups.h"
#include "terminal/terminal_runtime_abi.h"
#include "indexer/entry.h"

#if defined(__CCE_AICORE__)
namespace {
template <SequenceLiPhase Phase, bool Reassign = false, bool EarlyQ1 = false>
__aicore__ inline void FixedLi(GM_ADDR bindings, GM_ADDR terminal, uint32_t epoch = 0) {
    auto args = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
    auto ready = reinterpret_cast<__gm__ uint32_t*>(args->reserved[3]);
    auto windowQ1 = reinterpret_cast<GM_ADDR>(args->reserved[5]);
    auto coldReceipts = Reassign ? reinterpret_cast<__gm__ uint32_t*>(args->reserved[7]) : nullptr;
    auto early = EarlyQ1 ? reinterpret_cast<GM_ADDR>(args->reserved[8]) : nullptr;
    auto scoreTrace = Reassign ? nullptr : reinterpret_cast<GM_ADDR>(args->reserved[7]);
    if constexpr (Phase == SequenceLiPhase::Hot) {
        if ASCEND_IS_AIV {
            const uint32_t block = AscendC::GetBlockIdx();
            auto bindingsWords = reinterpret_cast<__gm__ const uint64_t*>(bindings);
            auto ctx = reinterpret_cast<__gm__ rotating::Context*>(bindingsWords[14]);
            if constexpr (Reassign) {
                const auto shape = rotating::LoadRuntimeShape(ctx);
                const uint32_t coldGroups = fixed_score_reassign::ColdGroups(shape);
                const uint32_t hotGroups = AscendC::GetBlockNum();
                // Small Cold launches can use more groups than Hot.
                for (uint32_t aiv = block; aiv < 2 * coldGroups; aiv += 2 * hotGroups) {
                    auto line = ready + aiv * 32;
                    *line = 0;
                    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
                }
                if (coldReceipts && block % 2 == 0) {
                    for (uint32_t group = block / 2; group < coldGroups; group += hotGroups) {
                        auto line = coldReceipts + group * 32;
                        for (uint32_t epoch = 1; epoch < shape.rounds; ++epoch) line[epoch] = 0;
                        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
                    }
                }
                if (windowQ1) fixed_window_q1::Reset(windowQ1, shape.batch, block);
            } else {
                auto line = ready + block * 32;
                *line = 0;
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
                if (windowQ1 || early) {
                    const auto shape = rotating::LoadRuntimeShape(ctx);
                    if (windowQ1) fixed_window_q1::Reset(windowQ1, shape.batch, block);
                    if constexpr (EarlyQ1) {
                        if (early) {
                            fixed_window_q1::Reset(early, shape.batch, block);
                            if (block < shape.batch) fixed_early_q1::ResetTrigger(early, shape.batch, block);
                        }
                    }
                }
            }
        }
    }
    RunLi<Phase, Reassign, EarlyQ1>(bindings, reinterpret_cast<GM_ADDR>(ready),
        reinterpret_cast<GM_ADDR>(coldReceipts), scoreTrace, early, epoch, windowQ1);
}
}
#endif
extern "C" __global__ __aicore__ void v9_li_fixed_hot(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Hot>(bindings, terminal);
#endif
}

extern "C" __global__ __aicore__ void v9_li_fixed_cold(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Cold>(bindings, terminal);
#endif
}

extern "C" __global__ __aicore__ void v9_li_fixed_reassign_hot(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Hot, true>(bindings, terminal);
#endif
}

extern "C" __global__ __aicore__ void v9_li_fixed_reassign_cold(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Cold, true>(bindings, terminal);
#endif
}

extern "C" __global__ __aicore__ void v9_li_fixed_early_q1_hot(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Hot, false, true>(bindings, terminal);
#endif
}

extern "C" __global__ __aicore__ void v9_li_fixed_early_q1_cold(GM_ADDR bindings, GM_ADDR terminal, uint32_t epoch) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    FixedLi<SequenceLiPhase::Cold, false, true>(bindings, terminal, epoch);
#endif
}
