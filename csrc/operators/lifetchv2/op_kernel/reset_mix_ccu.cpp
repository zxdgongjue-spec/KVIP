#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "kvaf_ccu_mix_device.h"
#endif

// Keep the vector-only reset separate. CANN 9.2 uses the first task type
// in each translation unit for every kernel in that file.
extern "C" __global__ __aicore__ void lifetch_v2_reset_mix_ccu(GM_ADDR mixArgs, GM_ADDR ready) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t round = GetBlockIdx();
        const auto args = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(mixArgs);
        const auto gate = args[round].desc_hbm_base + args[round].desc_hbm_bytes;
        // Each round owns a 256-byte ready record. Its first line contains
        // the release and timestamp. Both it and the CCU gate start closed.
        auto* zero = reinterpret_cast<__ubuf__ uint64_t*>(get_imm(0U));
        for (unsigned i = 0; i < 8; ++i) zero[i] = 0;
        set_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
        kvaf_ccu_aiv::WriteUbToGmUncached(reinterpret_cast<uint64_t>(ready) + round * 256, 0, 64);
        kvaf_ccu_aiv::WriteUbToGmUncached(gate, 0, 64);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}
