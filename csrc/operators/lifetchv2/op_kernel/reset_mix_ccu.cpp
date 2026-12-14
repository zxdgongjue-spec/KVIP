#include "kernel_operator.h"

#if defined(__CCE_AICORE__)
#include "kvaf_ccu_mix_device.h"
#include "score_bindings.h"
#include "round_schedule.h"
#include "simt_api/asc_simt.h"
#include "prefill_post.h"

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void ClearMixCount(__gm__ uint32_t* count) {
    if (!AscendC::Simt::GetThreadIdx()) asc_stcg(count, 0U);
}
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

extern "C" __global__ __aicore__ void lifetch_v2_prefill_post(GM_ADDR mixArgs) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const auto args = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(mixArgs);
        auto failures = reinterpret_cast<__ubuf__ uint32_t*>(get_imm(0U));
        Simt::VF_CALL<prefill_post::Build>(Simt::Dim3{prefill_post::kLanes,1,1},
                                           args + GetBlockIdx(), failures);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

// Only the consumer-only diagnostic captures this single AIV after the fork.
// The first 64 bytes hold five relative delays and a replay ID. The second
// line records the five issue stamps, first DMA completion, error and ID.
extern "C" __global__ __aicore__ void lifetch_v2_release_mix_ccu(GM_ADDR mixArgs, GM_ADDR control) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const auto args = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(mixArgs);
        const uint64_t addr = reinterpret_cast<uint64_t>(control);
        const auto input = reinterpret_cast<const volatile __gm__ uint64_t*>(control);
        auto* gate = reinterpret_cast<__ubuf__ uint64_t*>(get_imm(0U));
        auto* report = reinterpret_cast<__ubuf__ uint64_t*>(get_imm(64U));
        uint64_t delays[5], gates[5];
        kvaf_ccu_aiv::FlushCacheRange(addr, 64);
        uint32_t error = 0;
        for (unsigned i = 0; i < 5; ++i) {
            gates[i] = args[i].desc_hbm_base + args[i].desc_hbm_bytes;
            delays[i] = input[i];
            if (delays[i] > 250000 || (i ? delays[i] < delays[i - 1] : delays[i] != 0)) error = 1;
        }
        report[7] = input[5];
        for (unsigned i = 0; i < 8; ++i) gate[i] = uint64_t(i == 0);
        uint64_t origin = 0;
        for (unsigned i = 0; i < 5; ++i) {
            // A malformed schedule or stalled counter must not strand the
            // waiting CCU missions. Open every gate and reject the report.
            uint64_t now = GetSystemCycle();
            if (i && !error) {
                for (uint32_t poll = 0; now - origin < delays[i] && poll < 1000000U; ++poll)
                    now = GetSystemCycle();
                if (now < origin || now - origin < delays[i]) error = 2;
            }
            report[i] = now;
            set_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
            wait_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
            kvaf_ccu_aiv::WriteUbToGmUncached(gates[i], 0, 64);
            set_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
            wait_flag(PIPE_MTE3, PIPE_S, static_cast<event_t>(0));
            if (!i) origin = GetSystemCycle();
        }
        report[5] = origin;
        report[6] = error;
        set_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
        wait_flag(PIPE_S, PIPE_MTE3, static_cast<event_t>(0));
        kvaf_ccu_aiv::WriteUbToGmUncached(addr + 64, 64, 64);
        PipeBarrier<PIPE_ALL>();
    }
#endif
}

// Full batch reset before the CCU fork. At BS20, 60 independent AIVs each
// fill one third of a pending-slot row. Only its first AIV resets row state.
extern "C" __global__ __aicore__ void lifetch_v2_reset_mix_all(
    GM_ADDR bindings, GM_ADDR rowCountPointers, GM_ADDR mixArgs, GM_ADDR ready,
    uint32_t rows, uint32_t rounds, uint32_t history, uint32_t wordsPerRow, uint32_t parts) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        using namespace AscendC;
        const uint32_t block = GetBlockIdx();
        const uint32_t row = block % rows, part = block / rows;
        const bool hybrid = (parts & lifetchv2::kHybridReset) != 0;
        parts &= ~lifetchv2::kHybridReset;
        if (part >= parts) return;
        const auto args = reinterpret_cast<const __gm__ lifetchv2::ScoreBindings*>(bindings);
        constexpr uint32_t stateWords = 29 * lifetchv2::kPostLineWords;
        constexpr uint32_t tile = 4096;
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, tile * sizeof(uint32_t));
        auto data = buffer.Get<uint32_t>();
        GlobalTensor<uint32_t> output;
        if (!part) {
            Duplicate(data, 0U, tile);
            SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
            WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
            if (row < rounds) {
                const auto leases = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(mixArgs);
                const auto gate = leases[row].desc_hbm_base + leases[row].desc_hbm_bytes;
                const auto offset = static_cast<uint32_t>(data.GetPhyAddr());
                kvaf_ccu_aiv::WriteUbToGmUncached(reinterpret_cast<uint64_t>(ready) + row * 256, offset, 64);
                kvaf_ccu_aiv::WriteUbToGmUncached(gate, offset, 64);
            }
            output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->ready));
            DataCopy(output[row * wordsPerRow], data, wordsPerRow);
            output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->postState));
            DataCopy(output[row * stateWords], data, stateWords);
            if (hybrid) {
                // HybridPack overwrites every lease count, including empty
                // leases. The baseline Post instead needs the FIFO cleared.
                const auto f = reinterpret_cast<const __gm__ lifetchv2::FetchBindings*>(rowCountPointers);
                constexpr uint32_t line = lifetchv2::kPostLineWords;
                output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(f->fifo));
                DataCopy(output[row * line], data, line);
                if (!row) {
                    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(f->tail));
                    DataCopy(output, data, line);
                    output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(f->completion));
                    DataCopy(output, data, 4 * line);
                }
            } else {
                const auto count = reinterpret_cast<const __gm__ uint64_t*>(rowCountPointers)[row];
                if (count) Simt::VF_CALL<ClearMixCount>(Simt::Dim3{32,1,1}, reinterpret_cast<__gm__ uint32_t*>(count));
            }
            PipeBarrier<PIPE_ALL>();
        }
        Duplicate(data, UINT32_MAX, tile);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
        WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
        output.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(args->pendingSlots));
        for (uint32_t offset = part * tile; offset < history; offset += parts * tile) {
            const uint32_t count = history - offset < tile ? history - offset : tile;
            DataCopy(output[uint64_t(row) * history + offset], data, count);
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();
    }
#endif
}
