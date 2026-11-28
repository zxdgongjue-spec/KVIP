// SPDX-License-Identifier: Apache-2.0
#pragma once

// Opt-in debugging. Each invocation owns its buffer, and each AIV writes
// only the slots of its own queries. The ordinary performance path is off.
namespace topk_snapshots {
enum Phase : uint32_t { BeforeLastWindow, AfterLastWindow, TerminalTopK, kPhases };
constexpr uint32_t kHeaderWords = 32;
constexpr uint32_t kTop = 2048;
constexpr uint32_t kRecordWords = kHeaderWords + kTop;

template<bool LocalIds>
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void Copy(
    __gm__ uint32_t* header, __gm__ uint32_t* saved, __ubuf__ uint32_t* local, __gm__ uint32_t* dst) {
    if (threadIdx.x < kHeaderWords) {
        asc_stcg(dst + threadIdx.x, asc_ldcg(header + threadIdx.x));
    }
    for (uint32_t i = threadIdx.x; i < kTop; i += 256) {
        uint32_t token;
        if constexpr (LocalIds) token = local[i];
        else token = asc_ldcg(saved + i);
        asc_stcg(dst + kHeaderWords + i, token);
    }
    asc_threadfence();
}

template<bool LocalIds = false>
__aicore__ inline void Capture(__gm__ rotating::Context* ctx, __gm__ uint32_t* buffer,
                              uint32_t query, Phase phase, __ubuf__ uint32_t* local = nullptr) {
    using namespace AscendC;
    auto header = reinterpret_cast<__gm__ uint32_t*>(rotating::TopKHeader(ctx)) + query * kHeaderWords;
    constexpr uint32_t prefixRowBytes = 4 * kTop * 6 + 1024;
    auto prefix = ctx->incremental + uint64_t(ctx->shape.batch) * 512 + uint64_t(query / 4) * prefixRowBytes;
    auto saved = reinterpret_cast<__gm__ uint32_t*>(prefix + 4 * kTop * sizeof(uint16_t)) + (query % 4) * kTop;
    auto dst = buffer + (query * kPhases + phase) * kRecordWords;
    PipeBarrier<PIPE_ALL>();
    Simt::VF_CALL<Copy<LocalIds>>(Simt::Dim3{256, 1, 1}, header, saved, local, dst);
    SetFlag<HardEvent::V_S>(EVENT_ID5);
    WaitFlag<HardEvent::V_S>(EVENT_ID5);
}
} // namespace topk_snapshots
