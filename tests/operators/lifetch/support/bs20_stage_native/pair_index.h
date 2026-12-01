// SPDX-License-Identifier: Apache-2.0
#pragma once

// Counters in the original row's lifetime block are reset by the normal four-Q retire.
// Words 25 and 27 of each private diagnostic line are reserved for this pair join.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void JoinPairIndex(
        __gm__ uint32_t* flagsA, __gm__ uint32_t* flagsB, const uint32_t rowSide,
        const uint32_t lane, uint32_t genA, uint32_t genB, uint32_t ownError,
        __ubuf__ uint32_t* errors) {
    if (threadIdx.x == 0) {
        auto dest = (rowSide ? flagsB : flagsA) + (12 + lane) * 32;
        asc_stcg(dest + 27, ownError);
        asc_threadfence();
        asc_stcg(dest + 25, rowSide ? genB : genA);
        asc_threadfence();
    }
    const uint32_t tid = threadIdx.x;
    const uint32_t expected = tid < 2 ? genA : genB;
    auto line = (tid < 2 ? flagsA : flagsB) + (12 + (tid & 1U)) * 32;
    uint32_t ready;
    do {
        ready = asc_ballot(tid >= 4 || asc_ldcg(line + 25) == expected);
    } while (ready != UINT32_MAX);
    if (tid < 4) errors[tid] = asc_ldcg(line + 27);
    asc_threadfence_block();
}

__aicore__ inline void IndexBoth(GM_ADDR binding, uint32_t first, uint32_t second,
                                  uint32_t q, RowState* states, FineProgress& progress) {
    auto r = reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
#if KVIP_STAGE_FLOW || KVIP_FIXED_POST_CORES
    constexpr bool useFour = false;
#else
    auto policy = reinterpret_cast<__gm__ volatile uint64_t*>(r->reserved[7]);
    const bool useFour = policy && (policy[0] & 15U) == 4U;
#endif
    if (useFour || states[0].total > kSmallIndexChanges || states[1].total > kSmallIndexChanges) {
        // The native four-way capacity path retains its proven scratch bounds
        // for batches with more than 2,048 assignments in either request.
        IndexFine(binding, first, q, states[0], progress);
        IndexFine(binding, second, q, states[1], progress);
        return;
    }
    const uint32_t side = q / 2, lane = q % 2;
    IndexHalf(binding, side ? second : first, lane, q, states[side], progress);
    auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags);
    TPipe pipe;
    TBuf<TPosition::VECCALC> tmp;
    pipe.InitBuffer(tmp, 128);
    auto local = tmp.Get<uint32_t>();
    Simt::VF_CALL<JoinPairIndex>(Simt::Dim3{32,1,1},
        flags+terminal_runtime::RowFlagOffset(first), flags+terminal_runtime::RowFlagOffset(second),
        side, lane, states[0].generation, states[1].generation, states[side].indexError,
        reinterpret_cast<__ubuf__ uint32_t*>(local.GetPhyAddr()));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    progress.Advance();
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
    for (uint32_t i=0; i<2; ++i) {
        auto& s = states[i];
        s.indexError = local.GetValue(2*i) | local.GetValue(2*i+1);
        // The final join still has four original private Q owners and partitions.
        s.first = s.total * q / 4;
        s.n = s.total * (q+1) / 4 - s.first;
    }
    pipe.Destroy();
}
