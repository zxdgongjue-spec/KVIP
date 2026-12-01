// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace fixed_index {
constexpr uint32_t kPostTeams = KVIP_FIXED_POST_CORES / 4;
static_assert(KVIP_FIXED_POST_CORES == 4 || KVIP_FIXED_POST_CORES == 8 ||
              KVIP_FIXED_POST_CORES == 16, "dedicated Post AIV count");

__aicore__ inline __gm__ uint64_t* Trace(__gm__ terminal_runtime::Binding* r,
                                          uint32_t row, uint32_t q) {
    return reinterpret_cast<__gm__ uint64_t*>(r->times) + terminal_runtime::QueryTraceOffset(row,q);
}

__aicore__ inline void FlushTracePair(__gm__ terminal_runtime::Binding* r,
                                       const uint32_t* rows, uint32_t q) {
    if ((r->options & 1U) || r->reserved[8]) {
        for (uint32_t side=0; side<2; ++side)
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(Trace(r,rows[side],q)),256);
    }
}

// The error and its generation occupy two unused words in the original Q's
// diagnostic line. All accesses to this cross-core signal bypass scalar cache.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void IndexDoneVF(
        __gm__ uint32_t* flags, uint32_t q, uint32_t rowA, uint32_t rowB,
        uint32_t genA, uint32_t genB, uint32_t errorA, uint32_t errorB) {
    const uint32_t side = threadIdx.x;
    if (side < 2) {
        uint32_t row = side ? rowB : rowA;
        auto line = flags + uint64_t(row)*terminal_runtime::kFlagWordsPerRow + (12 + q) * 32;
        asc_stcg(line+29, side ? errorB : errorA);
        asc_threadfence();
        asc_stcg(line+30, side ? genB : genA);
        asc_threadfence();
    }
}

__aicore__ inline void PublishIndex(__gm__ terminal_runtime::Binding* r,
                                     const uint32_t* rows, uint32_t q, const RowState* states) {
    auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags);
    FlushTracePair(r,rows,q);
    Simt::VF_CALL<IndexDoneVF>(Simt::Dim3{32,1,1},flags,q,rows[0],rows[1],
                               states[0].generation,states[1].generation,
                               states[0].indexError,states[1].indexError);
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}

__aicore__ inline void AwaitIndex(__gm__ terminal_runtime::Binding* r,
                                    uint32_t row, uint32_t q, RowState& state) {
    auto line = reinterpret_cast<__gm__ uint32_t*>(r->flags) +
                terminal_runtime::RowFlagOffset(row) + (12 + q) * 32;
    while (LoadScheduleWord(line+30) != state.generation) {}
    state.indexError = LoadScheduleWord(line+29);
    state.first = state.total * q / 4;
    state.n = state.total <= rotating::kChangeCapacity ?
              state.total * (q+1) / 4 - state.first : 0;
}

__aicore__ inline void BorrowedIndex(GM_ADDR binding, uint32_t team, uint32_t q,
                                       FineProgress& noTransport) {
    auto r = reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto schedule = reinterpret_cast<__gm__ TerminalRowSchedule*>(r->reserved[1]);
    const uint32_t rows[] = {LoadScheduleWord(schedule->order+team),
                             LoadScheduleWord(schedule->order+31-team)};
    RowState states[2]{};
    for (uint32_t side=0; side<2; ++side) {
        fixed_post::AwaitReady(r,rows[side],q);
        auto request = fixed_post::Request(r,rows[side],q);
        auto& state = states[side];
        state.generation = request[8];
        state.priorSlots = request[10];
        state.priorJournalCount = request[11];
        state.scan = request[12];
        state.total = request[13];
        state.topError = request[14];
    }
    // Publish() follows the source team's joint WQE/old-mapping barrier.
    // Index reads the immutable plan immediately, independently of SQ credit.
    FlushTracePair(r,rows,q);
    IndexBoth(binding,rows[0],rows[1],q,states,noTransport);
    PublishIndex(r,rows,q,states);
#if KVIP_FIXED_ROW_PREFETCH
    // Lanes 2 and 3 consume one borrowed row apiece. The donated Index has
    // already been published for both rows before this lane can block.
    const uint32_t side = q%2, block = GetBlockIdx();
    if (block == fixed_post::PrefetchCore(team,side)) {
        auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
        auto c = reinterpret_cast<__gm__ rotating::Context*>(a->context);
        fixed_post::DrainIndexedRow(r,c,rows[side],states[side].generation,block);
    }
#endif
}

__aicore__ inline void Run(GM_ADDR binding,const uint32_t* rows,uint32_t q,RowState* states) {
    auto r = reinterpret_cast<__gm__ terminal_runtime::Binding*>(binding);
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto c = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    const uint32_t block = GetBlockIdx();
    const uint32_t team = block / 4;
    FlushTracePair(r,rows,q);
#if KVIP_FIXED_READY_PAIR
    const bool noFinal = !q && states[0].total == states[0].priorSlots &&
                         states[1].total == states[1].priorSlots;
    fixed_post::Publish(r,rows[0],q,states[0],noFinal);
    fixed_post::Publish(r,rows[1],q,states[1]);
#else
    for (uint32_t side=0; side<2; ++side) fixed_post::Publish(r,rows[side],q,states[side]);
#endif
    if (team < kPostTeams) {
        fixed_post::Serve(r,block,block);
        for (uint32_t side=0; side<2; ++side) AwaitIndex(r,rows[side],q,states[side]);
    } else {
        // A default FineProgress has a zero refill mask; its Index checkpoints
        // issue zero CQ reads and zero doorbells on these AIVs.
        FineProgress noTransport{};
        IndexBoth(binding,rows[0],rows[1],q,states,noTransport);
        PublishIndex(r,rows,q,states);
        if (team < 2*kPostTeams) BorrowedIndex(binding,team-kPostTeams,q,noTransport);
#if KVIP_FIXED_ROW_PREFETCH
        // Lanes 0 and 1 each own one prefetch queue in their own row pair.
        // All Index work of this lane, including both borrowed rows, is visible.
        const uint32_t side = q%2;
        if (block == fixed_post::PrefetchCore(team,side))
            fixed_post::DrainIndexedRow(r,c,rows[side],states[side].generation,block);
#endif
    }

    // Each original lane rejoins its original Q after both stages have
    // finished. Preserve the four-Q shared commit and the common row order.
#if KVIP_FIXED_READY_PAIR
    const uint32_t first = fixed_post::FirstSide(r,rows,q,states);
    for (uint32_t ordinal=0; ordinal<2; ++ordinal) {
        const uint32_t side = first ^ ordinal;
#else
    for (uint32_t side=0; side<2; ++side) {
#endif
        const uint32_t row = rows[side];
        joint_tail::Saved saved{};
        fixed_post::LoadSettled(r,row,q,states[side],saved);
        auto port = joint_tail::Bind(r,c,row,q);
        auto trace = Trace(r,row,q);
        const bool clocks = (r->options & 1U) || r->reserved[8];
        if (clocks) {
            auto response = fixed_post::Response(r,row,q);
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace),256);
            trace[4] = response[2] ? response[2] : response[11];
            trace[23] = response[4];
        }
        if (q == 1) {
            // The finishing lane must observe errors published by the worker
            // that drained this row's prefetch queue.
            auto request = reinterpret_cast<__gm__ rotating::Row*>(c->rows) + row;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(&request->error),
                                        sizeof(request->error));
        }
        joint_tail::Retire(r,a,c,saved,port);
        if (clocks && !(r->options & 1U)) {
            trace[10] = GetSystemCycle();
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace),256);
        }
    }
}

// The isolated test has no fallback to the 64-poster path. A non-identity
// route cannot safely reuse the two-row schedule and must fail validation.
__aicore__ inline void RejectRoute(__gm__ pipeline_ab::Args* a,__gm__ rotating::Context* c,
                                   uint32_t row,uint32_t q) {
    constexpr uint32_t error=0x40000000U;
    auto query = reinterpret_cast<__gm__ uint32_t*>(a->queryErrors) + (row*4+q)*32;
    query[0]=error;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(query),128);
    if (!q) {
        auto status = reinterpret_cast<__gm__ uint32_t*>(c->rowStatus) + row*32;
        status[0]=error;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(status),128);
    }
}
}
