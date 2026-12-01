// SPDX-License-Identifier: Apache-2.0
#pragma once

// Included inside bs20_stages after RowState, Bind, and PrepareTerminalTeams.
namespace fixed_post {
static_assert(KVIP_FIXED_POST_CORES == 4 || KVIP_FIXED_POST_CORES == 8 ||
              KVIP_FIXED_POST_CORES == 16, "unsupported dedicated Post/CQ core count");

using Binding = terminal_runtime::Binding;
constexpr uint32_t kLineWords = 16;
constexpr uint32_t kRows = 32;
constexpr uint32_t kQueries = 4;
constexpr uint32_t kAgents = KVIP_FIXED_POST_CORES;

__aicore__ inline __gm__ uint64_t* Request(__gm__ Binding* r, uint32_t row, uint32_t q) {
    auto base = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    return base + kLineWords * (1 + 2 * (kQueries * row + q));
}
__aicore__ inline __gm__ uint64_t* Response(__gm__ Binding* r, uint32_t row, uint32_t q) {
    return Request(r, row, q) + kLineWords;
}
__aicore__ inline void FlushLine(__gm__ uint64_t* line) {
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
}
__aicore__ inline bool Flag(__gm__ uint64_t* line) {
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), sizeof(*line));
    return *reinterpret_cast<__gm__ volatile uint64_t*>(line) == 1;
}
__aicore__ inline void Release(__gm__ uint64_t* line) {
    // Complete payload writeback before publishing the flag. Exactly one writer per line.
    FlushLine(line);
    *reinterpret_cast<__gm__ volatile uint64_t*>(line) = 1;
    FlushLine(line);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void ClearFlags(__gm__ uint64_t* base, __gm__ uint32_t* flags) {
    uint32_t i = threadIdx.x;
    auto request = base + kLineWords * (1 + 2 * i);
    asc_stcg(request, uint64_t(0));
    asc_stcg(request + kLineWords, uint64_t(0));
    asc_stcg(flags + uint64_t(i/4)*terminal_runtime::kFlagWordsPerRow
                   + (12+i%4)*32+30, 0U);
    asc_threadfence();
}
__aicore__ inline void Reset(__gm__ Binding* r) {
    auto base = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    // The host changes the clock switch between the timed and diagnostic graphs.
    FlushLine(base);
    base[0] = base[1] ? GetSystemCycle() : 0;
    FlushLine(base);
    Simt::VF_CALL<ClearFlags>(Simt::Dim3{128,1,1}, base,
                              reinterpret_cast<__gm__ uint32_t*>(r->flags));
    SetFlag<HardEvent::V_S>(EVENT_ID0);
    WaitFlag<HardEvent::V_S>(EVENT_ID0);
}
__aicore__ inline void Publish(__gm__ Binding* r, uint32_t row, uint32_t q, const RowState& state) {
    auto line = Request(r, row, q);
    // VF reset bypassed scalar cache; acquire the cleared line before changing payload.
    FlushLine(line);
    line[0] = 0;
    line[1] = state.head;
    line[2] = state.own;
    line[3] = state.own ? state.batches.count : 0;
    for (uint32_t i = 0; i < 4; ++i) line[4+i] = state.batches.ends[i];
    line[8] = state.generation;
    line[9] = state.safe;
    line[10] = state.priorSlots;
    line[11] = state.priorJournalCount;
    line[12] = state.scan;
    line[13] = state.total;
    line[14] = state.topError;
    Release(line);
}
__aicore__ inline void AwaitReady(__gm__ Binding* r, uint32_t row, uint32_t q) {
    while (!Flag(Request(r,row,q))) {}
}
__aicore__ inline void Await(__gm__ Binding* r, uint32_t row, uint32_t q) {
    while (!Flag(Response(r,row,q))) {}
}

// Record exactly the commit boundaries. Empty polls, zero-length Qs, and error CQEs
// cannot produce successful completion clocks.
struct PrivatePort : joint_tail::Port {
    bool timed{};
    uint64_t firstPost{}, lastPost{}, firstCQ{}, lastCQ{};
    __aicore__ inline void Issue(uint64_t head) {
        if (timed) {
            lastPost = GetSystemCycle();
            if (!firstPost) firstPost = lastPost;
        }
        joint_tail::Port::Issue(head);
    }
    __aicore__ inline void Consume(uint64_t cursor, bool success) {
        if (timed && success) {
            lastCQ = GetSystemCycle();
            if (!firstCQ) firstCQ = lastCQ;
        }
        joint_tail::Port::Consume(cursor, success);
    }
};
struct Job {
    joint_tail::Saved progress;
    PrivatePort port;
    uint32_t generation;
};

__aicore__ inline void Start(Job& job, __gm__ Binding* r, __gm__ rotating::Context* ctx, bool timed) {
    auto& s = job.progress;
    auto& p = job.port;
    auto line = Request(r,s.row,s.query);
    static_cast<joint_tail::Port&>(p) = joint_tail::Bind(r,ctx,s.row,s.query);
    p.timed = timed;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.queue),sizeof(*p.queue));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.post),sizeof(*p.post));
    const uint64_t head = line[1];
    const uint32_t own = uint32_t(line[2]), count = uint32_t(line[3]);
    uint32_t ends[4];
    for (uint32_t i=0; i<4; ++i) ends[i] = uint32_t(line[4+i]);
    job.generation = uint32_t(line[8]);
    bool clean = line[9] && !p.queue->poisoned && p.Depth() >= 2 && p.Producer() == head;
    if (clean && joint_tail::Arm(s,head,p.Cursor(),count,ends,own,false,1,p.Key())) {
        // Account for each real doorbell including the first with the original private SQ.
        p.post->head = head;
        p.post->count = 0;
        p.post->pending = 0;
        p.post->error = 0;
    } else {
        s.phase = joint_tail::Phase::Prepared;
        s.stop = true;
        s.error = p.queue->last_error ? p.queue->last_error : p.Invalid();
        s.issued = p.post->pending;
    }
}
__aicore__ inline void Finish(Job& job, __gm__ Binding* r, uint32_t physicalCore) {
    auto& s = job.progress;
    auto& p = job.port;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.queue),sizeof(*p.queue));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.post),sizeof(*p.post));
    auto line = Response(r,s.row,s.query);
    FlushLine(line);
    line[0] = 0;
    line[1] = s.error;
    line[2] = p.firstPost;
    line[3] = p.firstCQ;
    line[4] = p.lastCQ;
    line[5] = s.issued && s.key ? physicalCore+1 : 0;
    line[6] = s.key ? s.issued : 0;
    line[7] = s.success;
    line[8] = p.lastPost;
    line[9] = s.seen;
    line[10] = job.generation;
    line[11] = p.timed ? GetSystemCycle() : 0;
    line[12] = s.issued-s.seen; // Preserve already-pending CQEs on a failed ownership check.
    Release(line);
    s.phase = joint_tail::Phase::Done;
}

// Each agent owns all batches (and the CQ consumer) of each assigned private Q.
// Interleave queues: a late WQE ticket or an empty CQ never blocks another ready Q.
__aicore__ inline void Serve(__gm__ Binding* r, uint32_t agent, uint32_t physicalCore) {
    auto schedule = reinterpret_cast<__gm__ TerminalRowSchedule*>(r->reserved[1]);
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto control = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    FlushLine(control);
    const bool timed = control[1] != 0;
    constexpr uint32_t nJobs = kRows*kQueries/kAgents;
    Job jobs[nJobs]{};
    uint32_t used = 0;
    for (uint32_t team = 0; team < 16; ++team) {
        uint32_t q = (agent+kAgents-team%kAgents)%kAgents;
        if (q >= kQueries) continue;
        auto first = LoadScheduleWord(schedule->order+team);
        auto second = LoadScheduleWord(schedule->order+31-team);
        joint_tail::Begin(jobs[used++].progress,first,q);
        joint_tail::Begin(jobs[used++].progress,second,q);
    }
    uint32_t remaining = used;
    // q=1 additionally owns the row's private prefetch CQ. Probe settled rows while
    // other queues make progress; never block a still-eligible private doorbell.
    bool hasPrefetch = false;
    while (remaining) {
        bool progressed = false;
        for (uint32_t i = 0; i < used; ++i) {
            auto& job = jobs[i];
            auto& s = job.progress;
            if (s.phase == joint_tail::Phase::Done || s.phase == joint_tail::Phase::Retiring) continue;
            if (s.phase == joint_tail::Phase::Preparing) {
                if (!Flag(Request(r,s.row,s.query))) continue;
                Start(job,r,ctx,timed);
            }
            auto seen = s.seen;
            joint_tail::PollOne(s,job.port);
            progressed |= s.seen != seen;
            if (joint_tail::PostOne(s,job.port) &&
                job.port.Producer() != s.sqHead+s.ends[s.issued-1]) {
                // The actual owner validates the doorbell advanced its own SQ before polling.
                s.error = job.port.Invalid();
                s.stop = true;
            }
            if (joint_tail::Settled(s)) {
                // Retire non-prefetch owners immediately. Q1 owns this row's outstanding
                // LI prefetch and only drains it here when ready.
                if (s.query != 1) Finish(job,r,physicalCore);
                else {
                    s.phase = joint_tail::Phase::Retiring;
                    hasPrefetch = true;
                }
                --remaining;
            }
        }
        if (hasPrefetch && progressed && remaining) {
            hasPrefetch = false;
            for (uint32_t i = 0; i < used; ++i) {
                auto& job = jobs[i];
                auto& s = job.progress;
                if (s.phase != joint_tail::Phase::Retiring) continue;
                auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags)
                           + terminal_runtime::RowFlagOffset(s.row);
                bool ready = true;
                for (uint32_t q = 0; q < kQueries && ready; ++q)
                    ready = LoadScheduleWord(flags+(12+q)*32+30) == job.generation;
                if (ready) {
                    s.phase = joint_tail::Phase::Prepared;
                    s.checkedPrefetch = false;
                    joint_tail::EarlyOwnPrefetch(ctx,s);
                    if (s.prefetched) { Finish(job,r,physicalCore); continue; }
                    s.phase = joint_tail::Phase::Retiring;
                }
                hasPrefetch = true;
            }
        }
    }
    for (uint32_t i = 0; i < used; ++i) {
        auto& job = jobs[i];
        auto& s = job.progress;
        if (s.phase != joint_tail::Phase::Retiring) continue;
        // Index uses a SIMT store to slots, on the cache line the scalar prefetch cleanup
        // writes back. All four Index outputs precede that writeback, even for tiny rows.
        auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags)
                   + terminal_runtime::RowFlagOffset(s.row);
        for (uint32_t q = 0; q < kQueries; ++q) {
            while (LoadScheduleWord(flags+(12+q)*32+30) != job.generation) {}
        }
        rotating::CompleteTerminalPrefetch(ctx,s.row);
        Finish(job,r,physicalCore);
    }
}
__aicore__ inline void LoadSettled(__gm__ Binding* r, uint32_t row, uint32_t q,
                                  const RowState& state, joint_tail::Saved& s) {
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto p = joint_tail::Bind(r,ctx,row,q);
    auto line = Response(r,row,q);
    Await(r,row,q);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.queue),sizeof(*p.queue));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p.post),sizeof(*p.post));
    joint_tail::Begin(s,row,q);
    s.phase = joint_tail::Phase::Prepared;
    s.owner = ctx->rowOwners ? reinterpret_cast<__gm__ uint32_t*>(ctx->rowOwners)[row] : row;
    s.total = state.total;
    s.first = state.first;
    s.n = state.n;
    s.own = state.own;
    s.scan = state.scan;
    s.topError = state.topError;
    s.packError = state.packError;
    s.indexError = state.indexError;
    s.generation = state.generation;
    s.prefetched = q == 1;
    s.count = state.own ? state.batches.count : 0;
    s.issued = uint32_t(line[12]+line[9]);
    s.success = uint32_t(line[7]);
    s.seen = uint32_t(line[9]);
    s.error = line[10]==s.generation ? line[1] : p.Invalid();
    s.stop = s.error != 0;
}
} // namespace fixed_post
