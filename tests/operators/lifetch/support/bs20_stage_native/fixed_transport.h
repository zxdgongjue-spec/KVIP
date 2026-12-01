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
    line[15] = state.slotBase;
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
    bool indexReady;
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

__aicore__ inline void FinishPrefetch(Job& job, __gm__ Binding* r, uint32_t physicalCore) {
    if (job.port.queue) { // ordinary private queue, including its checked error path
        Finish(job,r,physicalCore);
    } else {
        // A clean, empty private Q still depends on its row's real prefetch CQ.
        // Only this agent changes 0 -> 2. The original Q consumes 2 before publishing 1.
        auto line = Response(r,job.progress.row,job.progress.query);
        FlushLine(line);
        *reinterpret_cast<__gm__ volatile uint64_t*>(line) = 2;
        FlushLine(line);
    }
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
    static_assert(nJobs <= 32, "one bit per assigned private Q");
    uint32_t active = UINT32_MAX >> (32 - nJobs);
    uint32_t prefetch = 0, idlePasses = 0, nextPrefetch = 0;
    while (active || prefetch) {
        bool progress = false;
        for (uint32_t scan=active; scan; scan &= scan-1) {
            const uint32_t i = __builtin_ctz(scan), bit = 1U << i;
            auto& job = jobs[i];
            auto& s = job.progress;
            if (s.phase == joint_tail::Phase::Preparing) {
                auto ticket = Request(r,s.row,s.query);
                if (!Flag(ticket)) continue;
                if (!ticket[2] && ticket[9]) {
                    // No private WQE was prepared. The original Q later checks its
                    // own SQ and records its empty status in parallel with the other Qs.
                    active &= ~bit;
                    if (s.query == 1) {
                        s.phase = joint_tail::Phase::Prepared;
                        job.generation = ticket[8];
                        prefetch |= bit;
                    }
                    progress = true;
                    continue;
                }
                Start(job,r,ctx,timed);
            }
            auto seen = s.seen;
            joint_tail::PollOne(s,job.port);
            progress |= s.seen != seen;
            if (joint_tail::PostOne(s,job.port) &&
                job.port.Producer() != s.sqHead+s.ends[s.issued-1]) {
                s.error = job.port.Invalid();
                s.stop = true;
            }
            if (joint_tail::Settled(s)) {
                active &= ~bit;
                if (s.query != 1) Finish(job,r,physicalCore);
                else prefetch |= bit;
                progress = true;
            }
        }
        uint32_t inspect = prefetch;
        if (active && !progress) {
            // A new prefetch completion can appear while every private CQ is
            // still empty. Probe one pending row fairly every fourth idle pass.
            if (!prefetch || (++idlePasses & 3U)) continue;
            uint32_t fromNext = prefetch & (UINT32_MAX << nextPrefetch);
            uint32_t i = __builtin_ctz(fromNext ? fromNext : prefetch);
            inspect = 1U << i;
            nextPrefetch = (i+1) % nJobs;
        } else idlePasses = 0;

        // Probe each eligible row before allowing a blocking drain. With no
        // private GETs in this call all 32 real prefetch CQs still have an owner.
        uint32_t readyIndex = 0;
        for (uint32_t scan=inspect; scan; scan &= scan-1) {
            const uint32_t i = __builtin_ctz(scan), bit = 1U << i;
            auto& job = jobs[i];
            auto& s = job.progress;
            if (!job.indexReady) {
                auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags)
                           + terminal_runtime::RowFlagOffset(s.row);
                bool ready = true;
                for (uint32_t q=0; q<kQueries && ready; ++q)
                    ready = LoadScheduleWord(flags+(12+q)*32+30) == job.generation;
                if (!ready) continue; // drain writes back a cache line shared with Index
                job.indexReady = true;
            }
            s.checkedPrefetch = false;
            joint_tail::EarlyOwnPrefetch(ctx,s);
            if (s.prefetched) {
                FinishPrefetch(job,r,physicalCore);
                prefetch &= ~bit;
            } else readyIndex |= bit;
        }
        if (!active && readyIndex) {
            // The underlying drain enforces KVAF's timeout and error handling.
            const uint32_t i = __builtin_ctz(readyIndex);
            auto& job = jobs[i];
            rotating::CompleteTerminalPrefetch(ctx,job.progress.row);
            FinishPrefetch(job,r,physicalCore);
            prefetch &= ~(1U << i);
        }
    }
}
__aicore__ inline void LoadSettled(__gm__ Binding* r, uint32_t row, uint32_t q,
                                  const RowState& state, joint_tail::Saved& s) {
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto p = joint_tail::Bind(r,ctx,row,q);
    auto line = Response(r,row,q);
    const bool empty = state.safe && !state.own;
    if (!empty) Await(r,row,q);
    else if (q == 1) {
        do { FlushLine(line); } while (*reinterpret_cast<__gm__ volatile uint64_t*>(line) != 2);
    }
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
    if (empty) {
        // This queue is exclusively ours: the pinned Post owner only reads its
        // preparation ticket. No SQ doorbell or private CQ read is issued here.
        if (!p.Key() || p.queue->poisoned || p.Depth()<2 ||
                p.Producer()!=state.head || p.post->pending) {
            s.stop = true;
            s.error = p.queue->last_error ? p.queue->last_error : p.Invalid();
            s.issued = p.post->pending;
        } else {
            p.post->head = state.head;
            p.post->count = 0;
            p.post->error = 0;
        }
        for (uint32_t i=1; i<=12; ++i) line[i]=0;
        line[1] = s.error;
        line[10] = s.generation;
        auto control = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
        line[11] = control[1] ? GetSystemCycle() : 0;
        line[12] = s.issued;
        line[0] = 1;
        FlushLine(line);
        return;
    }
    s.issued = uint32_t(line[12]+line[9]);
    s.success = uint32_t(line[7]);
    s.seen = uint32_t(line[9]);
    s.error = line[10]==s.generation ? line[1] : p.Invalid();
    s.stop = s.error != 0;
}
} // namespace fixed_post
