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
#if KVIP_FIXED_READY_PAIR || KVIP_FIXED_PRIVATE_TOKEN_CAP || KVIP_FIXED_PRIVATE_PIPE
    // A ready ticket publishes both of its 64-byte device-cache lines.
    // Load the upper generation/error fields from this invocation as well.
    if (*reinterpret_cast<__gm__ volatile uint64_t*>(line) != 1) return false;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line+8), sizeof(*line));
    return true;
#else
    return *reinterpret_cast<__gm__ volatile uint64_t*>(line) == 1;
#endif
}
__aicore__ inline void Release(__gm__ uint64_t* line) {
    // Complete payload writeback before publishing the flag. Exactly one writer per line.
    FlushLine(line);
    *reinterpret_cast<__gm__ volatile uint64_t*>(line) = 1;
    FlushLine(line);
}

#if KVIP_FIXED_ROW_PREFETCH
// One writer per row. Words 0..3 describe the timed diagnostic, word 4 is
// the release/acquire signal even when clocks are disabled.
constexpr uint32_t kRowCompletionBase = 1 + 2*kQueries*kRows;
__aicore__ inline uint32_t PrefetchCore(uint32_t team, uint32_t side) {
    constexpr uint32_t postTeams = kAgents/4;
    return team < postTeams ? 4*(team+postTeams) + 2 + side : 4*team + side;
}
__aicore__ inline __gm__ uint64_t* PrefetchCompletion(__gm__ Binding* r, uint32_t row) {
    return reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]) + kLineWords*(kRowCompletionBase+row);
}
__aicore__ inline void DrainIndexedRow(__gm__ Binding* r, __gm__ rotating::Context* ctx,
                                       uint32_t row, uint32_t generation, uint32_t physicalCore) {
    auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags) + terminal_runtime::RowFlagOffset(row);
    // CompletePrefetch writes row metadata. Each Index slice must have published
    // its same-generation completion before that shared row cache line is writable.
    for (uint32_t q=0; q<kQueries; ++q) {
        while (LoadScheduleWord(flags + (12+q)*32+30) != generation) {}
    }
    auto line = PrefetchCompletion(r,row);
    FlushLine(line);
    auto base = reinterpret_cast<__gm__ uint64_t*>(r->reserved[7]);
    FlushLine(base);
    const bool timed = base[1] != 0;
    const uint64_t start = timed ? GetSystemCycle() : 0;
    rotating::CompleteTerminalPrefetch(ctx,row);
    if (timed) {
        line[3] = GetSystemCycle();
        line[2] = start;
        line[1] = physicalCore+1;
        line[0] = generation;
    }
    line[4] = generation;
    FlushLine(line);
}
__aicore__ inline void AwaitRowPrefetch(__gm__ Binding* r, uint32_t row, uint32_t generation) {
    auto line = PrefetchCompletion(r,row);
    do { FlushLine(line); } while (reinterpret_cast<__gm__ volatile uint64_t*>(line)[4] != generation);
}
#endif

__simt_vf__ __aicore__ LAUNCH_BOUND(128) inline void ClearFlags(__gm__ uint64_t* base, __gm__ uint32_t* flags) {
    uint32_t i = threadIdx.x;
    auto request = base + kLineWords * (1 + 2 * i);
#if KVIP_FIXED_ROW_PREFETCH
    if (i < kRows) {
        auto completion = base + kLineWords*(kRowCompletionBase+i);
        asc_stcg(completion+4, uint64_t(0));
        if (asc_ldcg(base+1)) asc_stcg(completion, uint64_t(0));
    }
#endif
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
__aicore__ inline void Publish(__gm__ Binding* r, uint32_t row, uint32_t q, const RowState& state
#if KVIP_FIXED_READY_PAIR
                               , bool emptyPairLeader = false
#endif
                               ) {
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
#if KVIP_FIXED_READY_PAIR
    // The same Q0 that publishes this prepared ticket later publishes the choice.
    // Borrowed Index consumes only the low 32-bit TopK error.
    line[14] = uint64_t(state.topError) | (uint64_t(emptyPairLeader ? 3U : 0U) << 32);
#else
    line[14] = state.topError;
#endif
    line[15] = state.slotBase;
    Release(line);
}
__aicore__ inline void AwaitReady(__gm__ Binding* r, uint32_t row, uint32_t q) {
    while (!Flag(Request(r,row,q))) {}
}
__aicore__ inline void Await(__gm__ Binding* r, uint32_t row, uint32_t q) {
    while (!Flag(Response(r,row,q))) {}
}

#if KVIP_FIXED_READY_PAIR
// Once observed, each prerequisite remains true until all four Qs retire this row.
// A clean empty Q writes its own private status only when retiring; awaiting a
// response for it here would create a circular dependency. Unsafe Qs (even
// empty ones) follow the Post owner's error path and must publish a response.
struct RowPrerequisites {
    uint32_t tickets = 15;
    uint32_t transport = 0;
    bool prefetch = false;
};
__aicore__ inline bool RetirementReady(__gm__ Binding* r, uint32_t row, uint32_t gen,
                                       RowPrerequisites& rem) {
    for (uint32_t mask = rem.tickets; mask; mask &= mask-1) {
        const uint32_t q = __builtin_ctz(mask), bit = 1U << q;
        auto request = Request(r,row,q);
        FlushLine(request);
        auto ticket = reinterpret_cast<__gm__ volatile uint64_t*>(request);
        if (ticket[0] == 1 && ticket[8] == gen) {
            rem.tickets &= ~bit;
            if (ticket[2] || !ticket[9]) rem.transport |= bit;
        }
    }
    for (uint32_t mask = rem.transport; mask; mask &= mask-1) {
        const uint32_t q = __builtin_ctz(mask);
        auto response = Response(r,row,q);
        FlushLine(response);
        auto status = reinterpret_cast<__gm__ volatile uint64_t*>(response);
        if (status[0] == 1 && status[10] == gen) rem.transport &= ~(1U << q);
    }
    if (rem.tickets || rem.transport) return false;
    if (!rem.prefetch) {
        auto receipt = PrefetchCompletion(r,row);
        FlushLine(receipt);
        rem.prefetch = reinterpret_cast<__gm__ volatile uint64_t*>(receipt)[4] == gen;
    }
    return rem.prefetch;
}

__aicore__ inline uint32_t FirstSide(__gm__ Binding* r, const uint32_t* rows,
                                     uint32_t q, const RowState* states) {
    // Pack snapshots row->slots after all four Qs have reserved their slots.
    // Thus every team member knows the same empty-pair result without polling.
    if (states[0].total == states[0].priorSlots && states[1].total == states[1].priorSlots)
        return 0;
    auto leader = Request(r,rows[0],0);
    const uint32_t gen = states[0].generation;
    if (q) {
        // Reset cleared the current capture's ready bit. The distinguishing
        // generation alone is insufficient when a replay restores old input.
        auto ticket = reinterpret_cast<__gm__ volatile uint64_t*>(leader);
        for (;;) {
            // The choice lives in the second half of the 128-byte ticket.
            FlushLine(leader);
            if (ticket[0] != 1 || ticket[8] != gen) continue;
            const uint32_t code = uint32_t(ticket[14] >> 32);
            if (code) return code == 2 ? 1U : 0U;
        }
    }
    RowPrerequisites pending[2]{};
    uint32_t first = 0;
    while (!RetirementReady(r,rows[first],states[first].generation,pending[first])) first ^= 1;
    leader[14] = uint64_t(states[0].topError) | (uint64_t(first+1) << 32);
    FlushLine(leader);
    return first;
}
#endif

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
#if KVIP_FIXED_PRIVATE_PIPE
    uint32_t peakPending{}, issuedAtFirstCQ{};
    uint64_t secondDoorbell{};
#endif
};
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
#include "fixed_token_credit.h"
#endif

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
    uint32_t credit = 1;
#if KVIP_FIXED_PRIVATE_PIPE
    // All WQEs are already reserved in this Q's private SQ. KVAF keeps one
    // entry free in both rings. CQ depth two can safely hold just one CQE.
    clean = clean && !p.post->pending && own < p.entity->sq_depth;
    if (p.Depth() > 2) credit = 2;
#endif
    if (clean && joint_tail::Arm(s,head,p.Cursor(),count,ends,own,false,credit,p.Key())) {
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
#if KVIP_FIXED_PRIVATE_PIPE
__aicore__ inline void AdvancePrivatePipe(Job& job) {
    auto& s = job.progress;
    auto& p = job.port;
    // One doorbell per visit. Give ready sibling queues their first Post
    // before revisiting this Q and submitting its second original prefix.
    const bool prime = !s.stop && !s.error && s.issued < s.count && s.issued < s.credit;
    if (!prime) {
        const uint32_t before = s.seen;
        joint_tail::PollOne(s,p);
        if (!before && s.seen) job.issuedAtFirstCQ = s.issued;
    }
    if (!joint_tail::PostOne(s,p)) return;
    if (p.Producer() != s.sqHead+s.ends[s.issued-1]) {
        // Producer ownership is uncertain. Leave every unretired batch in
        // pending and propagate the failure to the original Q for quarantine.
        s.error = p.Invalid();
        s.stop = true;
        return;
    }
    const uint32_t pending = s.issued-s.seen;
    if (pending > job.peakPending) job.peakPending = pending;
    if (s.issued == 2 && p.timed) job.secondDoorbell = GetSystemCycle();
}
#endif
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
#if KVIP_FIXED_PRIVATE_PIPE
    line[13] = job.peakPending;
    line[14] = (uint64_t(s.credit) << 32) | job.issuedAtFirstCQ;
    line[15] = job.secondDoorbell;
#endif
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
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
    PrivateTokenCredit tokenCredit{};
#endif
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
#if KVIP_FIXED_ROW_PREFETCH
    while (active) {
#else
    uint32_t prefetch = 0, idlePasses = 0, nextPrefetch = 0;
    while (active || prefetch) {
        bool progress = false;
#endif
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
#if !KVIP_FIXED_ROW_PREFETCH
                    if (s.query == 1) {
                        s.phase = joint_tail::Phase::Prepared;
                        job.generation = ticket[8];
                        prefetch |= bit;
                    }
                    progress = true;
#endif
                    continue;
                }
                Start(job,r,ctx,timed);
            }
#if !KVIP_FIXED_ROW_PREFETCH
            auto seen = s.seen;
#endif
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
            tokenCredit.Advance(s,job.port,bit);
#elif KVIP_FIXED_PRIVATE_PIPE
            AdvancePrivatePipe(job);
#else
            joint_tail::PollOne(s,job.port);
#if !KVIP_FIXED_ROW_PREFETCH
            progress |= s.seen != seen;
#endif
            if (joint_tail::PostOne(s,job.port) &&
                job.port.Producer() != s.sqHead+s.ends[s.issued-1]) {
                s.error = job.port.Invalid();
                s.stop = true;
            }
#endif
            if (joint_tail::Settled(s)) {
                active &= ~bit;
#if KVIP_FIXED_ROW_PREFETCH
                Finish(job,r,physicalCore);
#else
                if (s.query != 1) Finish(job,r,physicalCore);
                else prefetch |= bit;
                progress = true;
#endif
            }
        }
#if !KVIP_FIXED_ROW_PREFETCH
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
#endif
    }
#if KVIP_FIXED_PRIVATE_TOKEN_CAP
    tokenCredit.Publish(r,agent);
#endif
}
__aicore__ inline void LoadSettled(__gm__ Binding* r, uint32_t row, uint32_t q,
                                  const RowState& state, joint_tail::Saved& s) {
    auto a = reinterpret_cast<__gm__ pipeline_ab::Args*>(r->pipeline);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(a->context);
    auto p = joint_tail::Bind(r,ctx,row,q);
    auto line = Response(r,row,q);
    const bool empty = state.safe && !state.own;
    if (!empty) Await(r,row,q);
#if KVIP_FIXED_ROW_PREFETCH
    if (q == 1) AwaitRowPrefetch(r,row,state.generation);
#else
    else if (q == 1) {
        do { FlushLine(line); } while (*reinterpret_cast<__gm__ volatile uint64_t*>(line) != 2);
    }
#endif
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
#if KVIP_FIXED_PRIVATE_PIPE
        line[13]=line[14]=line[15]=0;
#endif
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
