#pragma once

// Same owner, status and consumer doorbell protocol as KVAF WaitForCompletion.
// Probe once so an outstanding CQ cannot prevent consumption of new FIFO work.
__aicore__ inline bool ProbeFetchCq(const __gm__ KvafBatchGetDirectUrmaEntity* entity,
    __gm__ KvafBatchGetQueueState* queue, uint32_t& error) {
    using namespace kvaf_device;
    const uint64_t cursor = queue->cq_consumer_index;
    auto address = reinterpret_cast<__gm__ uint8_t*>(entity->cq_va) +
        cursor % entity->cq_depth * entity->cqe_size;
    CleanCacheLines(address, kCqeProbeBytes);
    const auto word = *reinterpret_cast<volatile __gm__ uint32_t*>(address);
    if (((word >> 2U) & 1U) == ((cursor / entity->cq_depth) & 1U)) return false;
    queue->cq_consumer_index = cursor + 1;
    st_dev(uint32_t(cursor + 1) & kCqConsumerMask, reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), 0);
    if (word >> 16U) error = kCqError;
    return true;
}

struct FetchTimeline {
    __gm__ uint64_t* entries;
    uint32_t count = 0;
    uint64_t phase = 0, start = 0;

    __aicore__ void Enter(uint64_t next) {
        if (!entries || phase == next) return;
        const uint64_t now = AscendC::GetSystemCycle();
        if (phase && count < lifetchv2::kFetchTraceCapacity) {
            auto item = entries + count++ * 4;
            item[0] = phase;
            item[1] = start;
            item[2] = now;
        }
        phase = next;
        start = now;
    }
};

constexpr uint32_t kMaxFetchPipelineDepth = 8;

struct FetchSchedule {
    kvaf_batch_get::Group groups[kMaxFetchPipelineDepth]{};
    uint32_t depth, budget, jettys;
    uint32_t cursor = 0, end = 0, pending = 0, oldest = 0, nextJetty = 0;

    __aicore__ kvaf_batch_get::Group Next(uint32_t capacity) const {
        const uint32_t slot = (oldest + pending) % depth;
        const uint32_t share = budget ? budget / depth + (slot >= depth - budget % depth) : capacity;
        return {cursor, Shorter(end - cursor, Shorter(share, capacity)), nextJetty};
    }

    __aicore__ bool Fits(const kvaf_batch_get::Group& next,
        const __gm__ KvafBatchGetDirectUrmaEntity* entities) const {
        for (uint32_t jetty = 0; jetty < jettys; ++jetty) {
            uint32_t wqes = kvaf_batch_get::AssignedRequests(next, jetty, jettys);
            uint32_t checkpoints = wqes != 0;
            for (uint32_t i = 0; i < pending; ++i) {
                const uint32_t live = kvaf_batch_get::AssignedRequests(groups[(oldest + i) % depth], jetty, jettys);
                wqes += live;
                checkpoints += live != 0;
            }
            if (wqes >= entities[jetty].sq_depth || checkpoints > entities[jetty].cq_depth) return false;
        }
        return true;
    }

    __aicore__ void Posted(const kvaf_batch_get::Group& group) {
        groups[(oldest + pending) % depth] = group;
        ++pending;
        cursor += group.count;
        nextJetty = (nextJetty + kvaf_batch_get::PostCount(group.count)) % jettys;
    }

    __aicore__ void Completed() {
        oldest = (oldest + 1) % depth;
        --pending;
    }
};

template <bool Hybrid>
__aicore__ inline void RunFetch(const __gm__ lifetchv2::ScoreBindings* args,
    const __gm__ lifetchv2::FetchBindings* fetch, uint32_t workers, uint32_t core,
    const __gm__ lifetchv2::HybridBindings* hybrid = nullptr, uint32_t tickets = 0, uint32_t batch = 0) {
    using namespace AscendC;
    using namespace lifetchv2;
    using namespace kvaf_device;
    const uint32_t jettys = fetch->jettysPerCore;
    auto entities = reinterpret_cast<const __gm__ KvafBatchGetDirectUrmaEntity*>(fetch->entities) + core * jettys;
    auto queues = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(fetch->queues) + core * jettys;
    const uint32_t queueBytes = jettys * sizeof(KvafBatchGetQueueState);
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queues), queueBytes);
    uint32_t error = 0;
    for (uint32_t jetty = 0; jetty < jettys; ++jetty) {
        auto entity = entities + jetty;
        auto queue = queues + jetty;
        if (entity->magic != kEntityMagic || entity->version != kEntityVersion ||
            entity->local_hbm_address != fetch->output || !entity->registered_base ||
            entity->sq_depth != kSqDepthWqebbs || entity->wqe_size != kWqeBytes ||
            !entity->cq_depth || entity->cqe_size < kCqeProbeBytes ||
            !entity->sq_va || !entity->sq_db_va || !entity->cq_va || !entity->cq_db_va) {
            error = kInvalidEntity;
        } else if (queue->initialized && (queue->magic != kQueueMagic || queue->poisoned)) {
            error = kInvalidQueue;
        } else if (!queue->initialized) {
            queue->magic = kQueueMagic;
            queue->initialized = 1;
            queue->sq_producer_index = 0;
            queue->cq_consumer_index = 0;
            queue->completed_batch_count = 0;
            queue->last_error = 0;
            queue->poisoned = 0;
        }
    }
    ConfigureUbToGmCopy();

    const uint32_t base = core * fetch->laneStride;
    auto remote = reinterpret_cast<const __gm__ uint64_t*>(fetch->remote) + base;
    auto slots = reinterpret_cast<const __gm__ int32_t*>(fetch->slots) + base;
    auto indices = reinterpret_cast<const __gm__ int32_t*>(fetch->indices) + base;
    auto offsets = reinterpret_cast<const __gm__ int32_t*>(fetch->offsets) + base;
    auto fifo = reinterpret_cast<__gm__ uint32_t*>(fetch->fifo);
    auto trace = args->postTrace ? reinterpret_cast<__gm__ uint64_t*>(fetch->trace) +
        core * kFetchTraceCapacity * 4 : nullptr;
    FetchTimeline timeline{trace};
    const uint32_t budget = kvaf_batch_get::CoreBudget(fetch->inflightTotal, workers, core);
    // Older bindings leave the final word zero.
    const uint32_t configuredDepth = fetch->pipelineConfig & 0xffU;
    const uint32_t depth = configuredDepth ? configuredDepth : 2;
    const uint32_t submitGap = fetch->pipelineConfig >> 8;
    uint64_t nextSubmit = 0;
    if (depth > kMaxFetchPipelineDepth || (budget && budget < depth)) error = kInvalidEntity;
    uint32_t perJetty = UINT32_MAX;
    for (uint32_t j = 0; !error && j < jettys; ++j) {
        const uint32_t perGroup = (entities[j].sq_depth - 1) / depth;
        constexpr uint32_t post = kvaf_batch_get::kWqesPerPost;
        perJetty = Shorter(perJetty, perGroup / post * post);
    }
    const uint32_t capacity = perJetty ? perJetty * jettys : 1;
    FetchSchedule flow{{}, depth, budget, jettys};
    uint32_t ticket = 0, completedJettys = 0, cqPolls = 0;
    uint64_t usedJettys = 0, unused = 0, lastWqe = 0;
    HybridFifo split{};
    bool eof = false;
    while (!error && (!eof || flow.cursor < flow.end || flow.pending)) {
        const bool poll = Hybrid ? split.Advance(flow.cursor, flow.end, core) : flow.pending < flow.depth;
        if (!eof && poll) {
            if (!flow.pending && (!submitGap || flow.cursor == flow.end)) timeline.Enter(FifoWait);
            GlobalTensor<uint32_t> entry;
            entry.SetGlobalBuffer(fifo + ticket * kPostWords);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(entry[0]);
            const uint32_t value = entry.GetValue(0);
            if (value) {
                eof = (value >> 31) != 0;
#if defined(LIFETCH_V2_MIX_CCU)
                if constexpr (Hybrid) {
                    const auto action = split.Accept(ticket, tickets, batch, fetch->laneStride * 4,
                        value, core, flow.end);
                    if (action == HybridFifo::Invalid) {
                        error = kInvalidEntity;
                        break;
                    }
                    const uint32_t group = ticket++ / 4;
                    if (action == HybridFifo::Release && group % 4 == core) {
                        // The owner reads all four FIFO lanes. Its peers need
                        // neither a barrier nor a completion signal from it.
                        auto a = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(hybrid->mixArgs);
                        auto ready = reinterpret_cast<__gm__ uint64_t*>(hybrid->ready);
                        timeline.Enter(PackCcu);
                        Simt::VF_CALL<HybridPack>(Simt::Dim3{256,1,1}, a + group, ready + group * 32,
                                                  fetch, split.first, split.total - split.first);
                        if (trace) {
                            PipeBarrier<PIPE_ALL>();
                            timeline.Enter(0);
                        }
                    }
                    if (action != HybridFifo::Direct) continue;
                } else
#endif
                {
                    const uint32_t total = (value & ~(1U << 31)) - 1;
                    flow.end = total / workers + (core < total % workers);
                    ++ticket;
                }
                // Coalesce already-published tickets before launching a group.
                if (!eof && flow.end - flow.cursor < kvaf_batch_get::kWqesPerPost) continue;
            }
        }
        const bool canSubmit = flow.cursor < flow.end && flow.pending < flow.depth;
        const bool pacing = canSubmit && submitGap && nextSubmit && GetSystemCycle() < nextSubmit;
        if (pacing) timeline.Enter(SubmitGap);
        if (canSubmit && !pacing) {
            const auto group = flow.Next(capacity);
            if (flow.Fits(group, entities)) {
                timeline.Enter(SubmitReads);
                PostDirectRequests(indices, slots, offsets, remote, group.begin, group.count,
                    group.first_jetty, args->tokenBytes, jettys, entities, queues, 0, &unused, &lastWqe);
                if (submitGap) nextSubmit = GetSystemCycle() + submitGap;
                const uint32_t used = Shorter(kvaf_batch_get::PostCount(group.count), jettys);
                for (uint32_t j = 0; j < used; ++j) usedJettys |= 1ULL << ((group.first_jetty + j) % jettys);
                flow.Posted(group);
                continue;
            }
            if (!flow.pending) error = kQueueFull;
        }
        if (!error && flow.pending) {
            if (!pacing) timeline.Enter(WaitCq);
            const auto& group = flow.groups[flow.oldest];
            const uint32_t used = Shorter(kvaf_batch_get::PostCount(group.count), jettys);
            const uint32_t jetty = (group.first_jetty + completedJettys) % jettys;
            if (ProbeFetchCq(entities + jetty, queues + jetty, error)) {
                cqPolls = 0;
                if (++completedJettys == used) {
                    flow.Completed();
                    completedJettys = 0;
                }
            } else if (++cqPolls == kMaxCqPolls) {
                error = kCqTimeout;
            }
        }
    }
#if defined(LIFETCH_V2_MIX_CCU)
    if constexpr (Hybrid) {
        if (error) {
            // Never strand already-forked CCU missions on an AIV failure.
            auto a = reinterpret_cast<const __gm__ kvaf::ccu::CcuResolveArgs*>(hybrid->mixArgs);
            auto ready = reinterpret_cast<__gm__ uint64_t*>(hybrid->ready);
            for (uint32_t i = split.published; i < batch / 4; ++i) {
                if (i % 4 == core)
                    Simt::VF_CALL<HybridPack>(Simt::Dim3{256,1,1}, a + i, ready + i * 32, fetch, 0U, UINT32_MAX);
            }
        }
        PipeBarrier<PIPE_ALL>();
    }
#endif
    timeline.Enter(0);
    if (trace && timeline.count) CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace), timeline.count * 32);
    for (uint32_t j = 0; j < jettys; ++j) {
        if (error && flow.pending) queues[j].poisoned = 1;
        if (!error && (usedJettys & (1ULL << j))) ++queues[j].completed_batch_count;
        queues[j].last_error = error;
    }
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queues), queueBytes);
    if (trace) {
        auto completion = reinterpret_cast<__gm__ uint32_t*>(fetch->completion) + core * kPostWords;
        PublishPost(completion, Completed, error, flow.cursor - split.skipped, timeline.count);
    } else if (error) {
        // Failing the device task prevents downstream kernels from using the outputs.
        trap();
    }
}
