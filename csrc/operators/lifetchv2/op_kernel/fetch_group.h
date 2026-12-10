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

__aicore__ inline void RunFetch(const __gm__ lifetchv2::ScoreBindings* args,
    const __gm__ lifetchv2::FetchBindings* fetch, uint32_t workers, uint32_t core) {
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
    kvaf_batch_get::Schedule flow{{}, 0, 0, budget, jettys, 0, 0, 0};
    const uint32_t capacity = kvaf_batch_get::QueueGroupCapacity(jettys, entities);
    uint32_t ticket = 0, completedJettys = 0, cqPolls = 0;
    uint64_t usedJettys = 0, unused = 0, lastWqe = 0;
    bool eof = false;
    while (!error && (!eof || flow.cursor < flow.end || flow.pending)) {
        if (!eof && flow.pending < 2) {
            if (!flow.pending) timeline.Enter(FifoWait);
            GlobalTensor<uint32_t> entry;
            entry.SetGlobalBuffer(fifo + ticket * kPostWords);
            DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(entry[0]);
            const uint32_t value = entry.GetValue(0);
            if (value) {
                eof = (value >> 31) != 0;
                const uint32_t total = (value & ~(1U << 31)) - 1;
                flow.end = total / workers + (core < total % workers);
                ++ticket;
                // Coalesce already-published tickets before launching a group.
                if (!eof && flow.end - flow.cursor < kvaf_batch_get::kWqesPerPost) continue;
            }
        }
        if (flow.CanPost()) {
            auto group = flow.Next();
            if (!budget && group.count > capacity) group.count = capacity;
            const auto outstanding = flow.pending ? &flow.groups[flow.oldest] : nullptr;
            if (kvaf_batch_get::FitsQueues(group, outstanding, jettys, entities)) {
                timeline.Enter(SubmitReads);
                PostDirectRequests(indices, slots, offsets, remote, group.begin, group.count,
                    group.first_jetty, args->tokenBytes, jettys, entities, queues, 0, &unused, &lastWqe);
                const uint32_t used = Shorter(kvaf_batch_get::PostCount(group.count), jettys);
                for (uint32_t j = 0; j < used; ++j) usedJettys |= 1ULL << ((group.first_jetty + j) % jettys);
                flow.Posted(group);
                continue;
            }
            if (!flow.pending) error = kQueueFull;
        }
        if (!error && flow.pending) {
            timeline.Enter(WaitCq);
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
    timeline.Enter(0);
    if (trace && timeline.count) CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace), timeline.count * 32);
    for (uint32_t j = 0; j < jettys; ++j) {
        if (error && flow.pending) queues[j].poisoned = 1;
        if (!error && (usedJettys & (1ULL << j))) ++queues[j].completed_batch_count;
        queues[j].last_error = error;
    }
    CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queues), queueBytes);
    auto completion = reinterpret_cast<__gm__ uint32_t*>(fetch->completion) + core * kPostWords;
    PublishPost(completion, Completed, error, flow.cursor, timeline.count);
}
