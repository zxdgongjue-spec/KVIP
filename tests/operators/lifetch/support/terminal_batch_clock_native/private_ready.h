// SPDX-License-Identifier: Apache-2.0
// Observe reads already made by the real exclusive CQ consumer. Sample a cycle
// before a read so a rejected owner bit certifies absence at or after that clock.
struct TimedPrivateRead {
    CqAccess access;
    uint32_t phase;
    uint64_t misses, firstMissLowerBound, lastSampledMissLowerBound;
    __aicore__ inline uint32_t Read(uint32_t slot) {
        const bool sample = (misses % 32) == 0;
        const uint64_t begin = sample ? GetSystemCycle() : 0;
        const uint32_t word = access.Read(slot);
        if (((word >> 2) & 1U) == phase) {
            if (sample) {
                if (!misses) firstMissLowerBound = begin;
                lastSampledMissLowerBound = begin;
            }
            ++misses;
        }
        return word;
    }
    __aicore__ inline void Commit(uint64_t cursor) { access.Commit(cursor); }
};

__aicore__ inline CqDrainResult DrainPrivateFirst(
    __gm__ const KvafBatchGetDirectUrmaEntity* entity,
    __gm__ KvafBatchGetQueueState* queue, uint32_t pending, __gm__ uint64_t* observed) {
    if (!pending) return {0,0,0};
    if (pending != 1 || entity->cq_depth < 2) return {kvaf_device::kInvalidArgs,0,0};
    const uint64_t consumer = queue->cq_consumer_index;
    TimedPrivateRead access{
        {reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
         reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue},
        uint32_t((consumer / entity->cq_depth) & 1U), 0, 0, 0};
    auto result = DrainCq(access,consumer,entity->cq_depth,pending,
        kvaf_device::kMaxCqPolls*kFusedCqPollMultiplier,kvaf_device::kInvalidArgs,
        kvaf_device::kCqError,kvaf_device::kCqTimeout,observed);
    const uint64_t clockBegin=GetSystemCycle();
    __asm__ __volatile__("" ::: "memory");
    const uint64_t clockEnd=GetSystemCycle();
    observed[8] = clockEnd-clockBegin;
    observed[4] = access.misses;
    observed[5] = access.firstMissLowerBound;
    observed[6] = access.lastSampledMissLowerBound;
    observed[7] = result.polls;
    queue->completed_batch_count += result.completed;
    return result;
}
