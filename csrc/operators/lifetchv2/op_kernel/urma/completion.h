#pragma once

#include "kernel_operator.h"
#include "urma_abi.h"

namespace lifetchv2 {
using namespace AscendC;

constexpr uint32_t kCqeProbeBytes = 32;
constexpr uint32_t kCqConsumerMask = 0x003fffffU;
constexpr uint32_t kMaxCqPolls = 20000;
constexpr uint32_t kInvalidArgs = 1;
constexpr uint32_t kCqTimeout = 6;
constexpr uint32_t kCqError = 7;

// Cache maintenance and completion values follow the KVAF device ABI.
__aicore__ inline void CleanCacheLines(__gm__ uint8_t* address, uint64_t bytes) {
    if (!address || !bytes) {
        return;
    }
    constexpr uint64_t line = 64;
    const uint64_t first = reinterpret_cast<uint64_t>(address) & ~(line - 1);
    const uint64_t last = (reinterpret_cast<uint64_t>(address) + bytes - 1) & ~(line - 1);
    GlobalTensor<uint8_t> data;
    data.SetGlobalBuffer(reinterpret_cast<__gm__ uint8_t*>(first));
    for (uint64_t offset = 0; offset <= last - first; offset += line) {
        DataCacheCleanAndInvalid<uint8_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(data[offset]);
    }
}

// Adapted from the LIFetch URMA completion reader. Each post AIV is the
// sole producer and consumer of its Jetty across all request rounds.
struct CqDrainResult {
    uint64_t error;
    uint32_t completed;
    uint64_t polls;
};

// Consume each CQE and reclaim the prefix even when a CQE reports an error.
// The outstanding count must fit without reclaiming space before the tail.
template<class Access>
__aicore__ inline CqDrainResult DrainCq(Access& access, uint64_t consumer,
    uint32_t depth, uint32_t pending, uint32_t maxPolls,
    uint64_t invalid, uint64_t cqError, uint64_t timeout) {
    CqDrainResult result{};
    if (!pending) {
        return result;
    }
    if (depth < 2 || pending >= depth) {
        result.error = invalid;
        return result;
    }
    const uint64_t initial = consumer;
    for (uint32_t i = 0; i < pending; ++i) {
        bool ready = false;
        for (uint32_t poll = 0; poll < maxPolls; ++poll) {
            const uint32_t word = access.Read(uint32_t(consumer % depth));
            ++result.polls;
            if (((word >> 2) & 1U) == ((consumer / depth) & 1U)) {
                continue;
            }
            ready = true;
            ++consumer;
            if (word >> 16) {
                // The upper half of the CQE carries the hardware status and substatus.
                result.error = cqError | (word & 0xffff0000U);
            } else {
                ++result.completed;
            }
            break;
        }
        if (!ready) {
            result.error = timeout;
        }
        if (result.error) {
            break;
        }
    }
    if (consumer != initial) {
        access.Commit(consumer);
    }
    return result;
}

constexpr uint32_t kFusedCqPollMultiplier = 10;

struct CqAccess {
    __gm__ uint8_t* base;
    uint32_t stride;
    __gm__ uint32_t* doorbell;
    __gm__ UrmaQueueState* queue;

    __aicore__ inline uint32_t Read(uint32_t slot) {
        auto address = base + uint64_t(slot) * stride;
        CleanCacheLines(address, kCqeProbeBytes);
        return *reinterpret_cast<__gm__ const volatile uint32_t*>(address);
    }

    __aicore__ inline void Commit(uint64_t consumer) {
        queue->cq_consumer_index = consumer;
        st_dev(uint32_t(consumer) & kCqConsumerMask, doorbell, 0);
    }
};

__aicore__ inline CqDrainResult DrainQueue(
    __gm__ const UrmaEntity* entity,
    __gm__ UrmaQueueState* queue, uint32_t pending) {
    if (!pending) {
        return {};
    }
    CqAccess access{reinterpret_cast<__gm__ uint8_t*>(entity->cq_va), entity->cqe_size,
        reinterpret_cast<__gm__ uint32_t*>(entity->cq_db_va), queue};
    auto result = DrainCq(access, queue->cq_consumer_index, entity->cq_depth, pending,
        kMaxCqPolls * kFusedCqPollMultiplier, kInvalidArgs,
        kCqError, kCqTimeout);
    queue->completed_batch_count += result.completed;
    return result;
}

}  // namespace lifetchv2
