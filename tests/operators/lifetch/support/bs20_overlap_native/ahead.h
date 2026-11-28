// SPDX-License-Identifier: Apache-2.0
#pragma once
// Included inside rotating after the original terminal transport definitions.
__aicore__ inline uint64_t CompleteWithLookahead(
    const __gm__ KvafExecuteBatchGetKernelArgs* args, __gm__ FinalPost* post,
    const TerminalBatches& batches, uint64_t head) {
    auto entity = reinterpret_cast<const __gm__ KvafBatchGetDirectUrmaEntity*>(args->channel_entity);
    auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
    if (batches.count < 2 || entity->cq_depth == 2)
        return CompleteTerminalPost(args,post,batches,head);
    const bool owned = batches.count <= 4 && !queue->poisoned && entity->cq_depth > 2 &&
        batches.ends[batches.count-1] < entity->sq_depth &&
        head <= UINT64_MAX-batches.ends[batches.count-1] && queue->cq_consumer_index <= UINT64_MAX-batches.count &&
        post->pending == 1 && post->head == head && post->count == batches.ends[0] &&
        queue->sq_producer_index == head+batches.ends[0];
    // All descriptors and original signal bits are present before the first
    // doorbell. Index has now completed; expose at most one more prefix.
    uint32_t issued = 1, pending = post->pending, completed = 0;
    uint64_t error = owned ? 0 : kvaf_device::kInvalidArgs;
    while (owned && pending) {
        if (!error && issued < batches.count && pending < 2) {
            const uint32_t end = batches.ends[issued++];
            PublishTerminalPrefix(args,entity,head+end);
            post->count = end;
            ++pending;
        }
        const uint64_t before = queue->cq_consumer_index;
        auto result = DrainQueue(entity,queue,1);
        completed += result.completed;
        if (!error) error = result.error;
        if (queue->cq_consumer_index == before) break; // timeout: retain real ownership
        --pending; // includes an observed error CQE; stop issuing and drain the published suffix
    }
    post->error=uint32_t(error);
    post->pending=pending;
    if (error) { queue->last_error=error; queue->poisoned=1; }
    auto status=reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args->core_status);
    kvaf_device::WriteStatus(status,error,post->count,completed,
        queue->sq_producer_index,queue->cq_consumer_index,UINT64_MAX,0);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(status),sizeof(*status));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(post),sizeof(*post));
    return error;
}

// A previous invocation on this same lease can time out inside a ten-call
// graph. Preserve its consumer/producer and unresolved receipts. No WQE from
// the next invocation may touch the SQ even if host code cannot run yet.
__aicore__ inline uint64_t RejectTerminalPost(
    const __gm__ KvafExecuteBatchGetKernelArgs* args, __gm__ FinalPost* post) {
    auto queue=reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args->queue_state);
    auto status=reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(args->core_status);
    const uint64_t error=queue->last_error?queue->last_error:kvaf_device::kInvalidArgs;
    queue->last_error=error;queue->poisoned=1;post->error=uint32_t(error);
    kvaf_device::WriteStatus(status,error,0,0,queue->sq_producer_index,queue->cq_consumer_index,UINT64_MAX,0);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue),sizeof(*queue));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(status),sizeof(*status));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(post),sizeof(*post));
    return error;
}
