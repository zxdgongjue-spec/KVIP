// SPDX-License-Identifier: Apache-2.0
// Read-only sample. Each writer has private diagnostic storage. The normal Q2
// consumer remains the only code which commits the row's prefetch CQ.
__aicore__ inline void SnapshotWindowQueue(__gm__ rotating::Context* ctx, uint32_t row,
                                          __gm__ uint64_t* out) {
    auto rows = reinterpret_cast<__gm__ rotating::Row*>(ctx->rows);
    const auto& args = reinterpret_cast<const __gm__ KvafExecuteBatchGetKernelArgs*>(ctx->args)[2*row];
    auto e = reinterpret_cast<const __gm__ KvafBatchGetDirectUrmaEntity*>(args.channel_entity);
    auto queue = reinterpret_cast<__gm__ KvafBatchGetQueueState*>(args.queue_state);
    auto pending = &rows[row].pending;
    const uint64_t begin = GetSystemCycle();
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(pending), sizeof(*pending));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint32_t before = *reinterpret_cast<__gm__ volatile uint32_t*>(pending);
    const uint64_t cursor = *reinterpret_cast<__gm__ volatile uint64_t*>(&queue->cq_consumer_index);
    const uint64_t depth = e->cq_depth;
    uint32_t status[4]{};
    if (before <= 4 && before < depth && depth <= UINT32_MAX && cursor <= UINT64_MAX-before) {
        CqAccess access{reinterpret_cast<__gm__ uint8_t*>(e->cq_va), e->cqe_size,
                        reinterpret_cast<__gm__ uint32_t*>(e->cq_db_va), queue};
        for (uint32_t i=0;i<before;++i) status[i]=access.Read(uint32_t((cursor+i)%depth));
    }
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(pending), sizeof(*pending));
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(queue), sizeof(*queue));
    const uint64_t afterCursor=*reinterpret_cast<__gm__ volatile uint64_t*>(&queue->cq_consumer_index);
    const uint32_t after=*reinterpret_cast<__gm__ volatile uint32_t*>(pending);
    const uint64_t error=queue->last_error, end=GetSystemCycle();
    out[0]=begin; out[1]=end; out[2]=row+1; out[3]=uint64_t(before)<<32|after;
    out[4]=cursor; out[5]=afterCursor; out[6]=depth;
    out[7]=uint64_t(status[1])<<32|status[0]; out[8]=uint64_t(status[3])<<32|status[2];
    out[9]=error;
}
