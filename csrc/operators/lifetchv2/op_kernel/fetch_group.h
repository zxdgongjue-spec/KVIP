#pragma once

// Included after post_group.h to share the device handoff primitives.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void CopyFetchShard(
    __gm__ uint64_t* source, __gm__ uint32_t* slots, uint32_t count,
    uint32_t offset, __gm__ uint64_t* address, __gm__ uint32_t* output,
    __gm__ uint32_t* indices, __gm__ uint32_t* offsets) {
    for (uint32_t i = AscendC::Simt::GetThreadIdx(); i < count; i += 256) {
        const uint32_t entry = offset + i;
        asc_stcg(address + entry, asc_ldcg(source + i));
        asc_stcg(output + entry, asc_ldcg(slots + i));
        asc_stcg(indices + entry, entry);
        asc_stcg(offsets + entry, 0U);
    }
    asc_threadfence();
}

__aicore__ inline void RunFetch(const __gm__ lifetchv2::ScoreBindings* args,
    const __gm__ lifetchv2::FetchBindings* fetch, const lifetchv2::RoundSchedule& schedule, uint32_t core) {
    using namespace AscendC;
    using namespace lifetchv2;
    const auto state = reinterpret_cast<__gm__ uint32_t*>(args->postState);
    for (uint32_t round = 0; round < schedule.RoundCount(); ++round) {
        const uint32_t first = schedule.FirstRow(round), n = schedule.RowCount(round);
        const uint64_t waitBegin = args->postTrace ? GetSystemCycle() : 0;
        uint32_t prefix[kMaxBatch + 1]{};
        TPipe pipe;
        TBuf<TPosition::VECCALC> buffer;
        pipe.InitBuffer(buffer, 128);
        auto control = buffer.Get<uint32_t>();
        for (uint32_t i = 0; i < n; ++i) {
            WaitPost(state + (first + i) * kStateWords, Posted, 1, control);
            prefix[i + 1] = prefix[i] + control.GetValue(4);
        }
        const uint64_t planReady = args->postTrace ? GetSystemCycle() : 0;
        const uint32_t total = prefix[n], workers = schedule.fetchAivs;
        const uint32_t begin = total * core / workers, end = total * (core + 1) / workers;
        const uint32_t base = first * kFetchRequestsPerRow;
        auto remote = reinterpret_cast<__gm__ uint64_t*>(fetch->compactRemote) + base;
        auto output = reinterpret_cast<__gm__ uint32_t*>(fetch->compactSlots) + base;
        auto indices = reinterpret_cast<__gm__ uint32_t*>(fetch->indices) + base;
        auto offsets = reinterpret_cast<__gm__ uint32_t*>(fetch->offsets) + base;
        auto source = reinterpret_cast<__gm__ uint64_t*>(fetch->plan.remoteAddresses);
        auto slots = reinterpret_cast<__gm__ uint32_t*>(fetch->plan.outputSlots);
        for (uint32_t i = 0; i < n; ++i) {
            const uint32_t lo = begin > prefix[i] ? begin : prefix[i];
            const uint32_t hi = Shorter(end, prefix[i + 1]);
            if (lo < hi) {
                const uint32_t src = (first + i) * kFetchRequestsPerRow + lo - prefix[i];
                Simt::VF_CALL<CopyFetchShard>(Simt::Dim3{256,1,1}, source + src, slots + src,
                    hi - lo, lo, remote, output, indices, offsets);
            }
        }
        PipeBarrier<PIPE_ALL>();
        pipe.Destroy();

        const uint32_t receipt = round * workers + core;
        GlobalTensor<uint32_t> count;
        count.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(fetch->counts) + receipt * kPostWords);
        count.SetValue(0, total);
        DataCacheCleanAndInvalid<uint32_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(count[0]);

        auto statuses = reinterpret_cast<__gm__ KvafBatchGetCoreStatus*>(fetch->coreStatus) + round * workers;
        uint32_t error = 0;
        if (begin != end) {
            statuses[core].profile.magic = args->postTrace ? KVAF_AIV_BATCH_GET_PROFILE_MAGIC : 0;
            const uint32_t capacity = n * kFetchRequestsPerRow;
            KvafExecuteBatchGetKernelArgs get{
                reinterpret_cast<uint64_t>(remote), reinterpret_cast<uint64_t>(remote),
                reinterpret_cast<uint64_t>(indices), reinterpret_cast<uint64_t>(offsets),
                fetch->counts + uint64_t(receipt) * kPostWords * sizeof(uint32_t),
                reinterpret_cast<uint64_t>(output), fetch->output, reinterpret_cast<uint64_t>(statuses),
                fetch->entities, fetch->queues, capacity, capacity, UINT32_MAX,
                args->tokenBytes, 1, workers, fetch->jettysPerCore, fetch->inflightTotal};
            auto queues = reinterpret_cast<__gm__ uint8_t*>(fetch->queues) +
                uint64_t(core) * fetch->jettysPerCore * sizeof(KvafBatchGetQueueState);
            const uint32_t queueBytes = fetch->jettysPerCore * sizeof(KvafBatchGetQueueState);
            // The standalone helper returns at a kernel boundary. Here the same
            // queue state survives several calls inside the mixed kernel.
            kvaf_device::CleanCacheLines(queues, queueBytes);
            kvaf_device::KvafBatchGetDevice(get, core);
            kvaf_device::CleanCacheLines(queues, queueBytes);
            const uint32_t statusBytes = args->postTrace ? sizeof(KvafBatchGetCoreStatus) : 64;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(statuses + core), statusBytes);
            error = uint32_t(statuses[core].result);
        }
        auto completion = reinterpret_cast<__gm__ uint32_t*>(fetch->completion) + receipt * kPostWords;
        if (args->postTrace) {
            GlobalTensor<uint64_t> stamps;
            stamps.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(completion));
            stamps.SetValue(2, waitBegin);
            stamps.SetValue(3, planReady);
        }
        PublishPost(completion, Completed, error, end - begin);
    }
}
