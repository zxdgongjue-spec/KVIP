// SPDX-License-Identifier: Apache-2.0
#pragma once

// Compare the two implementations on identical device addresses. The host
// shims broadcast from lanes 0..31. Both warps read the same immutable rows
// and vote on the same predicates, so they can share this 64-lane barrier.
inline void CheckPublishCase(std::initializer_list<uint32_t> counts, uint32_t corruptWord, uint64_t start) {
    using namespace lifetchv2;
    const uint32_t rows = counts.size();
    std::vector<uint32_t> state(rows * kStateWords);
    uint32_t total = 0, row = 0;
    for (const auto n : counts) {
        auto entry = state.data() + row++ * kStateWords + kGatherPrefixLine * kPostWords;
        entry[ExportFirst] = total;
        entry[ExportCount] = n;
        entry[ExportState] = ExportReady;
        total += n;
    }
    auto last = state.data() + (rows - 1) * kStateWords + kGatherPrefixLine * kPostWords;
    if (corruptWord == ExportFirst) ++last[ExportFirst];
    if (corruptWord == ExportCount) last[ExportCount] = kFetchRequestsPerRow + 1;
    if (corruptWord == ExportState) last[ExportState] = ExportFailed;

    constexpr uint32_t workers = 6;
    const auto gate = lifetch_stripe::Make(workers, rows * kFetchRequestsPerRow).Body(workers);
    std::vector<uint64_t> desc(gate + 8);
    std::array<uint64_t, 16> status{}, ready{};
    uint32_t count = 0;
    kvaf::ccu::CcuResolveArgs a{};
    a.worker_count = workers;
    a.pipeline_prime_waves = 1;
    a.miss_count = uintptr_t(&count);
    a.desc_hbm_base = uintptr_t(desc.data());
    a.desc_hbm_bytes = gate * sizeof(uint64_t);
    a.status_hbm = uintptr_t(status.data());
    auto run = [&](bool fast) {
        std::fill(desc.begin(), desc.end(), UINT64_MAX);
        desc[gate] = 0;
        status.fill(0);
        status[1] = 21;
        ready.fill(0);
        count = UINT32_MAX;
        LaneBarrier rendezvous(64);
        std::array<std::thread, 64> threads;
        uint32_t inputs[64]{};
        for (unsigned i = 0; i < threads.size(); ++i) {
            threads[i] = std::thread([&, i] {
                AscendC::Simt::lane = i;
                barrier = &rendezvous;
                warpInputs = inputs;
                post_ccu::Publish(&a, state.data(), rows, ready.data(), start, fast);
            });
        }
        for (auto& thread : threads) thread.join();
        if (start) {
            assert(!ready[0] && !desc[gate] && ready[1] == start);
            AscendC::Simt::VF_CALL<post_ccu::StampAndRelease>(
                AscendC::Simt::Dim3{32, 1, 1}, &a, ready.data(), start + 5);
        }
        assert(ready[0] == 1 && desc[gate] == 1 && status[1] == 22);
        assert(status[2] == (corruptWord ? 7U : 0U));
        assert(count == (corruptWord ? UINT32_MAX : total));
        if (corruptWord) {
            for (unsigned w = 0; w < workers; ++w)
                for (unsigned i = 0; i < 8; ++i) assert(!desc[w * 144 + i]);
        }
    };
    run(false);
    const auto expected = desc;
    const auto expectedReady = ready, expectedStatus = status;
    run(true);
    assert(desc == expected && ready == expectedReady && status == expectedStatus);
}

inline void CheckFastPublish() {
    using namespace lifetchv2;
    static_assert(kExportFastPublish == uint64_t{1} << 61);
    for (uint32_t n = 0; n <= kFetchRequestsPerRow; ++n) {
        uint32_t covered = 0;
        for (uint32_t q = 0; q < 4; ++q) {
            uint32_t begin = UINT32_MAX, count = UINT32_MAX;
            post_ccu::InstallSlice(q, n, begin, count);
            assert(begin == covered && count <= (n + 2) / 3);
            if (q == 1) assert(count == 0);
            covered += count;
        }
        assert(covered == n);
    }
    CheckPublishCase({0}, 0, 0);
    CheckPublishCase({1, 2}, 0, 100);
    CheckPublishCase({15, 16, 207}, 0, 0);
    CheckPublishCase({240, 224, 0, 239}, 0, 100);
    CheckPublishCase({8192, 8192, 8192, 8192}, 0, 0);
    for (auto word : {ExportFirst, ExportCount, ExportState})
        CheckPublishCase({17, 0, 1, 64}, word, word == ExportState ? 0 : 100);
}
