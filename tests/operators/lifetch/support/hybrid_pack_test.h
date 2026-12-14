// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "hybrid_pack.h"

inline void CheckHybridPack() {
    using namespace lifetchv2;
    constexpr uint32_t capacity = 4 * kFetchRequestsPerRow, stride = 65536, total = 4 * stride;
    constexpr uint64_t bytes = 656, guard = 0xecef13572468abdeULL;
    constexpr uint64_t canonical = 0x500000000ULL, registered = 0x200000000ULL, output = 0x800000000ULL;
    constexpr uint32_t sub = ((capacity - 1) / 448) * 136, words = 7 * 144 + 8 + 7 * (sub + 144);
    std::vector<uint64_t> memory(words + 40, guard), remote(total);
    std::vector<uint32_t> slots(total);
    auto desc = memory.data() + 16;
    auto pos = [](unsigned ordinal) { return (ordinal % 4) * stride + ordinal / 4; };
    for (unsigned i = 0; i < total; ++i) {
        remote[pos(i)] = canonical + i * bytes;
        slots[pos(i)] = total - 1 - i;
    }
    alignas(128) std::array<uint64_t, 32> ready{};
    alignas(128) std::array<uint64_t, 16> status{};
    uint32_t misses{};
    FetchBindings fetch{};
    fetch.remote = uintptr_t(remote.data());
    fetch.slots = uintptr_t(slots.data());
    fetch.laneStride = stride;
    fetch.output = output;
    kvaf::ccu::CcuResolveArgs a{};
    a.desc_hbm_base = uintptr_t(desc);
    a.desc_hbm_bytes = words * sizeof(uint64_t);
    a.status_hbm = uintptr_t(status.data());
    a.sequence = 0x504f535400000731ULL;
    a.request_capacity = capacity;
    a.token_bytes = bytes;
    a.tokens_per_block = 128;
    a.worker_count = 7;
    a.wave_reads = 64;
    a.pipeline_prime_waves = 1;
    a.miss_count = uintptr_t(&misses);
    a.output_base = output;
    a.output_rows = total;
    a.output_bytes = total * bytes;
    a.remote_region_base = canonical;
    a.registered_remote_base = registered;
    a.registered_remote_bytes = a.remote_region_length = total * bytes;
    ready.fill(guard);
    ready[16] = (uint64_t{1} << 32) + 5;
    status.fill(guard);
    status[1] = (uint64_t{1} << 32) + 9;

    // Reuse one VF's 256 host threads for all replays. Its two device
    // barriers are mandatory: no success may race a late invalid address.
    LaneBarrier sync(256), step(257);
    uint32_t first = 0, count = 0;
    bool stop = false;
    std::array<std::thread, 256> lanes;
    for (unsigned tid = 0; tid < lanes.size(); ++tid) {
        lanes[tid] = std::thread([&, tid] {
            AscendC::Simt::lane = tid;
            barrier = &sync;
            for (;;) {
                step.wait();
                if (stop) break;
                HybridPack(&a, ready.data(), &fetch, first, count);
                step.wait();
            }
        });
    }
    auto run = [&](uint32_t start, uint32_t requests, bool failed = false) {
        first = start;
        count = requests;
        // Same reset as the graph. Retain the prior descriptor image.
        std::fill_n(ready.begin(), 8, 0);
        std::fill_n(desc + words, 8, 0);
        misses = UINT32_MAX;
        const uint64_t prior = ready[16], seq = status[1];
        step.wait();
        step.wait();
        const auto issued = failed ? 0U : count;
        assert(ready[0] == 1 && !ready[1] && ready[2] == unsigned(failed));
        assert(ready[3] == first && ready[4] == issued && ready[16] == prior + issued);
        for (unsigned i = 8; i < ready.size(); ++i) assert(i == 16 || ready[i] == guard);
        assert(misses == issued && desc[words] == (failed ? 3 : 1));
        for (unsigned i = 0; i < 16; ++i)
            assert(memory[i] == guard && desc[words + 8 + i] == guard);
        assert(desc[7 * 144] == (failed ? 2 : 1) && desc[7 * 144 + 1] == (failed ? 0 : 0x731));
        assert(status[0] == kvaf::ccu::kCcuResolveStatusMagic && status[1] == seq + 1);
        assert(status[2] == (failed ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
        assert(status[3] == (failed ? 0 : UINT64_MAX) && status[4] == issued);
        assert(!status[6] && !status[7] && !status[8] && status[9] == guard);
        const auto owners = ExpectedOwners(7, issued, 0x731);
        unsigned active = 0;
        for (unsigned w = 0; w < 7; ++w) {
            std::vector<unsigned> ordinals;
            for (unsigned i = 0; i < issued; ++i) if (owners[i] == w) ordinals.push_back(first + i);
            auto header = desc + 144 * w;
            if (ordinals.empty()) {
                for (unsigned i = 0; i < 8; ++i) assert(!header[i]);
                continue;
            }
            ++active;
            const unsigned n = ordinals.size(), waves = n / 64, subs = n % 64 / 16, tail = n % 16;
            auto body = desc + 7 * 144 + 8 + w * (sub + 144);
            auto rem = body + sub + 104;
            assert(header[0] == (waves >= 2 ? uintptr_t(body) : 0) && header[1] == bool(waves));
            assert(header[2] == (subs ? uintptr_t(body + sub) : 0) && header[3] == bool(subs));
            assert(header[4] == (tail ? uintptr_t(rem) : 0) && header[5] == bool(tail));
            assert(header[6] == n && header[7] == uintptr_t(desc + 7 * 144));
            unsigned at = 0;
            auto pairs = [&](uint64_t* region, unsigned number) {
                for (unsigned i = 0; i < number; ++i) {
                    const auto ordinal = ordinals.at(at++);
                    assert(region[2 * i] == output + (total - 1 - ordinal) * bytes);
                    assert(region[2 * i + 1] == registered + ordinal * bytes);
                }
            };
            for (unsigned k = 0; k < waves; ++k) {
                auto wave = k ? body + (k - 1) * 136 : header + 8;
                pairs(wave, 64);
                assert(wave[128] == (k + 1 < waves));
            }
            for (unsigned k = 0; k < subs; ++k) {
                auto wave = body + sub + 33 * k;
                pairs(wave, 16);
                assert(wave[32] == (k + 1 < subs));
            }
            for (unsigned k = 0; tail && k < 4; ++k) {
                const auto size = 1U << k;
                assert(rem[30 + k] == bool(tail & size));
                if (tail & size) pairs(rem + (size - 1) * 2, size);
            }
            assert(at == n);
        }
        assert(status[5] == active);
    };
    for (unsigned n : {0U, 1U, 15U, 16U, 17U, 63U, 64U, 65U, 127U, 128U, 129U, 192U, 255U, 256U, 320U, 384U,
                       257U, 447U, 448U, 449U, 531U, 896U, 1029U, 2049U, 8192U, 32768U}) {
        run(n % 4, n);
        run(total - n, n);
    }
    run(0, 0);
    run(1, UINT32_MAX, true);
    run(0, capacity + 1, true);
    run(total, 1, true);
    run(UINT32_MAX, 0, true);
    for (unsigned i : {1U, 256U, 448U, 1023U}) {
        auto& address = remote[pos(i)];
        const auto saved = address;
        address = canonical - 1;
        run(1, 1023, true);
        address = canonical + (total - 1) * bytes + 1;
        run(1, 1023, true);
        address = saved;
        auto& slot = slots[pos(i)];
        slot = total;
        run(1, 1023, true);
        slot = total - 1 - i;
    }
    auto saved = a;
    a.sequence ^= 1;
    run(0, 2, true);
    a = saved;
    a.output_base += bytes;
    run(0, 2, true);
    a = saved;
    a.registered_remote_base = UINT64_MAX - bytes;
    run(0, 2, true);
    a = saved;
    --a.registered_remote_bytes;
    run(0, 2, true);
    a = saved;
    --a.output_bytes;
    run(0, 1, true);
    a = saved;
    run(0, capacity);
    ready[16] = UINT64_MAX;
    run(0, 1, true);
    run(0, 0);
    stop = true;
    step.wait();
    for (auto& lane : lanes) lane.join();
}
