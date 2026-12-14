// SPDX-License-Identifier: Apache-2.0
#pragma once

inline void CheckFastCommit() {
    using namespace post_ccu;
    std::array<unsigned, 4> order{0, 1, 2, 3};
    do {
        for (unsigned errors = 0; errors < 16; ++errors) {
            uint32_t word = 0;
            for (auto q : order) {
                const auto vote = Arrive(&word, q, errors & (1U << q));
                assert(vote == (q == order.back() ? (errors ? 31U : 15U) : 0U));
                const auto duplicate = Arrive(&word, q, errors & (1U << q));
                assert(!duplicate);
            }
        }
    } while (std::next_permutation(order.begin(), order.end()));

    constexpr unsigned head = 7 * kPrologue;
    const auto layout = lifetch_stripe::Make(7, 32768);
    std::vector<uint64_t> desc(layout.Body(7) + 8, UINT64_MAX);
    auto& gate = desc[layout.Body(7)];
    std::array<uint64_t, 9> status{};
    status[1] = 0x10000000fULL;
    CcuResolveArgs a{};
    a.worker_count = 7;
    a.request_capacity = 32768;
    a.wave_reads = 64;
    a.pipeline_prime_waves = 1;
    a.desc_hbm_base = uintptr_t(desc.data());
    a.desc_hbm_bytes = 8 * layout.Body(7);
    a.status_hbm = uintptr_t(status.data());

    // Reuse the lease without zeroing descriptors or status between replays.
    auto run = [&](std::array<unsigned, 4> counts, unsigned incoming, unsigned cursor,
                   bool last, unsigned errors, bool traced, bool race,
                   unsigned policy = lifetch_stripe::rotate128, bool secondHalfLast = false) {
        a.sequence = lifetch_stripe::orderTag | policy;
        const unsigned width = policy == 0x331 ? 128 : policy == 0x371 ? 448 : 896;
        const bool local = policy == 0x731;
        const unsigned split = counts[0] + counts[1];
        assert(!local || (last && !incoming));
        const uint64_t seq = status[1];
        std::array<uint32_t, 4 * kStateWords> state{};
        std::array<uint64_t, 8 + 2 * 896> carry{};
        std::array<uint64_t, 2> ready{};
        const uint64_t next = last ? 0 : uintptr_t(carry.data());
        const unsigned total = counts[0] + counts[1] + counts[2] + counts[3];
        const unsigned combined = total + incoming;
        const unsigned issued = last ? combined : combined / width * width;
        const uint64_t base = seq << 17; // A stale first wave must never match this replay.
        uint32_t misses = 0;
        a.miss_count = uintptr_t(&misses);
        gate = 0;

        // Run the sixteen voting lanes on distinct threads. Stop at the first
        // VF barrier to inspect the prefetch window before releasing the other
        // 63 lanes. Only the winning VF may reach the timestamp shuffles.
        struct Query {
            LaneBarrier start{2}, sync{64};
            uint32_t scratch[16]{};
        };
        std::array<Query, 16> queries{};
        std::array<std::thread, 16> voters;
        uint32_t shuffle[64]{};
        LaneBarrier start(16);
        constexpr unsigned arrivals[] = {13, 0, 7, 10, 1, 14, 4, 8, 11, 15, 9, 6, 12, 5, 3, 2};
        constexpr uint64_t latest = 0x200000001ULL;
        auto commit = [&](unsigned i) {
            // Q13 has the latest start. The ordered election can end
            // with either half of a paired score lease.
            const uint64_t tick = i == 13 ? latest : latest - 32 + i;
            FastCommit(&a, state.data(), ready.data(), i / 4, i % 4, counts[i / 4],
                       errors & (1U << i), queries[i].scratch, traced ? tick : 0, next, i % 2);
        };
        for (unsigned i = 0; i < 16; ++i) {
            voters[i] = std::thread([&, i] {
                AscendC::Simt::lane = 0;
                barrier = &queries[i].sync;
                warpInputs = shuffle;
                auto scratch = queries[i].scratch;
                for (unsigned r = 0; r < i / 4; ++r) scratch[9] += counts[r];
                scratch[10] = local && i < 8 ? split : total;
                scratch[11] = incoming;
                scratch[12] = local && i < 8 ? split : issued;
                scratch[14] = cursor;
                scratch[15] = split;
                if (race) start.wait();
                else queries[i].start.wait();
                if (i == (local ? 8U : 0U)) {
                    for (unsigned t = 0; t < 56; ++t) StageHeader(&a, issued, cursor, last, t, policy);
                    if (local) for (unsigned t = 0; t < 256; ++t)
                        LocalContinuation(layout, desc.data(), split, issued, t);
                }
                const unsigned first = incoming + scratch[9], count = counts[i / 4];
                const unsigned begin = i ? first + count * (i % 4) / 4 : 0;
                const unsigned end = first + count * (i % 4 + 1) / 4;
                for (unsigned j = begin; j < end; ++j) {
                    if (local) WriteLocalPair(layout, desc.data(), split, scratch[12], j, base + j, base + j + 65536);
                    else WriteStripePair(layout, desc.data(), next, issued, j, base + j, base + j + 65536,
                                         policy, cursor);
                }
                commit(i);
            });
        }
        unsigned winner = 16;
        const unsigned finalVoter = secondHalfLast ? 10 : 2;
        for (auto arrival : arrivals) {
            const auto i = secondHalfLast ? arrival ^ 8U : arrival;
            if (!race) queries[i].start.wait();
            while (!queries[i].sync.arrived()) std::this_thread::yield();
            if (queries[i].scratch[0]) {
                assert(winner == 16 && (race || i == finalVoter));
                winner = i;
            }
            if (!race && i != finalVoter) assert(gate == 0 && !ready[0]);
        }
        assert(winner < 16);
        const uint32_t vote = queries[winner].scratch[0];
        assert(vote == (errors ? 31U : 15U) && state[kGroupVote] == vote);
        for (unsigned r = 0, first = 0; r < 4; first += counts[r++]) {
            const auto row = state.data() + r * kStateWords;
            const auto entry = row + lifetchv2::kGatherPrefixLine * kPostWords;
            const bool bad = errors & (15U << (4 * r));
            assert(row[kRowVote] == (bad ? 31U : 15U));
            assert(entry[lifetchv2::ExportState] == (bad ? lifetchv2::ExportFailed : lifetchv2::ExportReady));
            assert(entry[lifetchv2::ExportFirst] == (bad ? 0 : first));
            assert(entry[lifetchv2::ExportCount] == (bad ? 0 : counts[r]));
            for (unsigned q = 0; q < 4; ++q) assert(entry[16 + q] == (traced ? q % 2 : 0));
        }
        // Only gate 1 authorizes GET. At gate 2 the entire first-wave
        // snapshot must already be usable, while status is still stale.
        const bool repair = local && split > issued - issued % 64;
        const uint64_t pending = issued && !errors && !repair ? 2 : 0;
        assert(gate == pending && !ready[0] && status[1] == seq);
        const std::vector<uint64_t> snapshot(desc.begin(), desc.begin() + head);
        unsigned active = 0, reads = 0;
        if (!errors) {
            for (unsigned w = 0; w < 7; ++w) {
                auto h = snapshot.data() + w * kPrologue;
                const auto n = h[6];
                assert(n <= issued && h[1] == (n >= 64));
                reads += n;
                active += n != 0;
                if (n < 64) continue;
                for (unsigned t = 0; t < 64; ++t) {
                    const uint64_t remote = h[9 + t * 2];
                    assert(remote >= base && remote < base + issued && h[8 + t * 2] == remote + 65536);
                }
                assert(h[136] == (n >= 128));
            }
            assert(reads == issued);
        }
        AscendC::Simt::RunHeader([&] {
            if (!AscendC::Simt::GetThreadIdx()) return; // Lane zero is already parked.
            warpInputs = shuffle;
            for (auto i : arrivals) {
                barrier = &queries[i].sync;
                commit(i);
            }
        });
        for (auto& voter : voters) voter.join();
        if (traced) {
            assert(gate == pending && !ready[0] && !status[7]);
            AscendC::Simt::VF_CALL<FastStamp>({32, 1, 1}, &a, ready.data(), latest + 100, vote);
        }
        assert(ready[0] == 1 && ready[1] == (traced ? latest : 0) && gate == (errors ? 3 : 1));
        assert(status[0] == kvaf::ccu::kCcuResolveStatusMagic && status[1] == seq + 1);
        assert(status[2] == (errors ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
        assert(status[3] == (errors ? 0 : UINT64_MAX) && status[4] == reads && status[5] == active);
        assert(status[6] == ready[1] && status[7] == (traced ? latest + 100 : 0) && !status[8]);
        assert(misses == (errors ? 0 : total));
        assert(desc[head] == (errors ? 2 : 1) && desc[head + 1] == (errors ? 0 : policy));
        if (errors) {
            for (unsigned i = 0; i < 56; ++i) assert(!desc[i / 8 * kPrologue + i % 8]);
        } else assert(std::equal(snapshot.begin(), snapshot.end(), desc.begin()));
        if (local && !errors) {
            // Only one stripe can contain the boundary between halves.
            // Derive ownership independently of the descriptor writer.
            auto owners = ExpectedOwners(7, issued, policy);
            const unsigned crossing = split - split % 448;
            if (split % 448)
                for (unsigned j = crossing; j < std::min(crossing + 448, issued); ++j)
                    owners[j] = j / 64 % 7;
            unsigned offset[7]{};
            for (unsigned j = 0; j < issued; ++j) {
                const unsigned w = owners[j], n = desc[w * kPrologue + 6];
                assert(n == layout.Count(issued, w));
                const unsigned word = layout.Pair(w, n, offset[w]++);
                assert(desc.at(word + 1) == base + j && desc.at(word) == base + j + 65536);
            }
            for (unsigned w = 0; w < 7; ++w) {
                const unsigned n = offset[w];
                assert(desc[w * kPrologue + 6] == n);
                for (unsigned k = 0; k < n / 64; ++k)
                    assert(desc.at(layout.FullBase(w, k) + 128) == (k + 1 < n / 64));
                for (unsigned k = 0; k < n % 64 / 16; ++k)
                    assert(desc.at(layout.Body(w) + layout.sub + 33 * k + 32) == (k + 1 < n % 64 / 16));
                if (n % 16) for (unsigned k = 0; k < 4; ++k)
                    assert(desc.at(layout.Body(w) + layout.rem + 30 + k) == ((n >> k) & 1U));
            }
        }
        if (next) {
            assert(carry[0] == (errors ? UINT64_MAX : combined - issued));
            const unsigned expected = policy == 0x331 ? (cursor + issued / 128 + 3) % 7 : 0;
            assert(carry[1] == (errors ? UINT64_MAX : expected));
            for (unsigned j = issued; j < combined; ++j) {
                assert(carry[8 + 2 * (j - issued)] == base + j);
                assert(carry[9 + 2 * (j - issued)] == base + j + 65536);
            }
        }
        const auto oldStatus = status;
        const auto oldReady = ready;
        AscendC::Simt::lane = 0;
        for (auto i : arrivals) {
            commit(i);
            assert(!queries[i].scratch[0]);
        }
        assert(status == oldStatus && ready == oldReady && gate == (errors ? 3 : 1));
    };
    run({441,958,564,990}, 0, 0, false, 0, true, false);
    run({565,1171,443,802}, 9, 5, false, 0, false, true);
    run({548,848,421,1013}, 46, 3, false, 0, true, true);
    run({927,771,1036,537}, 60, 0, false, 0, false, false);
    run({564,443,421,1036}, 3, 1, true, 0, true, true);
    run({441,958,564,990}, 0, 0, false, 0, true, true, 0x3b1);
    run({565,1171,443,802}, 265, 0, false, 0, false, false, 0x3b1);
    run({548,848,421,1013}, 558, 0, false, 0, true, false, 0x3b1);
    run({927,771,1036,537}, 700, 0, false, 0, false, true, 0x3b1);
    run({564,443,421,1036}, 387, 0, true, 0, true, false, 0x3b1);
    run({100,200,0,0}, 768, 0, false, 1U << 15, true, true, 0x3b1);
    run({0,0,896,895}, 0, 0, false, 0, true, false, 0x3b1, true);
    run({}, 895, 0, true, 0, false, false, 0x3b1, true);
    run({0,0,900,901}, 0, 0, false, 1U << 1, true, false, 0x3b1, true);
    run({120,166,145,137}, 0, 0, false, 0, false, false, 0x371);
    run({120,166,145,137}, 447, 0, false, 0, true, true, 0x371);
    run({120,166,145,137}, 447, 0, true, 0, true, false, 0x371, true);
    for (const auto& sizes : {std::array<unsigned, 4>{}, {0,0,1024,543}, {5,0,0,0}, {0,63,0,0},
         {16,17,1,29}, {15,16,0,33}, {448,0,13,1}, {511,0,1,0}, {449,0,63,123},
         {185,73,130,143}, {259,275,270,237}, {415,621,613,475}, {1280,163,1714,39},
         {8191,8192,0,0}, {8192,8192,8192,8192}}) {
        run(sizes, 0, 0, true, 0, true, false, 0x731);
        run(sizes, 0, 0, true, 0, false, false, 0x731, true);
    }
    run({187, 952, 1736, 31}, 0, 0, true, 0, true, true, 0x731);
    run({0, 33, 0, 6}, 0, 0, true, 1U << 15, true, false, 0x731);
    run({111, 4096, 888, 7}, 0, 0, true, 1U << 1, false, false, 0x731, true);
    run({}, 0, 0, false, 0, false, true);
    run({}, 127, 2, false, 0, true, false);
    run({}, 127, 4, true, 0, false, true);
    run({}, 0, 0, true, 1U << 13, true, false);
    run({100,200,0,0}, 1, 0, false, 1U << 2, false, false);
    run({100,200,0,0}, 1, 0, false, 0x2401, true, true);
}
