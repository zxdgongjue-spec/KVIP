// SPDX-License-Identifier: Apache-2.0
#pragma once

#include <vector>

// The ordinary host ABI test has no KVAF checkout. Use the SDK header when
// available, or mirror the frozen 192-byte graph arguments used by Post.
#if __has_include("ccu_device_resolve_abi.h")
#include "ccu_device_resolve_abi.h"
#else
namespace kvaf::ccu {
constexpr uint64_t kCcuResolveStatusMagic = 0x4b56414643435552ULL;
constexpr uint32_t kCcuResolveOk = 0, kCcuResolveInternalError = 7;
struct CcuResolveArgs {
    uint64_t address_table, valid_table, indices, offsets, output_indices, miss_count;
    uint64_t output_base, output_bytes, remote_region_base, remote_region_length;
    uint64_t registered_remote_base, registered_remote_bytes, desc_hbm_base, desc_hbm_bytes;
    uint64_t status_hbm, sync_hbm, sequence;
    uint32_t request_capacity, table_capacity, available_table_entries, output_rows;
    uint32_t token_bytes, tokens_per_block, wave_reads, worker_count;
    uint32_t resolver_blocks, profile_enabled, pipeline_stage, pipeline_prime_waves;
    uint64_t ready_word;
};
}
#endif
static_assert(sizeof(kvaf::ccu::CcuResolveArgs) == 192);
#include "post_stripe_layout.h"

constexpr uint32_t kMappingFlags = 24 * kPostWords;
constexpr uint32_t kCursorLine = 28;
uint32_t asc_ballot(bool yes) {
    warpInputs[AscendC::Simt::GetThreadIdx()] = yes;
    barrier->wait();
    uint32_t mask = 0;
    for (unsigned lane = 0; lane < 32; ++lane) mask |= warpInputs[lane] << lane;
    barrier->wait();
    return mask;
}
uint32_t asc_shfl(uint32_t x, unsigned src) {
    warpInputs[AscendC::Simt::GetThreadIdx()] = x;
    barrier->wait();
    const auto result = warpInputs[src];
    barrier->wait();
    return result;
}
#include "post_ccu.h"
#include "post_pack_address.h"

// Only warp 0 votes and exchanges counts. The remaining lanes may read
// immutable row inputs early, but writes still follow the prefix barrier.
// Run the remaining lanes after that barrier, including the slot emitter.
template<auto Kernel = post_ccu::GatherAndStripe, unsigned Lanes = 256, class... Args>
void RunGatherAndStripe(Args... args) {
    LaneBarrier rendezvous(32);
    uint32_t inputs[32]{};
    std::array<std::thread, 32> threads;
    for (unsigned i = 0; i < threads.size(); ++i) {
        threads[i] = std::thread([&, i] {
            AscendC::Simt::lane = i;
            barrier = &rendezvous;
            warpInputs = inputs;
            Kernel(args...);
        });
    }
    for (auto& t : threads) t.join();
    for (unsigned i = 32; i < Lanes; ++i) {
        AscendC::Simt::lane = i;
        Kernel(args...);
    }
}

template<class... Args> void RunPostPublish(Args... args) {
    AscendC::Simt::RunHeader([&]{ post_ccu::Publish(args...); });
}

// Independent reference: walk each worker's physical slots in packet
// rounds, skipping absent slots. Do not use the production permutation.
std::vector<unsigned> ExpectedOwners(unsigned workers, unsigned total, unsigned order,
                                     unsigned cursor = 0, bool finalGroup = false) {
    std::vector<unsigned> owners;
    if (order == 0x331) {
        unsigned next = cursor;
        while (owners.size() < total) {
            // Physical worker 0 is logical worker (4 * 3) % 7 in the last list.
            const bool finish = finalGroup && next != 5;
            const unsigned quota = finalGroup && !finish ? 64 : 128;
            std::vector<unsigned> round;
            do {
                round.push_back(next);
                next = (next + 1) % 7;
            } while (round.size() < 7 && !(finish && next == 5));
            const unsigned available = total - owners.size();
            for (unsigned j = 0; j < quota; ++j)
                for (unsigned w = 0; w < round.size() && w * quota + j < available; ++w)
                    owners.push_back(round[w]);
        }
        assert(owners.size() == total);
        return owners;
    }
    const unsigned width = 64 * workers;
    for (unsigned base = 0; base < total; base += width) {
        const bool striped = order && (base + width <= total || order == 17 || order >= 49);
        const unsigned packet = striped ? (order == 8 ? 8 : 1) : 64;
        for (unsigned j = 0; j < 64; j += packet)
            for (unsigned w = 0; w < workers; ++w)
                for (unsigned i = 0; i < packet && base + w * 64 + j + i < total; ++i)
                    owners.push_back(w);
    }
    assert(owners.size() == total);
    return owners;
}

void CheckPostCcu() {
    using namespace lifetchv2;
    constexpr uint32_t limit = 8192, pageBytes = 128 * 656, entries = 8 * 64;
    constexpr uint64_t marker = 0xfeedface5aa5a55aULL;
    constexpr uint32_t invalid = uint32_t(LiduStatus::InvalidTransportAddress);
    constexpr uint32_t rowWords = 127 * 136 + 104 + 40;
    constexpr uint32_t maxWords = 7 * 144 + 8 + 7 * (73 * 136 + 104 + 40);
    std::array<uint32_t, 4 * kStateWords> state{};
    std::array<uint32_t, 16> scratch{};
    AscendC::LocalTensor<uint32_t> local{scratch.data()};
    alignas(128) std::array<uint64_t, 16> ready{}, status{};
    std::vector<uint64_t> memory(maxWords + 8 + 32, marker);
    auto desc = memory.data() + 8 + ((-uintptr_t(memory.data()) & 63U) / 8U);
    std::vector<uint32_t> indices(4 * limit), offsets(4 * limit), output(4 * limit);
    uint32_t total = 0;
    GatherBindings gather{uintptr_t(indices.data()), uintptr_t(offsets.data()), uintptr_t(output.data()),
                          uintptr_t(&total), 4 * limit, 2, 1, 64};
    kvaf::ccu::CcuResolveArgs a{};
    std::array<uint64_t, entries> addresses{};
    std::array<uint8_t, entries> valid{};
    a.indices = gather.indices;
    a.offsets = gather.offsets;
    a.output_indices = gather.outputIndices;
    a.miss_count = gather.count;
    a.address_table = uintptr_t(addresses.data());
    a.valid_table = uintptr_t(valid.data());
    a.table_capacity = a.available_table_entries = entries;
    a.output_base = 0x100000000ULL;
    a.output_rows = 4 * limit * 2;
    a.output_bytes = a.output_rows * 656ULL;
    a.remote_region_base = 0x200000000ULL;
    a.registered_remote_base = 0x300000000ULL;
    a.remote_region_length = a.registered_remote_bytes = entries * pageBytes;
    a.desc_hbm_base = uintptr_t(desc);
    a.status_hbm = uintptr_t(status.data());
    a.worker_count = 4;
    a.wave_reads = 64;
    a.token_bytes = 656;
    a.tokens_per_block = 128;
    for (unsigned i = 0; i < entries; ++i)
        addresses[i] = a.remote_region_base + (entries - i - 1) * pageBytes;
    valid.fill(1);
    std::array<uint32_t, limit> tokens{}, slots{};
    for (unsigned i = 0; i < limit; ++i) {
        tokens[i] = (257 * i + 127) % limit;
        slots[i] = (337 * i + 3) % limit;
    }

    // Compare one Q's complete descriptor and audit image against a fresh
    // 256-lane launch. Only the 512-lane launch sees the slot and DDR tables.
    enum class EmitFault { None, Zero, AboveLimit };
    auto emit = [&](unsigned unique, unsigned q, unsigned visible, bool aligned,
                    EmitFault fault = EmitFault::None, unsigned order = 0) {
        constexpr unsigned topk = 2048;
        const unsigned row = order == 0x331 ? 0 : 1;
        constexpr uint64_t maxOffset = 0x100000080ULL;
        auto lease = a;
        lease.worker_count = 7;
        lease.pipeline_prime_waves = 1;
        lease.sequence = 0x504f535400000000ULL | (order ? order : aligned ? 0x1b1 : 0x131);
        lease.desc_hbm_bytes = maxWords * sizeof(uint64_t);
        lease.request_capacity = gather.capacity;
        state.fill(0);
        for (unsigned r = 0; r < 4; ++r) {
            auto line = state.data() + r * kStateWords;
            std::fill_n(line + kMappingFlags, 4, 1U);
            line[kCursorLine * kPostWords] = r == row ? unique : 5U;
        }
        alignas(64) std::array<uint64_t, kExportCarryWords7 + 16> incoming{}, outgoing{};
        incoming[8] = order == 0x331 ? 127 : order == 0x371 ? 447 : 895;
        incoming[9] = 6;
        for (unsigned i = 0; i < incoming[8]; ++i) {
            incoming[16 + i * 2] = lease.registered_remote_base + i * 656;
            incoming[17 + i * 2] = lease.output_base + i * 656;
        }
        const auto from = aligned ? uintptr_t(incoming.data() + 8) : 0;
        const auto to = aligned ? uintptr_t(outgoing.data() + 8) : 0;
        std::vector<uint32_t> mapping(limit);
        std::vector<uint64_t> ddr(limit, 0);
        for (unsigned i = 0; i < limit; ++i) mapping[i] = (5 * i + 31) % limit;
        const unsigned begin = unique * q / 4, end = unique * (q + 1) / 4;
        // All tokens outside this Q are deliberately invalid. Exercise
        // both inclusive endpoints and a fault at either end of the slice.
        for (unsigned i = begin; i < end; ++i) ddr[tokens[i]] = (i % 2) ? maxOffset : 1;
        if (fault == EmitFault::Zero) ddr[tokens[begin]] = 0;
        if (fault == EmitFault::AboveLimit) ddr[tokens[end - 1]] = maxOffset + 1;
        std::array<uint32_t, topk + 2> ids{}, expectedIds{};
        ids.fill(0xdeadbeefU);
        expectedIds = ids;
        for (unsigned i = 0; i < topk; ++i) {
            const unsigned token = i ? (i == topk - 1 ? limit - 1 : tokens[i]) : 0;
            const bool miss = i % 3 == 0 || i == topk - 1;
            ids[1 + i] = miss ? (0x80000000U | token) : (i % 3 == 1 ? UINT32_MAX : slots[i]);
            expectedIds[1 + i] = i >= visible ? UINT32_MAX : miss ? mapping[token] : ids[1 + i];
        }
        auto reset = [&] {
            scratch.fill(0);
            outgoing.fill(marker);
            std::fill(memory.begin(), memory.end(), marker);
            for (auto* column : {&indices, &offsets, &output})
                std::fill(column->begin(), column->end(), UINT32_MAX);
        };
        reset();
        RunGatherAndStripe(&lease, &gather, state.data(), tokens.data(), slots.data(), row, 4U, 0U, 0U, 1U,
                           nullptr, unique, q, scratch.data(), from, to);
        assert(!scratch[8]);
        const auto expectedMemory = memory;
        const auto expectedIndices = indices, expectedOffsets = offsets, expectedOutput = output;
        const auto expectedCarry = outgoing;
        const auto prefix = scratch;
        reset();
        RunGatherAndStripe<post_ccu::EmitAndStripe, 512>(
            &lease, &gather, state.data(), tokens.data(), slots.data(), row, 4U, 0U, 0U, 1U,
            nullptr, unique, q, scratch.data(), from, to, ids.data() + 1, visible, mapping.data(), ddr.data(),
            maxOffset);
        assert(scratch[8] == (fault == EmitFault::None ? 0U : invalid));
        assert(std::equal(scratch.begin() + 9, scratch.begin() + 13, prefix.begin() + 9));
        assert(ids == expectedIds);
        assert(memory == expectedMemory && outgoing == expectedCarry);
        assert(indices == expectedIndices && offsets == expectedOffsets && output == expectedOutput);
    };
    emit(0, 0, 0, false);
    emit(1, 0, 1, false);
    emit(1, 3, 2048, true);
    emit(895, 1, 255, true);
    emit(1024, 2, 256, false);
    emit(1025, 3, 257, true);
    emit(limit, 3, 2048, false);
    emit(1025, 3, 2047, true, EmitFault::Zero);
    emit(limit, 2, 1, false, EmitFault::AboveLimit);
    emit(1025, 0, 2048, true, EmitFault::None, 0x331);
    emit(895, 0, 256, true, EmitFault::Zero, 0x331);
    for (const unsigned order : {0x371U, 0x731U}) {
        emit(0, 0, 0, order == 0x371, EmitFault::None, order);
        emit(8189, 3, 2048, order == 0x371, EmitFault::None, order);
        emit(1025, 2, 255, order == 0x371, EmitFault::Zero, order);
        emit(1024, 3, 256, order == 0x371, EmitFault::AboveLimit, order);
    }

    // Assign packed ordinals in a different order from VF launches. The
    // reference repartitions the same dense list into four equal slices.
    // Compare the complete descriptor, carry and audit images after all Qs.
    auto packed = [&](std::array<unsigned, 4> counts, bool finalGroup, unsigned preceding, unsigned row, unsigned policy = 0x331) {
        constexpr unsigned owner = 2, step = 2, base = owner * step * limit, topk = 2048;
        auto lease = a;
        lease.worker_count = 7;
        lease.pipeline_prime_waves = 1;
        lease.sequence = 0x504f535400000000ULL | policy;
        lease.desc_hbm_bytes = maxWords * sizeof(uint64_t);
        lease.request_capacity = gather.capacity;
        std::array<unsigned, 4> first{};
        unsigned unique = 0;
        for (unsigned q : {2U, 3U, 0U, 1U}) {
            first[q] = unique;
            unique += counts[q];
        }
        state.fill(0);
        for (unsigned r = 0; r < 4; ++r) {
            auto line = state.data() + r * kStateWords;
            std::fill_n(line + kMappingFlags, 4, 1U);
            line[kCursorLine * kPostWords] = r == row ? unique : r < row ? 13 : 0;
        }
        alignas(64) std::array<uint64_t, kExportCarryWords7 + 16> incoming{}, outgoing{};
        incoming[8] = preceding;
        incoming[9] = 6;
        for (unsigned i = 0; i < preceding; ++i) {
            incoming[16 + 2 * i] = lease.registered_remote_base + i * 656;
            incoming[17 + 2 * i] = lease.output_base + i * 656;
        }
        const auto from = policy == 0x731 ? 0 : uintptr_t(incoming.data() + 8);
        const auto to = finalGroup || policy == 0x731 ? 0 : uintptr_t(outgoing.data() + 8);
        if (policy == 0x731 && row < 2) {
            // The other score round has not yet published anything.
            for (unsigned r = 2; r < 4; ++r) {
                auto line = state.data() + r * kStateWords;
                std::fill_n(line + kMappingFlags, 4, 0U);
                line[kCursorLine * kPostWords] = UINT32_MAX;
            }
        }
        auto reset = [&] {
            outgoing.fill(marker);
            std::fill(memory.begin(), memory.end(), marker);
            for (auto* column : {&indices, &offsets, &output})
                std::fill(column->begin(), column->end(), UINT32_MAX);
        };
        reset();
        for (unsigned q = 0; q < 4; ++q) {
            scratch.fill(0);
            RunGatherAndStripe(&lease, &gather, state.data(), tokens.data(), slots.data(), row, 4U,
                               owner, base, step, nullptr, unique, q, scratch.data(), from, to);
            assert(!scratch[8]);
        }
        const auto expectedMemory = memory;
        const auto expectedCarry = outgoing;
        const auto expectedIndices = indices, expectedOffsets = offsets, expectedOutput = output;
        reset();
        std::vector<uint32_t> mapping(limit);
        std::vector<uint64_t> ddr(limit, UINT64_MAX - 656);
        for (unsigned i = 0; i < limit; ++i) mapping[tokens[i]] = slots[i];
        for (unsigned q : {1U, 3U, 2U, 0U}) {
            std::array<uint64_t, 2 * topk> pairs{};
            std::array<uint32_t, 3 * topk> localData{};
            std::array<uint32_t, topk> ids{};
            for (unsigned i = 0; i < counts[q]; ++i) {
                const unsigned j = first[q] + i;
                localData[post_pack::tokenOffset + i] = tokens[j];
                ids[i] = 0x80000000U | tokens[j];
                assert(post_pack::Resolve(&lease, &gather, ddr.data(), owner, base, step, tokens[j],
                                          slots[j], pairs.data() + 2 * i, localData.data() + i));
            }
            scratch.fill(0);
            scratch[0] = counts[q];
            scratch[1] = first[q];
            RunGatherAndStripe<post_ccu::EmitPacked, 512>(&lease, &gather, state.data(), row, owner,
                unique, q, scratch.data(), from, to, ids.data(), counts[q], mapping.data(),
                pairs.data(), localData.data());
            assert(!scratch[8]);
            for (unsigned i = 0; i < topk; ++i)
                assert(ids[i] == (i < counts[q] ? slots[first[q] + i] : UINT32_MAX));
        }
        assert(memory == expectedMemory && outgoing == expectedCarry);
        assert(indices == expectedIndices && offsets == expectedOffsets && output == expectedOutput);
    };
    packed({0, 0, 0, 0}, false, 0, 0);
    packed({1, 0, 63, 1171}, false, 127, 0);
    packed({641, 399, 256, 17}, true, 9, 3);
    packed({2048, 2048, 2048, 2048}, true, 0, 1);
    packed({1, 0, 63, 1171}, false, 895, 0, 0x3b1);
    packed({641, 399, 256, 17}, true, 387, 3, 0x3b1);
    packed({2048, 2048, 2048, 2048}, false, 558, 1, 0x3b1);
    packed({2048, 2048, 2048, 2048}, false, 447, 1, 0x371);
    packed({157, 306, 1, 333}, true, 19, 2, 0x371);
    packed({0, 0, 0, 0}, true, 0, 0, 0x731);
    packed({0, 13, 1, 433}, true, 0, 1, 0x731);
    packed({641, 399, 256, 17}, true, 0, 2, 0x731);
    packed({2048, 2048, 2048, 2048}, true, 0, 3, 0x731);
    // A failed lookup must not publish a partially resolved pair.
    {
        auto lease = a;
        std::vector<uint64_t> ddr(limit, 1);
        constexpr uint32_t token = limit - 1, page = 127;
        uint64_t pair[2] = {marker, marker};
        uint32_t dst = UINT32_MAX;
        auto reject = [&](uint32_t id, uint32_t slot) {
            assert(!post_pack::Resolve(&lease, &gather, ddr.data(), 0, 0, 1, id, slot, pair, &dst));
            assert(pair[0] == marker && pair[1] == marker && dst == UINT32_MAX);
        };
        reject(limit, 0);
        reject(token, a.output_rows);
        ddr[token] = 0;
        reject(token, 0);
        ddr[token] = UINT64_MAX - 655;
        reject(token, 0);
        ddr[token] = 1;
        valid[page] = 0;
        reject(token, 0);
        valid[page] = 1;
        const auto saved = addresses[page];
        addresses[page] = a.remote_region_base - 1;
        reject(token, 0);
        addresses[page] = a.remote_region_base + a.remote_region_length - pageBytes + 1;
        reject(token, 0);
        addresses[page] = saved;
        lease.available_table_entries = page;
        reject(token, 0);
    }

    // Keep stale descriptor bytes across replays. Decode the CCU layout in
    // wave order, independently of the device's per-token PairWord mapping.
    auto replay = [&](std::initializer_list<uint32_t> counts, bool trace, bool badBinding = false) {
        const unsigned rows = counts.size();
        const unsigned words = 584 + rows * rowWords;
        a.desc_hbm_bytes = words * 8ULL;
        a.request_capacity = gather.capacity = rows * limit;
        auto gate = desc + words;
        *gate = 0;
        auto expected = memory;
        auto image = expected.data() + (desc - memory.data());
        for (unsigned m = 0; m < 4; ++m) std::fill_n(image + 144 * m, 8, 0ULL);
        const auto previous = status[1];
        ready.fill(0);
        state.fill(0);
        total = 0;
        unsigned first = 0, active = 0, row = 0;
        for (const auto count : counts) {
            const unsigned owner = (row + 1) % 4, base = owner * limit * 2;
            scratch.fill(0);
            auto lease = a;
            if (badBinding && row == 1) ++lease.indices;
            const auto error = WritePostCcuRow(&lease, &gather, tokens.data(), slots.data(), row, rows,
                owner, base, 2, nullptr, count, local);
            assert(error == (badBinding && row == 1 ? invalid : 0U));
            assert(!BuildFollowerRow(gather, state.data(), tokens.data(), slots.data(), row, rows,
                owner, base, 2, nullptr, count, error, rows, nullptr, true, local));
            assert(!ready[0] && !*gate && status[1] == previous);

            const unsigned header = row * 144, data = 584 + row * rowWords;
            const unsigned sub = data + 127 * 136, rem = sub + 104;
            const unsigned waves = count / 64, subs = count % 64 / 16, tail = count % 16;
            if (!badBinding && count) {
                image[header] = waves > 1 ? uintptr_t(desc + data) : 0;
                image[header + 1] = waves != 0;
                image[header + 2] = subs ? uintptr_t(desc + sub) : 0;
                image[header + 3] = subs != 0;
                image[header + 4] = tail ? uintptr_t(desc + rem) : 0;
                image[header + 5] = tail != 0;
                image[header + 6] = count;
                image[header + 7] = uintptr_t(desc + 576);
            }
            unsigned consumed = 0;
            auto pairs = [&](unsigned at, unsigned n) {
                for (unsigned i = 0; i < n; ++i) {
                    const auto token = tokens[consumed];
                    const auto page = (2 * owner + 1) * 64 + token / 128;
                    const auto slot = base + 2 * slots[consumed];
                    if (!badBinding) {
                        assert(indices[first + consumed] == page && offsets[first + consumed] == token % 128 * 656);
                        assert(output[first + consumed] == slot);
                    }
                    image[at++] = a.output_base + slot * 656ULL;
                    image[at++] = a.registered_remote_base + (entries - page - 1) * pageBytes + token % 128 * 656;
                    ++consumed;
                }
            };
            if (!error) {
                for (unsigned w = 0; w < waves; ++w) {
                    const auto start = w ? data + (w - 1) * 136 : header + 8;
                    pairs(start, 64);
                    image[start + 128] = w + 1 < waves;
                }
                for (unsigned s = 0; s < subs; ++s) {
                    pairs(sub + 33 * s, 16);
                    image[sub + 33 * s + 32] = s + 1 < subs;
                }
                for (unsigned bit = 0; tail && bit < 4; ++bit) {
                    const auto size = 1U << bit;
                    image[rem + 30 + bit] = (tail & size) != 0;
                    if (tail & size) pairs(rem + 2 * (size - 1), size);
                }
                assert(consumed == count);
            }
            first += count;
            active += count > 0;
            ++row;
        }
        assert(total == (badBinding ? 0U : first));
        for (unsigned left = rows; left; --left) {
            FinishPostCcu(&a, state.data(), rows, ready.data(), trace, local, false, 0, 0, 0, 0);
            if (left > 1) assert(!ready[0] && !*gate && status[1] == previous);
        }
        image[576] = badBinding ? 2 : 1;
        image[words] = 1;
        assert(memory == expected);  // Includes all unused slots, padding and both guard regions.
        assert(ready[0] == 1 && status[0] == kvaf::ccu::kCcuResolveStatusMagic && status[1] == previous + 1);
        assert(status[2] == (badBinding ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
        assert(status[4] == total && status[5] == (badBinding ? 0U : active));
        assert(ready[1] == status[6] && status[8] == 0);
        if (trace) assert(status[6] && status[7] > status[6]);
        else assert(!status[6] && !status[7]);
    };
    replay({limit, limit, limit, limit}, false);
    replay({0, 0, 0, 0}, true);
    replay({8191, 8190, 8189, 8188}, true);
    replay({127, 128, 129, 257}, false, true);
    replay({2, 3, 0, 1}, false);
    replay({0, 127, 1}, true);
    replay({0}, false);
    for (unsigned tail = 0; tail < 64; ++tail)
        replay({tail, 64 + tail, 128 + tail, 256 + tail}, tail % 2);

    using Pair = std::array<uint64_t, 2>;  // remote, destination
    struct Boundary {
        alignas(64) std::array<uint64_t, kExportCarryWords7 + 16> words;
        std::vector<Pair> expected;
        uint64_t address() { return uintptr_t(words.data() + 8); }
    };
    enum class Fault { None, Binding, Cursor, LastCommit, Poison, Overflow, UnsupportedCarry, Order, Table,
                       CarryCount, CarryAddress, CarryCursor };
    auto stripe = [&](unsigned workers, std::vector<uint32_t> counts, bool trace, Fault fault = Fault::None,
                      Boundary* prev = nullptr, Boundary* next = nullptr, unsigned block = 0) {
        const unsigned rows = counts.size(), stage2 = workers * 144;
        const auto from = prev ? prev->address() : 0ULL;
        const auto to = next ? next->address() : 0ULL;
        const auto input = prev ? prev->words : decltype(Boundary::words){};
        auto outgoing = next ? next->words : decltype(Boundary::words){};
        const unsigned rounds = (rows * limit + workers * 64 - 1) / (workers * 64);
        const unsigned stride = (rounds - 1) * 136 + 104 + 40;
        const unsigned words = stage2 + 8 + workers * stride;
        const bool failed = fault != Fault::None;
        const bool rejected = failed && fault != Fault::LastCommit;
        assert(words <= maxWords);
        auto lease = a;
        auto binding = gather;
        lease.worker_count = workers;
        lease.pipeline_prime_waves = 1;
        lease.sequence = block ? 0x504f535400000000ULL | block : 0;
        lease.request_capacity = binding.capacity = rows * limit;
        lease.desc_hbm_bytes = words * 8ULL;
        uint32_t otherCount = 1234;
        if (fault == Fault::Binding) lease.miss_count = uintptr_t(&otherCount);
        if (fault == Fault::Table) lease.available_table_entries = 0;
        total = 0;
        desc[words] = 0;
        const auto previous = status[1];
        state.fill(0);
        ready.fill(0);
        std::vector<uint32_t> prefix{0};
        for (unsigned r = 0; r < rows; ++r) {
            auto flags = state.data() + r * kStateWords;
            std::fill_n(flags + kMappingFlags, 4, 1U);
            flags[kCursorLine * kPostWords] = counts[r];
            prefix.push_back(prefix.back() + counts[r]);
        }
        if (fault == Fault::Cursor) state[kCursorLine * kPostWords] = limit + 1;
        const unsigned incoming = prev ? prev->expected.size() : 0;
        const unsigned combined = incoming + prefix.back();
        const unsigned cursor = block == 0x331 && prev && input[9] < 7 ? input[9] : 0;
        const unsigned width = workers == 6 ? 384 : block == 0x331 ? 128 :
            block == 113 || block == 369 || block == 0x371 ? 448 :
            block == 177 || block == 433 || block == 0x3b1 ? 896 : 64;
        const unsigned issued = next ? combined - combined % width : combined;
        if (fault == Fault::Overflow) assert(issued > lease.request_capacity);
        if (fault == Fault::Poison) assert(prev && input[8] == UINT64_MAX);
        if (fault == Fault::CarryCount) assert(prev && input[8] >= width);
        if (fault == Fault::CarryCursor) assert(prev && input[9] >= 7);
        auto expected = memory;
        auto image = expected.data() + (desc - memory.data());
        std::fill(indices.begin(), indices.end(), UINT32_MAX);
        std::fill(offsets.begin(), offsets.end(), UINT32_MAX);
        std::fill(output.begin(), output.end(), UINT32_MAX);
        // Last row first, including cases in which an entire row has no requests.
        for (unsigned r = rows; r--;) {
            const unsigned owner = (r + 1) % 4, base = owner * limit * 2;
            uint32_t error = 0, first = 0;
            for (unsigned q = 0; q < 4; ++q) {
                scratch.fill(0);
                RunGatherAndStripe(&lease, &binding, state.data(), tokens.data(), slots.data(),
                    r, rows, owner, base, 2U, nullptr, counts[r], q, scratch.data(), from, to);
                assert(scratch[8] == (rejected ? invalid : 0U));
                if (!rejected) assert(scratch[9] == prefix[r] && scratch[10] == prefix.back());
                if (!rejected) assert(scratch[11] == incoming && scratch[12] == issued);
                if (!rejected && (block == 0x331 || block == 0x3b1 || block == 0x371)) {
                    assert(scratch[14] == cursor);
                    if (!r && !q) {
                        const auto owners = ExpectedOwners(workers, issued, block, cursor, !next);
                        for (unsigned w = 0; w < workers; ++w)
                            assert(desc[144 * w + 6] == uint64_t(std::count(owners.begin(), owners.end(), w)));
                        assert(!ready[0] && !desc[words]);
                    }
                }
                if (q == 1) first = scratch[9];
                error |= scratch[8];
            }
            assert(!ready[0] && !desc[words] && !total && status[1] == previous);
            // A late validation error must cancel even already-populated workers.
            if (fault == Fault::LastCommit && !r) error = invalid;
            runHeaderLanes = prev || next || workers == 7;
            FinishPostCcu(&lease, state.data(), rows, ready.data(), trace, local, true, r, first, counts[r],
                          error, runHeaderLanes, from, to);
            runHeaderLanes = false;
            assert(scratch[0] == (r == 0));
            if (next && r) assert(next->words[8] == outgoing[8]);
            const auto row = state.data() + r * kStateWords + kGatherPrefixLine * kPostWords;
            assert(row[ExportFirst] == (error ? 0U : prefix[r]) && row[ExportCount] == (error ? 0U : counts[r]));
            assert(row[ExportState] == (error ? ExportFailed : ExportReady));
            if (r) assert(!ready[0] && !desc[words] && !total && status[1] == previous);
        }
        assert(total == (failed ? 0U : prefix.back()) && otherCount == 1234);
        const auto packed = rejected ? 0U : prefix.back();
        // The gather audit remains local. Build a separate, ordered reference
        // queue spanning list boundaries without reading device carry pairs.
        std::vector<Pair> queue;
        if (prev && !rejected) queue = prev->expected;
        for (unsigned j = 0; j < packed; ++j) {
            const unsigned r = std::upper_bound(prefix.begin(), prefix.end(), j) - prefix.begin() - 1;
            const unsigned i = j - prefix[r], owner = (r + 1) % 4;
            const auto page = (2 * owner + 1) * 64 + tokens[i] / 128;
            const auto dst = 2 * (owner * limit + slots[i]);
            const auto offset = tokens[i] % 128 * 656;
            assert(indices[j] == page && offsets[j] == offset && output[j] == dst);
            queue.push_back({lease.registered_remote_base + (entries - page - 1) * pageBytes + offset,
                             lease.output_base + dst * 656ULL});
        }
        if (prev) assert(prev->words == input);
        if (next) {
            next->expected.clear();
            if (!rejected) {
                next->expected.assign(queue.begin() + issued, queue.end());
                queue.resize(issued);
            }
            outgoing[8] = failed ? UINT64_MAX : next->expected.size();
            if (block == 0x331) outgoing[9] = failed ? UINT64_MAX : (cursor + issued / 128 + 3) % 7;
            unsigned word = 16;
            for (auto pair : next->expected) {
                outgoing[word++] = pair[0];
                outgoing[word++] = pair[1];
            }
            assert(next->words == outgoing);  // Include padding and guards.
        }
        unsigned active = 0;
        const auto owners = ExpectedOwners(workers, queue.size(), block, cursor, !next);
        // Reconstruct each worker's expected reads from logical row order,
        // including partial waves crossing row and query boundaries.
        for (unsigned w = 0; w < workers; ++w) {
            const unsigned header = w * 144, body = stage2 + 8 + w * stride;
            const unsigned sub = body + stride - 144, rem = sub + 104;
            std::vector<uint32_t> list;
            for (unsigned i = 0; i < owners.size(); ++i)
                if (owners[i] == w) list.push_back(i);
            std::fill_n(image + header, 8, 0ULL);
            if (list.empty()) continue;
            ++active;
            const unsigned waves = list.size() / 64, subs = list.size() % 64 / 16, tail = list.size() % 16;
            image[header] = waves > 1 ? uintptr_t(desc + body) : 0;
            image[header + 1] = waves != 0;
            image[header + 2] = subs ? uintptr_t(desc + sub) : 0;
            image[header + 3] = subs != 0;
            image[header + 4] = tail ? uintptr_t(desc + rem) : 0;
            image[header + 5] = tail != 0;
            image[header + 6] = list.size();
            image[header + 7] = uintptr_t(desc + stage2);
            if (failed) std::fill_n(image + header, 8, 0ULL);
            unsigned at = 0;
            auto pairs = [&](unsigned word, unsigned n) {
                while (n--) {
                    const auto pair = queue.at(list.at(at++));
                    image[word++] = pair[1];
                    image[word++] = pair[0];
                }
            };
            for (unsigned k = 0; k < waves; ++k) {
                const auto word = k ? body + (k - 1) * 136 : header + 8;
                pairs(word, 64);
                image[word + 128] = k + 1 < waves;
            }
            for (unsigned k = 0; k < subs; ++k) {
                pairs(sub + 33 * k, 16);
                image[sub + 33 * k + 32] = k + 1 < subs;
            }
            for (unsigned b = 0; tail && b < 4; ++b) {
                const auto n = 1U << b;
                image[rem + 30 + b] = (tail & n) != 0;
                if (tail & n) pairs(rem + 2 * (n - 1), n);
            }
            assert(at == list.size());
        }
        for (unsigned i = packed; i < indices.size(); ++i)
            assert(indices[i] == UINT32_MAX && offsets[i] == UINT32_MAX && output[i] == UINT32_MAX);
        image[stage2] = failed ? 2 : 1;
        if (workers == 7) image[stage2 + 1] = failed ? 0 : block;
        image[words] = 1;
        assert(expected == memory && ready[0] == 1 && ready[1] == status[6]);
        assert(status[0] == kvaf::ccu::kCcuResolveStatusMagic && status[1] == previous + 1);
        assert(status[2] == (failed ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
        assert(status[4] == (failed ? 0U : issued) && status[5] == (failed ? 0U : active));
        if (trace) assert(status[6] && status[7] > status[6]);
        else assert(!status[6] && !status[7]);
        return status[4];
    };
    for (unsigned workers : {4U, 6U, 7U}) {
        stripe(workers, {limit, limit, limit, limit}, true);
        stripe(workers, {0, 0, 0, 0}, false);
        stripe(workers, {1}, false);
        stripe(workers, {63, 2}, false);
        stripe(workers, {254, 0, 257}, true);
        stripe(workers, {641, 990, 662, 660}, false);
        stripe(workers, {63, 65, 0, 315}, true, Fault::LastCommit);
        stripe(workers, {1, 2, 3, 4}, false, Fault::Binding);
        stripe(workers, {2, 0}, true, Fault::Cursor);
    }

    // Replay the real twenty row counts. Keep stale carry contents across
    // all subsequent cases to catch missing zero-count and error updates.
    static_assert(kExportAligned == uint64_t{1} << 60 && kExportCarryWords == 776 && kExportCarryWords7 == 1800);
    std::array<Boundary, 4> carry;
    for (auto& c : carry) c.words.fill(marker);
    const std::vector<std::vector<uint32_t>> real{
        {441, 958, 564, 990}, {565, 1171, 443, 802}, {548, 848, 421, 1013},
        {927, 771, 1036, 537}, {564, 443, 421, 1036}};
    // Seven workers keep every wave in its own lease, including the five
    // different tails. Check aggregate loads in addition to each full image.
    std::array<uint32_t, 7> loads{};
    for (unsigned i = 0; i < real.size(); ++i) {
        stripe(7, real[i], i % 2);
        for (unsigned w = 0; w < loads.size(); ++w) loads[w] += desc[144 * w + 6];
    }
    assert((loads == std::array<uint32_t, 7>{2240, 2240, 2133, 2080, 1966, 1920, 1920}));
    for (unsigned block : {1U, 8U, 17U, 33U, 49U, 305U}) {
        std::array<uint32_t, 7> striped{};
        for (unsigned i = 0; i < real.size(); ++i) {
            stripe(7, real[i], i % 2, Fault::None, nullptr, nullptr, block);
            for (unsigned w = 0; w < striped.size(); ++w) striped[w] += desc[144 * w + 6];
        }
        assert(striped == loads);
        stripe(7, {limit, limit, limit, limit}, true, Fault::None, nullptr, nullptr, block);
        stripe(7, {0, 0, 0, 0}, false, Fault::None, nullptr, nullptr, block);
        stripe(7, {1, 0, 0, 447}, true, Fault::None, nullptr, nullptr, block);
        stripe(7, {1, 64, 0, 0}, false, Fault::None, nullptr, nullptr, block);
        stripe(7, {384, 1, 63, 191}, true, Fault::None, nullptr, nullptr, block);
        stripe(7, real[0], false, Fault::LastCommit, nullptr, nullptr, block);
        stripe(7, real[1], true, Fault::Binding, nullptr, nullptr, block);
        stripe(7, real[2], false, Fault::Cursor, nullptr, nullptr, block);
        stripe(7, real[1], true, Fault::Table, nullptr, nullptr, block);
        // On the fast path, each Q crosses a different lookup boundary.
        stripe(7, {896, 900, 1024, 1028}, false, Fault::None, nullptr, nullptr, block);
        stripe(7, {1, 2, 3}, true, Fault::Order, nullptr, nullptr, block);
        stripe(6, real[0], false, Fault::Order, nullptr, nullptr, block);
    }
    stripe(7, real[0], false, Fault::Order, nullptr, nullptr, 4);
    stripe(7, real[0], false, Fault::UnsupportedCarry, nullptr, &carry[0]);
    // The atomic winner can have entered its VF before another row.
    // Use distinct high and low words and always elect the earliest stamp.
    for (bool badPrefix : {false, true}) {
        auto lease = a;
        lease.worker_count = 7;
        lease.pipeline_prime_waves = 1;
        lease.sequence = 0x504f535400000021ULL;
        lease.desc_hbm_bytes = maxWords * sizeof(uint64_t);
        const uint64_t stamps[] = {0x100000002ULL, 0x300000001ULL, 0x2ffffffffULL, 0x100000001ULL};
        const auto previous = status[1];
        ready.fill(0);
        state.fill(0);
        desc[maxWords] = 0;
        total = UINT32_MAX;
        for (unsigned row = 0; row < 4; ++row) {
            AscendC::Simt::RunHeader([&] {
                post_ccu::CommitAndPublish(&lease, state.data(), ready.data(), row,
                    badPrefix && row == 1, 0, 0, scratch.data(), stamps[row]);
            });
            assert(scratch[0] == (row == 3) && !ready[0] && !desc[maxWords]);
            assert(status[1] == previous + (row == 3));
        }
        assert(ready[1] == stamps[1] && status[6] == stamps[1] && !status[7]);
        assert(status[2] == (badPrefix ? kvaf::ccu::kCcuResolveInternalError : kvaf::ccu::kCcuResolveOk));
        assert(total == (badPrefix ? UINT32_MAX : 0U) && desc[7 * 144 + 1] == (badPrefix ? 0 : 33));
        AscendC::Simt::VF_CALL<post_ccu::StampAndRelease>(
            {32,1,1}, &lease, ready.data(), stamps[1] + 9);
        assert(ready[0] == 1 && desc[maxWords] == 1 && status[7] == stamps[1] + 9);
        if (!badPrefix) {
            // A stale split publisher must never report a merged order.
            ready.fill(0);
            desc[maxWords] = 0;
            RunPostPublish(&lease, state.data(), 4U, ready.data(), uint64_t{0}, true);
            assert(ready[0] && desc[maxWords] && !desc[7 * 144 + 1]);
            assert(status[2] == kvaf::ccu::kCcuResolveInternalError);
        }
    }
    const unsigned sent[] = {2688, 3072, 2688, 3456, 2595}, deferred[] = {265, 174, 316, 131};
    for (unsigned i = 0; i < real.size(); ++i) {
        const auto n = stripe(6, real[i], i % 2, Fault::None,
                              i ? &carry[i - 1] : nullptr, i < 4 ? &carry[i] : nullptr);
        assert(n == sent[i]);
        if (i < 4) assert(carry[i].words[8] == deferred[i]);
    }
    const std::vector<uint32_t> empty(4), full(4, limit);
    // The paired launch has four, six or eight independent 448/896-aligned
    // lists. Reuse all boundary buffers, including a no-miss replay,
    // so stale deferred requests are visible in the descriptor model.
    std::array<Boundary, 7> pairedCarry{};
    for (unsigned block : {0x371U, 0x3b1U}) for (unsigned lists : {4U, 6U, 8U}) {
        const unsigned width = block == 0x371 ? 448 : 896;
        for (unsigned replay = 0; replay < 3; ++replay) {
            uint32_t gathered = 0, sent = 0;
            for (unsigned i = 0; i < lists; ++i) {
                const auto& rows = replay == 1 || i == 2 ? empty : real[(i + replay) % real.size()];
                for (auto count : rows) gathered += count;
                auto next = i + 1 < lists ? &pairedCarry[i] : nullptr;
                sent += stripe(7, rows, i % 2, Fault::None, i ? &pairedCarry[i - 1] : nullptr, next, block);
                assert(sent == (next ? gathered / width * width : gathered));
                if (next) assert(next->words[8] == gathered % width);
            }
        }
    }
    stripe(7, empty, false, Fault::UnsupportedCarry, nullptr, &pairedCarry[0], 0x731);
    stripe(7, empty, true, Fault::UnsupportedCarry, nullptr, nullptr, 0x371);
    // The real four boundaries exercise different carry shapes for each
    // width. Reuse the same buffers, including stale pairs from prior modes.
    struct Window {
        unsigned order, width;
        std::array<unsigned, 5> sent;
        std::array<unsigned, 4> deferred;
    };
    const Window windows[] = {
        {113, 448, {2688, 3136, 2688, 3136, 2851}, {265, 110, 252, 387}},
        {177, 896, {2688, 2688, 2688, 3584, 2851}, {265, 558, 700, 387}},
        {241, 64,  {2944, 2944, 2816, 3328, 2467}, {9, 46, 60, 3}},
        {0x331, 128, {2944, 2944, 2816, 3328, 2467}, {9, 46, 60, 3}}
    };
    for (const auto& window : windows) {
        const bool rotating = window.order == 0x331;
        for (unsigned early : {0U, 256U}) {
            if (rotating && early) continue;
            const unsigned order = window.order + early;
            std::array<uint32_t, 7> aggregate{};
            for (unsigned i = 0; i < real.size(); ++i) {
                const auto n = stripe(7, real[i], (i & 1) != bool(early), Fault::None,
                                      i ? &carry[i - 1] : nullptr, i < 4 ? &carry[i] : nullptr, order);
                assert(n == window.sent[i]);
                if (i < 4) assert(carry[i].words[8] == window.deferred[i]);
                constexpr unsigned nextCursor[] = {5, 3, 0, 1};
                if (i < 4 && rotating) assert(carry[i].words[9] == nextCursor[i]);
                for (unsigned w = 0; w < 7; ++w) {
                    const unsigned logical = rotating ? (w + 3 * i) % 7 : w;
                    aggregate[w] += desc[144 * logical + 6];
                }
            }
            if (window.width == 64)
                assert((aggregate == std::array<uint32_t, 7>{2240, 2240, 2176, 2083, 1920, 1920, 1920}));
            else
                assert((aggregate == std::array<uint32_t, 7>{2112, 2112, 2083, 2048, 2048, 2048, 2048}));
        }
        const unsigned order = window.order, tail = window.width - 1;
        // The largest legal prefix can pass through multiple empty groups
        // unchanged, and can itself be the entire final GET list.
        stripe(7, {0, tail, 0, 0}, true, Fault::None, nullptr, &carry[0], order);
        stripe(7, empty, false, Fault::None, &carry[0], &carry[1], order);
        stripe(7, empty, true, Fault::None, &carry[1], &carry[2], order);
        stripe(7, empty, false, Fault::None, &carry[2], nullptr, order);
        stripe(7, {1, 0, 0, 0}, true, Fault::None, &carry[2], &carry[3], order);
        assert(carry[3].words[8] == 0);
        stripe(7, empty, false, Fault::None, &carry[3], nullptr, order);
        stripe(7, {limit, limit, limit, limit - tail}, true, Fault::None, &carry[0], nullptr, order);
        stripe(7, full, false, Fault::Overflow, &carry[0], nullptr, order);
        stripe(7, full, true, window.width <= 128 ? Fault::None : Fault::Overflow, &carry[0], &carry[1], order);
        if (rotating) {
            // Final list at and just above a complete 896-read round,
            // both with and without a preceding partial physical round.
            for (unsigned cursor : {5U, 6U}) {
                carry[0].words[9] = cursor;
                const unsigned fill = cursor == 5 ? 0 : 768;
                for (unsigned n : {896U, 897U})
                    stripe(7, {fill + n - tail, 0, 0, 0}, true, Fault::None, &carry[0], nullptr, order);
            }
            for (uint64_t bad : {uint64_t(7), uint64_t(1) << 32}) {
                carry[0].words[9] = bad;
                stripe(7, empty, false, Fault::CarryCursor, &carry[0], &carry[1], order);
                stripe(7, empty, true, Fault::Poison, &carry[1], nullptr, order);
            }
            carry[0].words[9] = 3;
        }
        // Reject even a count that fits the allocation but violates this
        // order. Poison propagates through empty lists and releases all gates.
        carry[0].words[8] = window.width;
        stripe(7, empty, false, Fault::CarryCount, &carry[0], &carry[1], order);
        stripe(7, real[0], true, Fault::Poison, &carry[1], &carry[2], order);
        stripe(7, empty, false, Fault::Poison, &carry[2], nullptr, order);
        stripe(7, {16, 0, 0, 0}, true, Fault::None, nullptr, &carry[0], order);
        for (unsigned i = 0; i < 16; ++i) carry[0].words[16 + 2 * i + i % 2] = UINT64_MAX;
        stripe(7, empty, true, Fault::CarryAddress, &carry[0], &carry[1], order);
        stripe(7, real[1], true, Fault::LastCommit, nullptr, &carry[0], order);
        stripe(7, empty, false, Fault::Poison, &carry[0], nullptr, order);
        stripe(7, real[0], true, Fault::UnsupportedCarry, nullptr, nullptr, order);
        stripe(7, empty, false, Fault::None, nullptr, &carry[0], order);
        stripe(7, empty, true, Fault::None, &carry[0], nullptr, order);
    }
    stripe(7, empty, false, Fault::UnsupportedCarry, nullptr, &carry[0], 49);
    stripe(7, empty, false, Fault::Order, nullptr, &carry[0], 289);
    stripe(7, empty, false, Fault::Order, nullptr, &carry[0], 0x231);
    stripe(6, {0, 383, 0, 0}, false, Fault::None, nullptr, &carry[0]);
    stripe(6, empty, true, Fault::None, &carry[0], &carry[1]);
    stripe(6, empty, false, Fault::None, &carry[1], &carry[2]);
    stripe(6, empty, true, Fault::None, &carry[2], nullptr);
    stripe(6, {1, 0, 0, 0}, false, Fault::None, &carry[2], &carry[3]);
    stripe(6, empty, false, Fault::None, &carry[3], nullptr);
    // The final flush must fit the SDK capacity. A full intermediate
    // batch plus 383 incoming would also issue more than 32768 reads.
    stripe(6, full, true, Fault::Overflow, &carry[0], &carry[1]);
    stripe(6, real[1], false, Fault::Poison, &carry[1], &carry[2]);
    stripe(6, empty, true, Fault::Poison, &carry[2], nullptr);
    stripe(6, full, false, Fault::None, nullptr, &carry[0]);
    stripe(6, full, true, Fault::Overflow, &carry[0], nullptr);
    stripe(6, {limit, limit, limit, limit - 128}, false, Fault::None, &carry[0], nullptr);
    stripe(6, real[0], true, Fault::Binding, nullptr, &carry[0]);
    stripe(6, real[1], false, Fault::Poison, &carry[0], nullptr);
    stripe(6, real[0], true, Fault::LastCommit, nullptr, &carry[0]);
    stripe(6, empty, false, Fault::Poison, &carry[0], nullptr);
    stripe(6, empty, false, Fault::None, nullptr, &carry[0]);
    stripe(6, empty, true, Fault::None, &carry[0], nullptr);

    // Single-read paged output. Leave the tail flags for this shape in
    // place while checking that an invalid read never overwrites its pair.
    scratch.fill(0);
    int32_t page = 7;
    assert(!WritePostCcuRow(&a, &gather, tokens.data(), slots.data(), 0, 4,
                            0, 0, 2, &page, 1, local));
    const unsigned pair = 584 + 127 * 136 + 104;
    assert(desc[pair] == a.output_base + 2 * (7 * 128 + slots[0]) * 656ULL);
    assert(desc[pair + 1] == a.registered_remote_base + (entries - 65) * pageBytes + 127 * 656);
    const auto saved = memory;
    auto reject = [&](kvaf::ccu::CcuResolveArgs lease, unsigned count = 1, int32_t* pages = nullptr) {
        scratch.fill(0);
        assert(WritePostCcuRow(&lease, &gather, tokens.data(), slots.data(), 0, 4,
                               0, 0, 2, pages, count, local) == invalid);
        assert(memory == saved);
    };
    page = -1;
    reject(a, 1, &page);
    auto bad = a;
    --bad.desc_hbm_bytes;
    reject(bad);
    bad = a;
    bad.offsets += 4;
    reject(bad, 0);
    bad = a;
    --bad.request_capacity;
    reject(bad);
    bad = a;
    bad.available_table_entries = 64;
    reject(bad);
    bad = a;
    --bad.registered_remote_bytes;
    reject(bad);
    bad = a;
    bad.output_rows = 2 * slots[0];
    reject(bad);
    bad = a;
    bad.output_bytes = (2 * slots[0] + 1) * 656 - 1;
    reject(bad);
    reject(a, limit + 1);
    valid[64] = 0;
    reject(a);
    valid[64] = 1;
    addresses[64] = a.remote_region_base + a.remote_region_length - pageBytes + 1;
    reject(a);
    addresses[64] = a.remote_region_base - 1;
    reject(a);
}
