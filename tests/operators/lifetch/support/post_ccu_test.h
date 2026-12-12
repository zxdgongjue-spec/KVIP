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
#include "post_ccu.h"

void CheckPostCcu() {
    using namespace lifetchv2;
    constexpr uint32_t limit = 8192, pageBytes = 128 * 656, entries = 8 * 64;
    constexpr uint64_t marker = 0xfeedface5aa5a55aULL;
    constexpr uint32_t invalid = uint32_t(LiduStatus::InvalidTransportAddress);
    constexpr uint32_t rowWords = 127 * 136 + 104 + 40;
    constexpr uint32_t maxWords = 584 + 4 * rowWords;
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
            FinishPostCcu(&a, state.data(), rows, ready.data(), trace, local);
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
