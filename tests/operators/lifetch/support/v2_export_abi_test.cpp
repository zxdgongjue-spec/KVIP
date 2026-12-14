// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <condition_variable>
#include <initializer_list>
#include <mutex>
#include <thread>

#define LIFETCH_V2_MIX_CCU
#include "launch.cpp"
#include "lidu_plan.h"
#include "score_bindings.h"
#include "hybrid_fifo.h"

namespace {
unsigned resets = 0, launches = 0;
void* resetPlan = nullptr;
unsigned reserve = 0;
unsigned resetFirst = 0, resetRows = 0;
unsigned launchedFirst = 0, launchedEnd = 0, launchedSize = 0;
void* launchedGather = nullptr;
bool resetIssued = false;
bool launchedPerRound = false;
void* resetCountTable = nullptr;
void* resetFetch = nullptr;
void* launchedMix = nullptr;
void* clearArgs = nullptr;
void* clearReady = nullptr;
unsigned clearedRounds = 0;
unsigned combinedResets = 0;
bool hybridReset = false;
unsigned launchedTickets = 0;
unsigned prefillGroups = 0;
void* prefillArgs = nullptr;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_prefill_post(uint32_t blocks, void*, void* mixArgs) {
    prefillGroups = blocks;
    prefillArgs = mixArgs;
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_release_mix_ccu(
    uint32_t blocks, void*, void* mixArgs, void* control) {
    assert(blocks == 1 && mixArgs && control);
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_mix_ccu(
    uint32_t blocks, void*, void* mixArgs, void* ready) {
    clearedRounds = blocks;
    clearArgs = mixArgs;
    clearReady = ready;
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_mix_all(
    uint32_t blocks, void*, void* bindings, void* counts, void* mixArgs, void* ready,
    uint32_t rows, uint32_t rounds, uint32_t history, uint32_t wordsPerRow, uint32_t parts) {
    assert(bindings && counts && mixArgs && ready);
    assert(rounds == rows / 4 && wordsPerRow == 2048);
    hybridReset = parts & lifetchv2::kHybridReset;
    parts &= ~lifetchv2::kHybridReset;
    assert(blocks == rows * parts && !resetIssued);
    if (rows == 20) {
        assert(history == 131328 && parts == 3);
    } else {
        assert((rows == 16 || rows == 24 || rows == 32) && history == 131072);
        assert(parts == (rows == 16 ? 3 : 2));
    }
    resetCountTable = counts;
    resetFirst = 0;
    resetRows = rows;
    resetIssued = true;
    ++combinedResets;
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blocks, void*, void*, uint32_t, uint32_t rows, uint32_t, void* fetch, uint32_t,
    void* gather, uint32_t firstRow, void* countTable) {
    assert(blocks == rows);
    resetFetch = fetch;
    resetFirst = firstRow;
    resetRows = rows;
    resetPlan = gather;
    resetCountTable = countTable;
    resetIssued = true;
    if (countTable) {
        assert(firstRow == 0 && gather == nullptr);
        auto pointers = static_cast<const uint64_t*>(countTable);
        for (unsigned row = 0; row < rows; ++row) {
            if (pointers[row]) *reinterpret_cast<uint32_t*>(pointers[row]) = 0;
        }
    }
    ++resets;
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t cubes, void*, void*, void* gather, void*, uint32_t batch, uint32_t round, uint32_t,
    uint32_t post, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, void* fetch,
    uint32_t reserved, uint32_t firstRound, uint32_t endRound) {
    lifetchv2::RoundSchedule schedule{};
    assert(lifetchv2::MakeRoundSchedule(batch, round, cubes, post, schedule, reserved));
    assert(schedule.ScoreCores(0) == cubes);
    assert(schedule.ScoreCores(1) == cubes - post / 2 - (reserved + 1) / 2);
    launchedTickets = (endRound & lifetchv2::kHybridMask) >> lifetchv2::kHybridShift;
    endRound &= ~lifetchv2::kHybridMask;
    if (launchedTickets) {
        assert(hybridReset && fetch == resetCountTable && gather && round == 2);
        assert(schedule.ScoreCores(1) == 22 && reserved == 4 && post == 16);
    }
    launchedPerRound = (endRound & lifetchv2::kPerRoundGather) != 0;
    launchedMix = (endRound & lifetchv2::kMixCcu) ? fetch : nullptr;
    endRound &= ~(lifetchv2::kPerRoundGather | lifetchv2::kMixCcu);
    assert(firstRound < endRound && endRound <= schedule.RoundCount());
    if (resetCountTable) {
        assert(resetIssued == (firstRound == 0));
        assert(resetFirst == 0 && resetRows == batch);
    } else {
        assert(resetIssued && resetFirst == schedule.FirstRow(firstRound));
        assert(resetRows == schedule.PastLastRow(endRound) - resetFirst);
    }
    resetIssued = false;
    launchedGather = gather;
    launchedSize = round;
    launchedFirst = firstRound;
    launchedEnd = endRound;
    reserve = reserved;
    ++launches;
    return 0;
}

// The ordered calls run the publishing lane last. The unordered cases
// run concurrent writers with real lane barriers and atomic operations.
#define __simt_vf__
#define __aicore__
#define __simt_callee__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(n)
class LaneBarrier {
public:
    static constexpr unsigned lanes = 8;
    explicit LaneBarrier(unsigned groupSize = lanes) : size_(groupSize) {}
    unsigned arrived() {
        std::lock_guard<std::mutex> lock(mutex_);
        return arrived_;
    }
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto generation = generation_;
        if (++arrived_ == size_) {
            arrived_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return generation_ != generation; });
        }
    }
private:
    const unsigned size_;
    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned arrived_{}, generation_{};
};
thread_local LaneBarrier* barrier = nullptr;
thread_local bool runConcurrentLanes = false;
thread_local bool runHeaderLanes = false;
thread_local uint32_t* warpInputs = nullptr;
inline void asc_threadfence() { __atomic_thread_fence(__ATOMIC_SEQ_CST); }
inline void asc_threadfence_block() { asc_threadfence(); }
inline void asc_syncthreads() { if (barrier) barrier->wait(); }
template<class T> T asc_ldcg(T* p) { return __atomic_load_n(p, __ATOMIC_SEQ_CST); }
template<class T> void asc_stcg(T* p, T v) { __atomic_store_n(p, v, __ATOMIC_SEQ_CST); }
template<class T> void asc_stwt(T* p, T v) { asc_stcg(p, v); }
template<class T> T asc_atomic_add(T* p, T v) { return __atomic_fetch_add(p, v, __ATOMIC_SEQ_CST); }
template<class T> T asc_atomic_or(T* p, T v) { return __atomic_fetch_or(p, v, __ATOMIC_SEQ_CST); }
template<class T> T asc_atomic_cas(T* p, T expected, T next) {
    __atomic_compare_exchange_n(p, &expected, next, false, __ATOMIC_SEQ_CST, __ATOMIC_SEQ_CST);
    return expected;
}
constexpr int PIPE_ALL = 0;
template<int> void PipeBarrier() {}

namespace AscendC {
inline uint64_t GetSystemCycle() {
    static std::atomic<uint64_t> ticks{100};
    return ticks.fetch_add(1);
}
template<class T> struct LocalTensor {
    T* data;
    T* GetPhyAddr() const { return data; }
    T GetValue(unsigned i) const { return data[i]; }
};
namespace Simt {
struct Dim3 { unsigned x, y, z; };
thread_local unsigned lane;
inline unsigned GetThreadIdx() { return lane; }
// Both header warps vote on identical immutable prefixes. Use one 64-lane
// rendezvous, including the merged VF's election barrier before the vote.
template<class F> void RunHeader(F body) {
    LaneBarrier rendezvous(64);
    std::array<std::thread, 64> threads;
    uint32_t inputs[64]{};
    for (unsigned i = 0; i < threads.size(); ++i) {
        threads[i] = std::thread([&, i] {
            lane = i;
            barrier = &rendezvous;
            warpInputs = inputs;
            body();
        });
    }
    for (auto& thread : threads) thread.join();
}
template<auto vf, class... Args> void VF_CALL(Dim3 launch, Args... args) {
    if (runHeaderLanes && launch.x == 64) {
        RunHeader([&]{ vf(args...); });
        return;
    }
    if (runConcurrentLanes) {
        // The concurrent cases below have at most eight entries per row. All
        // lanes which write an entry run on their own thread, including lane 0.
        LaneBarrier rendezvous;
        std::array<std::thread, LaneBarrier::lanes> threads;
        for (unsigned i = 0; i < threads.size(); ++i) {
            threads[i] = std::thread([&, i] {
                lane = i;
                barrier = &rendezvous;
                vf(args...);
            });
        }
        for (auto& worker : threads) worker.join();
        return;
    }
    for (unsigned i = launch.x; i; --i) {
        lane = i - 1;
        vf(args...);
    }
}
}
}

constexpr uint32_t kPostWords = lifetchv2::kPostLineWords;
constexpr uint32_t kStateWords = 29 * kPostWords;
uint64_t V2OutputSlot(int32_t* pages, uint32_t slot, uint32_t base, uint32_t step) {
    if (!pages) return base + uint64_t(slot) * step;
    const int32_t page = asc_ldcg(pages + slot / 128);
    return page < 0 ? UINT64_MAX : (uint64_t(page) * 128 + slot % 128) * step;
}
#include "follower_gather.h"
#include "post_ccu_test.h"
#include "post_fast_commit_test.h"
#include "hybrid_pack_test.h"
#include "post_publish_test.h"
#include "prefill_post.h"

void CheckPrefillPost(uint32_t workers) {
    constexpr uint32_t cap = 32768, bytes = 656, page = 128 * bytes, entries = 257;
    constexpr uint64_t marker = 0xfedcba98a1234567ULL;
    const auto layout = lifetch_stripe::Make(workers, cap);
    const uint32_t words = layout.Body(workers);
    std::vector<uint64_t> mem(words + 32, marker);
    auto desc = mem.data() + 8 + ((-uintptr_t(mem.data()) & 63U) / 8U);
    alignas(64) uint64_t status[17]{};
    status[16] = marker;
    std::vector<uint32_t> index(cap), offset(cap), dst(cap);
    std::array<uint64_t, entries> table{};
    std::array<uint8_t, entries> valid{};
    uint32_t count = 0;
    kvaf::ccu::CcuResolveArgs a{};
    a.address_table = uintptr_t(table.data());
    a.valid_table = uintptr_t(valid.data());
    a.indices = uintptr_t(index.data());
    a.offsets = uintptr_t(offset.data());
    a.output_indices = uintptr_t(dst.data());
    a.miss_count = uintptr_t(&count);
    a.output_base = 0x400000000ULL;
    a.output_bytes = cap * bytes;
    a.output_rows = a.request_capacity = cap;
    a.table_capacity = a.available_table_entries = entries;
    a.remote_region_base = 0x100000000ULL;
    a.registered_remote_base = 0x200000000ULL;
    a.registered_remote_bytes = a.remote_region_length = entries * page;
    a.desc_hbm_base = uintptr_t(desc);
    a.desc_hbm_bytes = words * 8;
    a.status_hbm = uintptr_t(status);
    a.token_bytes = bytes;
    a.tokens_per_block = 128;
    a.wave_reads = 64;
    a.worker_count = workers;
    a.pipeline_prime_waves = 1;
    for (uint32_t i = 0; i < entries; ++i) {
        table[i] = a.remote_region_base + (entries - i - 1) * page;
        valid[i] = 1;
    }
    for (uint32_t i = 0; i < cap; ++i) {
        index[i] = i % entries;
        offset[i] = (127 - i % 128) * bytes;
        dst[i] = cap - 1 - i;
    }
    uint64_t sequence = 0;
    auto run = [&](uint32_t n, uint64_t bad = UINT64_MAX, unsigned block = 0) {
        count = n;
        desc[words] = 0;
        std::fill(status + 6, status + 16, marker);
        uint32_t failures[prefill_post::kLanes];
        // The shim runs the publishing lane last, after all other writes.
        AscendC::Simt::VF_CALL<prefill_post::Build>({prefill_post::kLanes,1,1}, &a, failures);
        const uint32_t total = bad == UINT64_MAX ? n : 0;
        assert(status[0] == kvaf::ccu::kCcuResolveStatusMagic && status[1] == ++sequence);
        assert(status[2] == (bad == UINT64_MAX ? 0U : 7U) && status[3] == bad);
        assert(status[4] == total && status[5] == std::min(workers, (total + 63) / 64));
        for (unsigned i = 6; i < 16; ++i) assert(!status[i]);
        assert(desc[-1] == marker && desc[words + 1] == marker && status[16] == marker);
        assert(desc[words] == 1 && desc[workers * 144] == (bad == UINT64_MAX ? 1U : 2U));
        assert(desc[workers * 144 + 1] == (workers == 7 ? block : marker));
        assert(desc[workers * 144 + 2] == marker);
        std::vector<unsigned> counts(workers);
        const auto owners = ExpectedOwners(workers, total, block);
        for (unsigned i = 0; i < total; ++i) {
            const unsigned w = owners[i];
            const unsigned p = layout.Pair(w, desc[w * 144 + 6], counts[w]++);
            assert(desc[p] == a.output_base + dst[i] * bytes);
            assert(desc[p + 1] == a.registered_remote_base + table[index[i]] - a.remote_region_base + offset[i]);
        }
        for (unsigned w = 0; w < workers; ++w) {
            const auto h = desc + w * 144;
            const auto body = desc + layout.Body(w);
            const auto n = counts[w];
            assert(h[0] == (n >= 128 ? uintptr_t(body) : 0) && h[1] == (n >= 64));
            assert(h[2] == (n % 64 >= 16 ? uintptr_t(body + layout.sub) : 0) && h[3] == (n % 64 >= 16));
            assert(h[4] == (n % 16 ? uintptr_t(body + layout.rem) : 0) && h[5] == (n % 16 != 0));
            assert(h[6] == n && h[7] == (n ? uintptr_t(desc + workers * 144) : 0));
        }
    };
    for (uint32_t n : {cap, 14499U, 2953U, 2981U, 2830U, 3271U, 2464U, 0U, 31U}) run(n);
    for (unsigned block : {1U, 8U, 17U, 33U, 49U, 113U, 177U, 241U, 305U, 369U, 433U, 497U}) {
        a.sequence = 0x504f535400000000ULL | block;
        if (workers == 7) {
            for (uint32_t n : {cap, 2953U, 2981U, 2830U, 3271U, 2464U, 0U, 64U, 65U, 127U,
                               191U, 192U, 193U, 447U, 448U, 449U, 512U, 513U, 895U, 896U, 897U,
                               2688U, 3136U, 3584U, 2851U, 2944U, 2816U, 3328U, 2467U})
                run(n, UINT64_MAX, block);
            a.ready_word = 64;
            run(448, 0);
            a.ready_word = 0;
        } else {
            run(448, 0);
        }
        a.sequence = block;
        run(448, 0);
    }
    a.sequence = 0x504f535400000004ULL;
    run(448, 0);
    // Prefill has no cursor and cannot distinguish the terminal group.
    a.sequence = 0x504f535400000331ULL;
    run(448, 0);
    a.sequence |= uint64_t(3) << 16;
    run(448, 0);
    a.sequence = 0;
    run(cap + 1, 0);
    valid[6] = 0;
    run(14499, 6);
    valid[6] = 1;
    offset[1001] = 1;
    offset[1024] = page;
    run(14499, 1001);  // First bad index, even when lane 0 also fails.
    offset[1001] = 0;
    run(14499, 1024);
    offset[1024] = 0;
    index[97] = UINT32_MAX;
    run(14499, 97);
    index[97] = 97;
    dst[9] = cap;
    run(14499, 9);
    dst[9] = cap - 10;
    ++table[0];
    run(14499, 0);
    --table[0];
    a.profile_enabled = 1;
    run(14499, 0);
    a.profile_enabled = 0;
    run(14499);
}

void CheckUnorderedExport() {
    using namespace lifetchv2;
    constexpr unsigned rows = 4, allocated = 20, marker = 0xa5a5a5a5;
    std::array<uint32_t, (rows + 2) * kStateWords> storage;
    auto state = storage.data() + kStateWords;
    std::array<uint32_t, allocated + 2> indices, offsets, dst;
    uint32_t total;
    GatherBindings gather{uintptr_t(indices.data() + 1), uintptr_t(offsets.data() + 1),
                          uintptr_t(dst.data() + 1), uintptr_t(&total), allocated, 1, 0, 16};
    auto reset = [&] {
        storage.fill(marker);
        std::fill(state, state + rows * kStateWords, 0);
        indices.fill(marker);
        offsets.fill(marker);
        dst.fill(marker);
        total = 0;
    };
    auto plan = [&](unsigned row) { return state + row * kStateWords + kGatherPrefixLine * kPostWords; };
    auto run = [&](unsigned row, unsigned count, unsigned groups, uint32_t error = 0,
                   uint64_t* ready = nullptr, bool traced = false) {
        std::array<uint32_t, 8> tokens, slots, scratch{};
        for (unsigned i = 0; i < tokens.size(); ++i) {
            tokens[i] = 128 * row + i;
            slots[i] = 3 + i;
        }
        runConcurrentLanes = true;
        const bool overflow = BuildFollowerRow(gather, state, tokens.data(), slots.data(), row, rows,
            row, row * 100, 1, nullptr, count, error, groups, nullptr, true,
            AscendC::LocalTensor<uint32_t>{scratch.data()}, true);
        FinishExportRound(state, groups, ready, traced, AscendC::LocalTensor<uint32_t>{scratch.data()});
        runConcurrentLanes = false;
        return overflow;
    };
    auto check = [&](const std::array<unsigned, rows>& counts) {
        std::array<unsigned, allocated> written{};
        unsigned sum = 0;
        for (unsigned row = 0; row < rows; ++row) {
            const auto p = plan(row);
            assert(p[ExportState] == ExportReady && p[ExportCount] == counts[row]);
            assert(p[ExportFirst] + counts[row] <= total);
            for (unsigned i = 0; i < counts[row]; ++i) {
                const unsigned pos = p[ExportFirst] + i;
                ++written[pos];
                assert(indices[1 + pos] == row * 17 && offsets[1 + pos] == i * 656);
                assert(dst[1 + pos] == row * 100 + 3 + i);
            }
            sum += counts[row];
        }
        assert(total == sum);
        for (unsigned i = 0; i < total; ++i) assert(written[i] == 1);
        for (unsigned i = 1 + total; i < indices.size(); ++i) {
            assert(indices[i] == marker && offsets[i] == marker && dst[i] == marker);
        }
        assert(indices[0] == marker && offsets[0] == marker && dst[0] == marker);
        for (unsigned i = 0; i < kStateWords; ++i) {
            assert(storage[i] == marker && state[rows * kStateWords + i] == marker);
        }
    };
    // The last logical row publishes first without waiting for row 2.
    const std::array<unsigned, rows> counts{3, 0, 7, 2};
    reset();
    for (unsigned row : {3U, 1U, 2U}) {
        assert(!run(row, counts[row], rows));
        assert(total == 0);
    }
    assert(!run(0, counts[0], rows));
    assert(plan(3)[ExportFirst] == 0 && plan(0)[ExportFirst] == 9);
    check(counts);

    // Independent row leaders contend for one cursor. A group may also
    // write several rows before it signals completion on its final row.
    for (unsigned repeat = 0; repeat < 4; ++repeat) {
        reset();
        std::array<std::thread, 2> leaders;
        for (unsigned group = 0; group < leaders.size(); ++group) {
            leaders[group] = std::thread([&, group] {
                assert(!run(group, counts[group], 0));
                assert(!run(group + 2, counts[group + 2], 2));
            });
        }
        for (auto& leader : leaders) leader.join();
        check(counts);
    }

    reset();
    for (unsigned row : {2U, 3U, 1U, 0U}) assert(!run(row, 0, rows));
    check({0, 0, 0, 0});

    for (bool traced : {false, true}) {
        for (bool failed : {false, true}) {
            reset();
            uint64_t signal[2]{};
            assert(!run(1, 0, rows, 0, signal, traced));
            assert(!run(2, 7, rows, 0, signal, traced));
            assert(!run(3, 2, rows, failed ? 1 : 0, signal, traced));
            assert(!signal[0] && !signal[1] && !total);
            assert(!run(0, 3, rows, 0, signal, traced));
            assert(signal[0] == 1 && (signal[1] != 0) == traced);
            assert(total == (failed ? 0 : 12));
            if (!failed) check(counts);
            else assert(plan(3)[ExportState] == ExportFailed && plan(0)[ExportState] == ExportFailed);
        }
    }

    // Both overflow and an upstream error poison the chunk. Prior committed
    // rows stay inside the reserved storage. Later rows issue no writes.
    for (bool upstream : {false, true}) {
        reset();
        gather.capacity = 3;
        assert(!run(3, 2, rows));
        assert(run(2, 2, rows, upstream ? 1 : 0) == !upstream);
        assert(!run(0, 1, rows) && !run(1, 0, rows));
        assert(total == 0 && plan(3)[ExportState] == ExportReady);
        for (unsigned row : {0U, 1U, 2U}) {
            assert(plan(row)[ExportState] == ExportFailed && !plan(row)[ExportCount]);
        }
        for (unsigned i = 3; i < indices.size(); ++i) {
            assert(indices[i] == marker && offsets[i] == marker && dst[i] == marker);
        }
    }
    // The consumer count is signed int32 even if its unsigned binding
    // claims a larger allocation. Never wrap that limit into the error bit.
    reset();
    gather.capacity = UINT32_MAX;
    state[kGatherControlLine * kPostWords + 1] = INT32_MAX;
    assert(run(0, 1, 1));
    assert(total == 0 && plan(0)[ExportState] == ExportFailed && plan(0)[ExportCount] == 0);
    for (unsigned i = 0; i < indices.size(); ++i) {
        assert(indices[i] == marker && offsets[i] == marker && dst[i] == marker);
    }
}

void CheckPersistentRounds() {
    constexpr unsigned rows = 5, capacity = 4 * 2048, rounds = 3;
    const std::array<unsigned, rows> counts{2048, 2017, 0, 0, 513};
    std::array<uint32_t, rows * kStateWords> state{};
    std::array<std::array<uint32_t, capacity>, rounds> indices{}, offsets{}, dst{};
    std::array<uint64_t, rounds> signal{};
    std::array<uint32_t, rounds> totals{};
    std::array<uint32_t, 2048> tokens{}, slots{};
    for (unsigned i = 0; i < tokens.size(); ++i) tokens[i] = slots[i] = i;
    for (unsigned r = 0; r < rounds; ++r) {
        const unsigned first = 2 * r, n = std::min(2U, rows - first);
        lifetchv2::GatherBindings g{uintptr_t(indices[r].data()), uintptr_t(offsets[r].data()),
            uintptr_t(dst[r].data()), uintptr_t(&totals[r]), capacity, 1, 0, 16};
        auto roundState = state.data() + first * kStateWords;
        uint32_t prefix = 0, total = 0;
        for (unsigned local = 0; local < n; ++local) {
            const unsigned row = first + local;
            uint32_t scratch[8]{};
            AscendC::LocalTensor<uint32_t> work{scratch};
            assert(!BuildFollowerRow(g, roundState, tokens.data(), slots.data(), local, n, row,
                row * 2048, 1, nullptr, counts[row], 0, n, n == 1 ? &prefix : nullptr, true, work));
            FinishExportRound(roundState, n, &signal[r], false, work);
            assert(signal[r] == (local + 1 == n));
            for (unsigned i = 0; i < counts[row]; ++i) {
                assert(indices[r][total + i] == row * 16 + i / 128);
                assert(offsets[r][total + i] == (i % 128) * 656);
                assert(dst[r][total + i] == row * 2048 + i);
            }
            total += counts[row];
        }
        assert(signal[r] == 1 && totals[r] == total);
        for (unsigned future = r + 1; future < rounds; ++future)
            assert(!signal[future] && !totals[future]);
    }
}

// Run the actual ordered publication code with repeated per-round bindings.
// Each list gets a single release, including retained and invalid requests.
void CheckGroupedRounds(std::initializer_list<unsigned> spans, unsigned batch, unsigned groups) {
    using namespace lifetchv2;
    constexpr unsigned maxRows = 20, rounds = 5, capacity = 3 * maxRows;
    struct alignas(128) Signal { uint64_t words[16]; };
    std::array<Signal, rounds> signals{};
    std::array<ExportGatherBindings, rounds> descriptors{};
    std::array<RoundExportBinding, rounds> table{};
    std::array<uint64_t, maxRows> countPointers{};
    std::array<uint32_t, rounds> counts{};
    std::array<std::array<uint32_t, capacity>, rounds> indices{}, offsets{}, outputs{};
    std::array<uint32_t, maxRows * kStateWords> state{};
    uint32_t tokens[]{0, 1, 2}, slots[]{2, 1, 0};
    RoundSchedule schedule{};
    assert(MakeRoundSchedule(batch, 4, 31, 4 * groups, schedule));
    assert(schedule.RoundCount() == rounds);
    unsigned cursor = 0, index = 0;
    for (unsigned span : spans) {
        assert(span && cursor + span <= rounds);
        auto& desc = descriptors[index];
        desc = {{uintptr_t(indices[index].data()), uintptr_t(offsets[index].data()),
                 uintptr_t(outputs[index].data()), uintptr_t(&counts[index]), capacity, 1, 0, 1}, capacity};
        countPointers[4 * cursor] = desc.gather.count;
        for (unsigned r = 0; r < span; ++r)
            table[cursor++] = {uintptr_t(&desc), uintptr_t(signals[index].words)};
        ++index;
    }
    assert(cursor == rounds);
    for (unsigned replay = 0; replay < 3; ++replay) {
        // A fresh replay may reuse old nonzero count storage. Ready flags are
        // cleared before the graph forks and the producer reset owns counts.
        counts.fill(99);
        signals.fill({});
        state.fill(0);
        auto resetBefore = resets, launchBefore = launches;
        int binding = 0;
        assert(!lifetch_v2_launch_model_export_persistent(nullptr, &binding, table.data(), nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 2, batch, 4, 131072, 31, groups * 4,
            nullptr, 0, countPointers.data()));
        assert(resets == resetBefore + 1 && launches == launchBefore + 1 && launchedPerRound);
        assert(launchedFirst == 0 && launchedEnd == rounds && resetRows == batch);
        for (unsigned j = 0; j < rounds; ++j) assert(counts[j] == (j < spans.size() ? 0 : 99));
        unsigned listFirst = 0, listEnd = 0, prefix = 0, total = 0, list = 0;
        for (unsigned r = 0; r < rounds; ++r) {
            const auto first = schedule.FirstRow(r);
            if (first == listEnd) {
                if (r) ++list;
                listFirst = first;
                listEnd = ExportListEndRow(schedule, table.data(), r, rounds);
                assert(listEnd == std::min(batch, first + spans.begin()[list] * 4));
                prefix = total = 0;
            }
            const auto size = listEnd - listFirst, active = std::min(size, groups);
            auto block = state.data() + listFirst * kStateWords;
            auto ready = reinterpret_cast<uint64_t*>(table[r].ready);
            auto& desc = *reinterpret_cast<const ExportGatherBindings*>(table[r].gather);
            const bool poisonList = replay == 2 && list == 0;
            for (unsigned row = first; row < first + schedule.RowCount(r); ++row) {
                const unsigned n = replay == 1 ? 0 : row % 3 + 1;
                const unsigned finals = row + groups >= listEnd ? active : 0;
                const bool failed = poisonList && row == 1;
                uint32_t scratch[8]{};
                AscendC::LocalTensor<uint32_t> work{scratch};
                assert(!BuildFollowerRow(desc.gather, block, tokens, slots, row - listFirst, size, row,
                    row * 3, 1, nullptr, n, failed, finals, active == 1 ? &prefix : nullptr, true, work));
                FinishExportRound(block, finals, ready, replay != 1, work);
                auto plan = state.data() + row * kStateWords + kGatherPrefixLine * kPostWords;
                const bool skip = poisonList && row >= 1;
                assert(plan[ExportState] == (skip ? ExportFailed : ExportReady));
                assert(plan[ExportCount] == (skip ? 0U : n));
                if (!skip) {
                    assert(plan[ExportFirst] == total);
                    for (unsigned i = 0; i < n; ++i) {
                        assert(indices[list][total + i] == row);
                        assert(offsets[list][total + i] == i * 656);
                        assert(outputs[list][total + i] == row * 3 + slots[i]);
                    }
                    total += n;
                }
                const bool done = row + 1 == listEnd;
                assert(ready[0] == done && (ready[1] != 0) == (done && replay != 1));
                assert(counts[list] == (done && !poisonList ? total : 0));
                for (unsigned j = list + 1; j < spans.size(); ++j) assert(!signals[j].words[0] && !counts[j]);
            }
        }
        assert(list + 1 == spans.size());
    }
}

void CheckPreResolvedExport() {
    using namespace lifetchv2;
    constexpr unsigned rows = 3, capacity = 9;
    constexpr uint64_t untouched = 0xabcdef0123456789ULL;
    constexpr uint64_t pageBytes = 128ULL * 656;
    std::array<uint32_t, rows * kStateWords> state{};
    std::array<uint64_t, capacity + 2> blocks{};
    std::array<uint32_t, capacity + 2> packed{};
    std::array<uint64_t, 6> bases{};
    std::array<uint8_t, 6> valid{};
    uint32_t total = 0;
    uint64_t ready[2]{};
    const uint64_t first = uintptr_t(blocks.data() + 1);
    const PreResolvedGatherBindings original{
        {{first, first + 4 * capacity, uintptr_t(packed.data() + 1), uintptr_t(&total), capacity, 1, 0, 2},
         kExportPreResolved | kPackedSlotLimit}, uintptr_t(bases.data()), uintptr_t(valid.data()), bases.size()};
    auto desc = original;
    auto reset = [&] {
        total = 0;
        ready[0] = ready[1] = 0;
        state.fill(0);
        blocks.fill(untouched);
        packed.fill(0xdeadbeef);
        valid.fill(1);
        for (unsigned p = 0; p < bases.size(); ++p) bases[p] = 0x123400000000ULL + p * pageBytes;
        desc = original;
    };
    enum class Failure {
        None, Page, Unavailable, Absent, AddressOverflow, TableEnd, Destination, Slot, Count,
        WrongLayout, Unordered, NonPersistent, AnotherQ, NullValid
    };
    auto submit = [&](unsigned row, unsigned n, Failure failure = Failure::None) {
        uint32_t tokens[]{127, 128, 255}, slots[]{0, 1, 2};
        unsigned outputBase = row == 2 ? kPackedSlotLimit - 3 : row * 16;
        auto binding = desc;
        switch (failure) {
        case Failure::Page: tokens[1] = 256; break;  // Page 2 belongs to the next owner.
        case Failure::Unavailable: valid[1] = 0; break;
        case Failure::Absent: bases[1] = 0; break;
        case Failure::AddressOverflow: bases[1] = UINT64_MAX - pageBytes + 1; break;
        case Failure::TableEnd: binding.tableCapacity = 1; break;
        case Failure::Destination: outputBase = kPackedSlotLimit - 2; break;
        case Failure::Slot: slots[2] = 3; break;
        case Failure::Count: binding.output.gather.capacity = 2; binding.output.gather.offsets = first + 8; break;
        case Failure::WrongLayout: ++binding.output.gather.offsets; break;
        case Failure::Unordered: binding.output.outputCapacity |= kExportUnorderedRows; break;
        case Failure::NullValid: binding.valid = 0; break;
        default: break;
        }
        uint32_t scratch[8]{};
        AscendC::LocalTensor<uint32_t> work{scratch};
        auto plan = PreparePreResolvedRow(&binding, state.data(), tokens, slots, row, row, outputBase, 1,
            nullptr, 3, n, 0, failure != Failure::NonPersistent, work);
        if (failure == Failure::Count) assert(plan.error == static_cast<uint32_t>(LiduStatus::GatherCapacity));
        else if (failure != Failure::None && failure != Failure::AnotherQ)
            assert(plan.error == static_cast<uint32_t>(LiduStatus::InvalidTransportAddress));
        else if (!plan.skip) assert(!plan.error);
        const unsigned finals = row + 2 >= rows ? 2U : 0U;
        const bool failed = plan.skip || plan.error || failure == Failure::AnotherQ;
        AscendC::Simt::VF_CALL<PublishPreResolvedRow>(AscendC::Simt::Dim3{32, 1, 1}, state.data(), row,
            rows, plan.first, n, failed, finals, &total);
        FinishExportRound(state.data(), finals, ready, true, work);
        const auto stamp = state.data() + row * kStateWords + kGatherPrefixLine * kPostWords;
        assert(stamp[ExportState] == (failed ? ExportFailed : ExportReady));
        assert(stamp[ExportCount] == (failed ? 0U : n));
        assert((ready[0] == 1) == (row + 1 == rows) && (ready[1] != 0) == (row + 1 == rows));
        assert(blocks.front() == untouched && blocks.back() == untouched);
        assert(packed.front() == 0xdeadbeef && packed.back() == 0xdeadbeef);
    };
    for (auto failure : {Failure::Page, Failure::Unavailable, Failure::Absent, Failure::AddressOverflow,
                         Failure::TableEnd, Failure::Destination, Failure::Slot, Failure::Count,
                         Failure::WrongLayout, Failure::Unordered, Failure::NonPersistent,
                         Failure::AnotherQ, Failure::NullValid}) {
        reset();
        submit(0, 3, failure);
        submit(1, 3);
        submit(2, 3);
        assert(ready[0] == 1 && total == 0);
    }
    reset();
    for (unsigned row = 0; row < rows; ++row) submit(row, 3);
    assert(total == capacity);
    for (unsigned row = 0; row < rows; ++row) {
        for (unsigned pos = 0; pos < 3; ++pos) {
            const unsigned i = row * 3 + pos + 1;
            assert(blocks[i] == bases[2 * row + (pos != 0)]);
            assert((packed[i] & 127U) == (pos == 1 ? 0 : 127));
            assert((packed[i] >> 7) == (row == 2 ? kPackedSlotLimit - 3 : row * 16) + pos);
        }
    }
    assert(packed[capacity] == UINT32_MAX);
    reset();
    for (unsigned row = 0; row < rows; ++row) submit(row, 0);
    assert(ready[0] == 1 && total == 0 && blocks[1] == untouched);
}

void CheckScoreActiveMask() {
    using namespace lifetchv2;
    RoundSchedule schedule{20, 4, 24, 16, 0};
    for (uint32_t round : {0U, 3U, 4U}) {
        for (uint32_t a : {0U, 2048U, 2049U, 2176U, 131072U}) {
            for (uint32_t b : {1U, 2049U, 2177U, 65536U, 131072U}) {
                const uint32_t lengths[] = {a, b, a, 2175U};
                ScoreRow sorted[4], row;
                const auto total = OrderScoreRows(schedule, round, lengths, sorted);
                for (const auto& ref : sorted) {
                    const auto first = schedule.FirstRow(round);
                    assert(PostRowPrefix4(first, ref.row - first, lengths, row) == total);
                    assert(row.row == ref.row && row.tiles == ref.tiles && row.start == ref.start);
                }
            }
        }
    }
    auto check = [](uint64_t total, uint32_t cores, ScoreRow row, uint32_t bias, uint32_t shift) {
        // Follow the scorer's physical-core assignment independently of Post.
        uint64_t expected = 0;
        for (uint32_t core = 0; core < cores; ++core) {
            const uint32_t cut = (core + shift) % cores;
            if (ScoreBoundary(total, cores, cut, row, bias) != ScoreBoundary(total, cores, cut + 1, row, bias))
                expected |= uint64_t{3} << (2 * core);
        }
        assert(ScoreActiveMask(total, cores, row, bias, shift) == expected);
    };
    // Exhaust all small intervals, including empty rows, exact cuts and
    // total < cores, under both unrotated and wrapped core assignments.
    for (uint32_t cores = 1; cores <= 32; ++cores) {
        for (uint32_t total = 0; total <= 2 * cores + 1; ++total) {
            for (uint32_t start = 0; start <= total; ++start) {
                for (uint32_t end = start; end <= total; ++end) {
                    const ScoreRow row{0, end - start, start};
                    check(total, cores, row, 0, 0);
                    check(total, cores, row, 0, cores - 1);
                }
            }
        }
        for (uint32_t shift = 0; shift < cores; ++shift) {
            check(131072, cores, {0, 4096, 126976}, 0, shift);
            check(131072, cores, {0, 4096, 3001}, 0, shift);
            check(1024, cores, {0, 703, 4}, 1, shift);
            check(UINT32_MAX, cores, {0, 4096, UINT32_MAX - 4096}, 0, shift);
        }
    }
}

void CheckPairedPost() {
    using namespace lifetchv2;
    const unsigned beforeLaunch = launches, beforeClear = combinedResets, beforeReset = resets;
    ScoreBindings score{};
    RoundSchedule clipped{};
    assert(MakeRoundSchedule(2, 4, 32, 16, clipped) && clipped.batchPerRound == 2);
    assert(!clipped.PostLeases(true).paired && clipped.PostLeases(true).Rows(2) == 2);
    for (uint32_t batch : {16U, 24U, 32U}) {
        RoundSchedule schedule{};
        assert(MakeRoundSchedule(batch, 2, 32, 16, schedule));
        const auto leases = schedule.PostLeases(true);
        assert(leases.paired && !schedule.PostLeases(false).paired);
        const uint32_t rounds = schedule.RoundCount(), lists = leases.Index(rounds);
        assert(rounds == batch / 2 && lists == batch / 4);
        assert(schedule.FirstPostVector() == 48 && schedule.FirstFetchVector() == 64);
        assert(schedule.ReadyWord(batch, 0) == batch * 1024);
        std::vector<RoundExportBinding> table(lists);
        std::vector<kvaf::ccu::CcuResolveArgs> mix(lists);
        std::vector<AlignedGatherBindings> gathers(lists);
        std::vector<uint32_t> counts(lists);
        std::vector<uint64_t> pointers(batch);
        alignas(128) std::array<unsigned char, 8 * 256> ready{};
        for (unsigned i = 0; i < lists; ++i) {
            table[i] = {uintptr_t(&gathers[i]), uintptr_t(ready.data() + 256 * i)};
            pointers[4 * i] = uintptr_t(&counts[i]);
        }
        auto invoke = [&](auto launch, void* args, unsigned size, unsigned bs, unsigned post = 16,
                          unsigned cubes = 32, unsigned fetch = 0, void* transport = nullptr) {
            return launch(nullptr, &score, table.data(), nullptr, nullptr, nullptr, nullptr, nullptr,
                nullptr, 0, 0, 2, bs, size, 131072, cubes, post, transport, fetch, pointers.data(), args);
        };
        auto paired = lifetch_v2_launch_model_export_mix_ccu_paired_after_reset;
        auto args = mix.data();
        assert(invoke(lifetch_v2_launch_model_export_mix_ccu_after_reset, args, 2, batch) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, nullptr, 2, batch) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, reinterpret_cast<char*>(args) + 1, 2, batch) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, args, 4, batch) == ACL_ERROR_INVALID_PARAM);
        for (auto bad : {0U, 4U, 15U, 18U, 20U, 23U, 30U, 33U})
            assert(invoke(paired, args, 2, bad) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, args, 2, batch, 8) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, args, 2, batch, 16, 31) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, args, 2, batch, 16, 32, 2) == ACL_ERROR_INVALID_PARAM);
        assert(invoke(paired, args, 2, batch, 16, 32, 0, &score) == ACL_ERROR_INVALID_PARAM);
        for (unsigned replay = 0; replay < 2; ++replay) {
            assert(!lifetch_v2_reset_mix_all(nullptr, &score, pointers.data(), args, ready.data(), batch, 4, 131072, 32));
            assert(!invoke(paired, args, 2, batch));
            assert(launchedMix == args && launchedPerRound && launchedGather == table.data() && !reserve);
            assert(launchedSize == 2 && !launchedFirst && launchedEnd == rounds && resetRows == batch);
        }

        // The first half must also bind the list for lanes 8..15 before
        // they skip their first score round. The same lane appears once
        // per lease, so even the last voter on lease j participates in the
        // mapping join on j+1 before anyone can consume the carry.
        std::vector<unsigned> votes(lists), participants(rounds);
        for (unsigned lane = 0; lane < 16; ++lane) {
            uint32_t listEnd = 0, listFirst = 0;
            const RoundExportBinding* current = nullptr;
            for (unsigned r = 0; r < rounds; ++r) {
                const auto list = leases.Index(r), first = schedule.FirstRow(r), n = schedule.RowCount(r);
                if (first == listEnd) {
                    current = &table.at(list);
                    listFirst = first;
                    listEnd = first + leases.Rows(n);
                }
                const auto local = (lane / 4 + 4 - first % 4) % 4;
                if (local >= n) continue;
                assert(current == &table.at(list) && current->ready == uintptr_t(ready.data() + list * 256));
                assert(listFirst + lane / 4 == first + local && listEnd == listFirst + 4);
                assert((list != 0) == (listFirst != 0) && (list + 1 < lists) == (listEnd < batch));
                assert(!SplitsExportList(table.data(), list, list + 1, lists));
                assert(!(votes.at(list) & (1U << lane)));
                votes[list] |= 1U << lane;
                participants[r] |= 1U << lane;
                for (unsigned a : {0U, 2048U, 2049U, 131072U}) {
                    for (unsigned b : {2048U, 2049U, 2177U, 131072U}) {
                        const unsigned lengths[2] = {a, b};
                        ScoreRow sorted[2], one;
                        const auto total = OrderScoreRows(schedule, r, lengths, sorted);
                        assert(PostRowPrefix<2>(first, local, lengths, one) == total);
                        const auto ref = sorted[sorted[0].row == first + local ? 0 : 1];
                        assert(ref.row == one.row && ref.tiles == one.tiles && ref.start == one.start);
                    }
                }
            }
        }
        for (auto mask : votes) assert(mask == 0xffffU);
        for (unsigned r = 0; r < rounds; ++r) {
            assert(participants[r] == (r % 2 ? 0xff00U : 0xffU));
            assert(schedule.ScoreCores(r) == (r ? 24 : 32));
        }
        table.back().gather = table[lists - 2].gather;
        table.back().ready = table[lists - 2].ready;
        assert(SplitsExportList(table.data(), lists - 1, lists, lists));
        assert(SplitsExportList(table.data(), lists - 2, lists - 1, lists));
    }
    assert(launches == beforeLaunch + 6 && combinedResets == beforeClear + 6 && resets == beforeReset);
}

static void CheckHybridLaunch() {
    uint64_t binding = 0, fetch = 0, args = 0;
    alignas(128) uint64_t ready[32]{};
    lifetchv2::HybridBindings hybrid{uint64_t(&args), uint64_t(ready), 0};
    for (uint32_t n : {16U, 24U, 32U}) {
        const auto launch = [&](uint32_t k, uint32_t lanes, void* f, void* h) {
            return lifetch_v2_launch_model_hybrid_after_reset(nullptr, &binding, h, nullptr, nullptr,
                nullptr, nullptr, nullptr, nullptr, 32, 0, 2, n, 2, 131072, 32, 16, f, lanes, k);
        };
        assert(lifetch_v2_reset_hybrid(nullptr, &binding, &fetch, &args, ready, n, 2, 131072, 32));
        assert(launch(0, 4, &fetch, &hybrid) && launch(6, 4, &fetch, &hybrid));
        assert(launch(1, 2, &fetch, &hybrid) && launch(2, 4, nullptr, &hybrid) && launch(2, 4, &fetch, nullptr));
        for (uint32_t k = 1; k <= 5; ++k) {
            assert(!lifetch_v2_reset_hybrid(nullptr, &binding, &fetch, &args, ready, n, 4, 131072, 32));
            assert(!launch(k, 4, &fetch, &hybrid));
            assert(launchedTickets == k && !launchedPerRound && !launchedMix && launchedEnd == n / 2);
        }
    }
    resetCountTable = nullptr;
    hybridReset = false;
    combinedResets = resets = launches = 0;
}

int main() {
    CheckHybridLaunch();
    CheckScoreActiveMask();
    CheckPostCcu();
    CheckFastCommit();
    CheckHybridPack();
    CheckFastPublish();
    CheckPrefillPost(6);
    CheckPrefillPost(7);
    CheckUnorderedExport();
    CheckPersistentRounds();
    CheckPreResolvedExport();
    for (unsigned batch : {19U, 20U}) {
        for (unsigned groups : {1U, 4U, 5U}) {
            CheckGroupedRounds({1, 1, 1, 1, 1}, batch, groups);
            CheckGroupedRounds({1, 2, 2}, batch, groups);
            CheckGroupedRounds({1, 4}, batch, groups);
            CheckGroupedRounds({2, 3}, batch, groups);
        }
    }
    resets = launches = 0;
    int binding = 0, descriptor = 0, transport = 0;
    auto invoke = [&](auto launch, void* gather, void* fetch, unsigned lanes) {
        return launch(nullptr, &binding, gather, nullptr, nullptr, nullptr, nullptr, nullptr,
            nullptr, 0, 0, 2, 20, 4, 131072, 32, 16, fetch, lanes);
    };
    assert(!invoke(lifetch_v2_launch_model_fetch, nullptr, &transport, 4));
    assert(!resetPlan && reserve == 4 && resetFirst == 0 && resetRows == 20);
    assert(!invoke(lifetch_v2_launch_model_fetch, &descriptor, &transport, 4));
    assert(!resetPlan);
    for (const unsigned idle : {4U, 0U}) {
        assert(!invoke(lifetch_v2_launch_model_export, &descriptor, nullptr, idle));
        assert(resetPlan == &descriptor && reserve == idle && resetFirst == 0 && resetRows == 20);
    }
    assert(invoke(lifetch_v2_launch_model_fetch, &descriptor, nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(invoke(lifetch_v2_launch_model_export, nullptr, nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(invoke(lifetch_v2_launch_model_export, &descriptor, &transport, 4) == ACL_ERROR_INVALID_PARAM);
    assert(resets == 4 && launches == 4);

    auto partition = [&](unsigned batch, unsigned first, unsigned rounds, unsigned reserve = 0) {
        return lifetch_v2_launch_model_export_rounds(nullptr, &binding, &descriptor, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 2, batch, 4, 131072, 32, 16,
            nullptr, reserve, first, rounds);
    };
    // Each reset and mixed-node launch use the full-batch score schedule, while
    // only the chunk's global rows are touched. Include a short final round.
    for (unsigned batch : {19U, 20U}) {
        for (unsigned chunk : {1U, 2U, 3U}) {
            unsigned covered = 0;
            for (unsigned first = 0; first < 5; first += chunk) {
                const unsigned rounds = std::min(chunk, 5 - first);
                assert(!partition(batch, first, rounds));
                assert(resetPlan == &descriptor && resetFirst == covered);
                assert(resetRows == std::min(rounds * 4, batch - covered));
                covered += resetRows;
            }
            assert(covered == batch);
        }
    }
    assert(!partition(20, 2, 2, 4) && reserve == 4 && resetFirst == 8 && resetRows == 8);
    const unsigned validLaunches = launches;
    assert(partition(20, 0, 0) == ACL_ERROR_INVALID_PARAM);
    assert(partition(20, 5, 1) == ACL_ERROR_INVALID_PARAM);
    assert(partition(20, 4, 2) == ACL_ERROR_INVALID_PARAM);
    assert(partition(20, UINT32_MAX, 1) == ACL_ERROR_INVALID_PARAM);
    assert(partition(20, 2, UINT32_MAX) == ACL_ERROR_INVALID_PARAM);
    assert(resets == validLaunches && launches == validLaunches);

    auto graphChunk = [&](unsigned batch, unsigned first, unsigned rounds, void* countPointers,
                          void* gather, void* fetch = nullptr) {
        return lifetch_v2_launch_model_export_chunk(nullptr, &binding, gather, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 2, batch, 4, 131072, 32, 16,
            fetch, 0, first, rounds, countPointers);
    };
    for (unsigned batch : {19U, 20U}) {
        for (unsigned chunk : {1U, 2U}) {
            std::array<uint32_t, 5> counts;
            counts.fill(98);
            std::array<uint64_t, 20> pointers{};
            unsigned chunks = 0;
            for (unsigned row = 0; row < batch; row += chunk * 4)
                pointers[row] = reinterpret_cast<uintptr_t>(&counts[chunks++]);
            for (unsigned replay = 0; replay < 2; ++replay) {
                const unsigned initialResets = resets, initialLaunches = launches;
                for (unsigned i = 0; i < chunks; ++i) {
                    const unsigned first = i * chunk, rounds = std::min(chunk, 5U - first);
                    assert(!graphChunk(batch, first, rounds, pointers.data(), &descriptor));
                    assert(launchedFirst == first && launchedEnd == first + rounds);
                    assert(resetCountTable == pointers.data() && resetRows == batch);
                    assert(resets == initialResets + 1 && launches == initialLaunches + i + 1);
                    for (unsigned j = 0; j < chunks; ++j)
                        assert(counts[j] == (j < i && replay == 0 ? 11 + j : 0));
                    for (unsigned j = chunks; j < counts.size(); ++j) assert(counts[j] == 98);
                    // Simulate MIX count publication. A later chunk must keep the
                    // earlier consumer's live count; a retained replay starts at zero.
                    counts[i] = replay ? 0 : 11 + i;
                }
            }
            const unsigned initialResets = resets, initialLaunches = launches;
            assert(graphChunk(batch, 0, 1, nullptr, &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 0, 1, reinterpret_cast<char*>(pointers.data()) + 1, &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 0, 0, pointers.data(), &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 0, 6, pointers.data(), &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 4, UINT32_MAX, pointers.data(), &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, UINT32_MAX, 1, pointers.data(), &descriptor) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 0, 1, pointers.data(), nullptr) == ACL_ERROR_INVALID_PARAM);
            assert(graphChunk(batch, 0, 1, pointers.data(), &descriptor, &transport) == ACL_ERROR_INVALID_PARAM);
            assert(initialResets == resets && initialLaunches == launches);
        }
    }
    // The same process can still run an independent middle range afterward.
    assert(!partition(20, 2, 1) && resetFirst == 8 && resetRows == 4 && resetCountTable == nullptr);

    // Five logical rounds (one short tail) get independent count resets and
    // remain inside one MIX. Legacy range launches keep their kernel ABI.
    std::array<uint32_t, 5> persistentCounts;
    persistentCounts.fill(77);
    std::array<uint64_t, 19> countPointers{};
    for (unsigned round = 0; round < persistentCounts.size(); ++round)
        countPointers[round * 4] = reinterpret_cast<uintptr_t>(&persistentCounts[round]);
    lifetchv2::RoundExportBinding roundBindings[5]{};
    auto persistent = [&](void* table, void* counts, void* fetch = nullptr) {
        return lifetch_v2_launch_model_export_persistent(nullptr, &binding, table, nullptr, nullptr, nullptr,
            nullptr, nullptr, nullptr, 0, 0, 2, 19, 4, 131072, 32, 16, fetch, 0, counts);
    };
    auto beforeReset = resets, beforeLaunch = launches;
    assert(!launchedPerRound && !persistent(roundBindings, countPointers.data()));
    assert(launchedPerRound && launchedFirst == 0 && launchedEnd == 5);
    assert(resets == beforeReset + 1 && launches == beforeLaunch + 1 && resetRows == 19);
    for (auto count : persistentCounts) assert(count == 0);
    assert(persistent(nullptr, countPointers.data()) == ACL_ERROR_INVALID_PARAM);
    assert(persistent(roundBindings, nullptr) == ACL_ERROR_INVALID_PARAM);
    assert(persistent(reinterpret_cast<char*>(roundBindings) + 1, countPointers.data()) == ACL_ERROR_INVALID_PARAM);
    assert(persistent(roundBindings, reinterpret_cast<char*>(countPointers.data()) + 1) == ACL_ERROR_INVALID_PARAM);
    assert(persistent(roundBindings, countPointers.data(), &transport) == ACL_ERROR_INVALID_PARAM);

    using namespace lifetchv2;
    alignas(128) uint64_t readyLines[32 * 5]{};
    uint64_t mixArgs[24 * 5]{};
    for (unsigned groups : {1U, 5U}) {
        assert(!lifetch_v2_prefill_post(nullptr, mixArgs, groups));
        assert(prefillGroups == groups && prefillArgs == mixArgs);
    }
    for (unsigned groups : {0U, 2U, 4U, 6U})
        assert(lifetch_v2_prefill_post(nullptr, mixArgs, groups) == ACL_ERROR_INVALID_PARAM);
    assert(lifetch_v2_prefill_post(nullptr, nullptr, 5) == ACL_ERROR_INVALID_PARAM);
    assert(lifetch_v2_prefill_post(nullptr, reinterpret_cast<char*>(mixArgs) + 1, 1) == ACL_ERROR_INVALID_PARAM);
    assert(!lifetch_v2_reset_mix_ccu(nullptr, mixArgs, readyLines, 5));
    assert(!lifetch_v2_release_mix_ccu(nullptr, mixArgs, readyLines));
    assert(lifetch_v2_release_mix_ccu(nullptr, nullptr, readyLines) == ACL_ERROR_INVALID_PARAM);
    assert(lifetch_v2_release_mix_ccu(nullptr, mixArgs, readyLines + 1) == ACL_ERROR_INVALID_PARAM);
    assert(clearArgs == mixArgs && clearReady == readyLines && clearedRounds == 5);
    for (unsigned rounds : {0U, 33U})
        assert(lifetch_v2_reset_mix_ccu(nullptr, mixArgs, readyLines, rounds) == ACL_ERROR_INVALID_PARAM);
    assert(lifetch_v2_reset_mix_ccu(nullptr, nullptr, readyLines, 5) == ACL_ERROR_INVALID_PARAM);
    assert(lifetch_v2_reset_mix_ccu(nullptr, mixArgs, readyLines + 1, 5) == ACL_ERROR_INVALID_PARAM);
    auto mixed = [&](void* args, unsigned lanes, void* fetch = nullptr,
                     unsigned rows = 4, unsigned cubes = 32, unsigned post = 16) {
        return lifetch_v2_launch_model_export_mix_ccu(nullptr, &binding, roundBindings, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, 0, 2, 19, rows, 131072, cubes, post, fetch, lanes,
            countPointers.data(), args);
    };
    assert(!launchedMix);
    beforeReset = resets;
    beforeLaunch = launches;
    assert(!mixed(mixArgs, 2));
    assert(launchedMix == mixArgs && launchedPerRound && !resetFetch && reserve == 2 && resetRows == 19);
    assert(mixed(nullptr, 2) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(reinterpret_cast<char*>(mixArgs) + 1, 2) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(mixArgs, 2, &transport) == ACL_ERROR_INVALID_PARAM);
    assert(!mixed(mixArgs, 0));
    assert(launchedMix == mixArgs && launchedPerRound && !resetFetch && !reserve && resetRows == 19);
    assert(mixed(nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(mixArgs, 0, nullptr, 8) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(mixArgs, 0, nullptr, 4, 31) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(mixArgs, 0, nullptr, 4, 32, 12) == ACL_ERROR_INVALID_PARAM);
    assert(mixed(mixArgs, 0, &transport) == ACL_ERROR_INVALID_PARAM);
    for (unsigned lanes : {1U, 4U}) assert(mixed(mixArgs, lanes) == ACL_ERROR_INVALID_PARAM);
    assert(resets == beforeReset + 2 && launches == beforeLaunch + 2);

    // A combined clear before the fork must never be repeated by the MIX.
    ScoreBindings score{};
    std::array<uint64_t, 20> fullCounts{};
    auto clearAll = [&](void* counts, void* ready, unsigned batch, unsigned size, unsigned history) {
        return lifetch_v2_reset_mix_all(nullptr, &score, counts, mixArgs, ready, batch, size, history, 32);
    };
    auto afterReset = [&](void* args, unsigned lanes) {
        return lifetch_v2_launch_model_export_mix_ccu_after_reset(nullptr, &score, roundBindings, nullptr,
            nullptr, nullptr, nullptr, nullptr, nullptr, 0, 0, 2, 20, 4, 131328, 32, 16, nullptr, lanes,
            fullCounts.data(), args);
    };
    assert(clearAll(nullptr, readyLines, 20, 4, 131328) == ACL_ERROR_INVALID_PARAM);
    assert(clearAll(fullCounts.data(), readyLines + 1, 20, 4, 131328) == ACL_ERROR_INVALID_PARAM);
    assert(clearAll(fullCounts.data(), readyLines, 20, 0, 131328) == ACL_ERROR_INVALID_PARAM);
    assert(clearAll(fullCounts.data(), readyLines, 20, 4, 131329) == ACL_ERROR_INVALID_PARAM);
    assert(clearAll(fullCounts.data(), readyLines, 33, 4, 131328) == ACL_ERROR_INVALID_PARAM);
    assert(afterReset(nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(afterReset(mixArgs, 1) == ACL_ERROR_INVALID_PARAM);
    beforeLaunch = launches;
    beforeReset = resets;
    for (unsigned lanes : {0U, 2U}) {
        assert(!clearAll(fullCounts.data(), readyLines, 20, 4, 131328));
        assert(!afterReset(mixArgs, lanes));
        assert(launchedMix == mixArgs && reserve == lanes && launchedPerRound && launchedEnd == 5);
    }
    assert(combinedResets == 2 && launches == beforeLaunch + 2 && resets == beforeReset);

    // Segment 0 resets all rows/counts once. Segment 1 keeps an already
    // published count, including when its final score round is a short tail.
    auto range = [&](uint32_t first, uint32_t n, void* table, void* counts) {
        return lifetch_v2_launch_model_export_persistent_range(nullptr, &binding, table, nullptr, nullptr,
            nullptr, nullptr, nullptr, nullptr, 0, 0, 2, 19, 4, 131072, 31, 16, nullptr, 0, counts, first, n);
    };
    for (unsigned replay = 0; replay < 2; ++replay) {
        persistentCounts.fill(77);
        beforeReset = resets;
        beforeLaunch = launches;
        assert(!range(0, 1, roundBindings, countPointers.data()));
        assert(launchedFirst == 0 && launchedEnd == 1 && launchedPerRound && resetRows == 19);
        for (auto count : persistentCounts) assert(!count);
        persistentCounts[0] = 13;
        assert(!range(1, 4, roundBindings, countPointers.data()));
        assert(launchedFirst == 1 && launchedEnd == 5 && launchedPerRound);
        assert(persistentCounts[0] == 13 && resets == beforeReset + 1 && launches == beforeLaunch + 2);
    }
    beforeReset = resets;
    beforeLaunch = launches;
    for (auto bad : {std::array<unsigned, 2>{0, 0}, {5, 1}, {4, 2}, {1, UINT32_MAX}})
        assert(range(bad[0], bad[1], roundBindings, countPointers.data()) == ACL_ERROR_INVALID_PARAM);
    assert(range(0, 1, nullptr, countPointers.data()) == ACL_ERROR_INVALID_PARAM);
    assert(range(1, 4, roundBindings, nullptr) == ACL_ERROR_INVALID_PARAM);
    assert(range(1, 4, reinterpret_cast<char*>(roundBindings) + 1, countPointers.data()) == ACL_ERROR_INVALID_PARAM);
    assert(range(1, 4, roundBindings, reinterpret_cast<char*>(countPointers.data()) + 1) == ACL_ERROR_INVALID_PARAM);
    assert(resets == beforeReset && launches == beforeLaunch);

    // Three GET lists span five immutable score-round entries. A cut at
    // either interior endpoint must fail, even when the other endpoint is valid.
    RoundExportBinding grouped[5]{{1, 10}, {2, 20}, {2, 20}, {3, 30}, {3, 30}};
    assert(!SplitsExportList(grouped, 0, 1, 5) && !SplitsExportList(grouped, 1, 5, 5));
    assert(!SplitsExportList(grouped, 1, 3, 5) && !SplitsExportList(grouped, 0, 5, 5));
    assert(SplitsExportList(grouped, 0, 2, 5) && SplitsExportList(grouped, 2, 5, 5));
    assert(SplitsExportList(grouped, 1, 4, 5) && SplitsExportList(grouped, 2, 4, 5));
    std::array<uint32_t, 4 * kPostWords> statuses, miss;
    std::array<uint32_t, 4 * kStateWords> rejected;
    statuses.fill(9); miss.fill(9); rejected.fill(9);
    uint32_t failedCount = 9;
    uint64_t failedReady[2]{};
    AscendC::Simt::VF_CALL<FailExportList>({32, 1, 1}, statuses.data(), miss.data(), rejected.data(),
        1U, 3U, &failedCount, failedReady, uint64_t{42});
    assert(failedCount == 0 && failedReady[0] == 1 && failedReady[1] == 42);
    for (unsigned row = 0; row < 4; ++row) {
        const bool cut = row == 1 || row == 2;
        const auto plan = rejected.data() + row * kStateWords + kGatherPrefixLine * kPostWords;
        assert(statuses[row*kPostWords] == (cut ? uint32_t(LiduStatus::SplitExportList) : 9));
        assert(miss[row*kPostWords] == (cut ? 0U : 9U));
        assert(plan[ExportFirst] == (cut ? 0U : 9U) && plan[ExportCount] == (cut ? 0U : 9U));
        assert(plan[ExportState] == (cut ? uint32_t(ExportFailed) : 9U));
    }

    constexpr unsigned batch = 3;
    std::array<uint32_t, batch * kStateWords> state{};
    std::array<uint32_t, 16> scratch{};
    std::array<uint32_t, 3> indices{}, offsets{}, output{};
    uint32_t total = 99, localPrefix = 0;
    uint32_t token[] = {129, 255}, slots[] = {1, 2};
    GatherBindings gather{uintptr_t(indices.data()), uintptr_t(offsets.data()), uintptr_t(output.data()),
                          uintptr_t(&total), 3, 2, 1, 4};
    auto row = [&](unsigned r, unsigned count, unsigned finals, bool single, uint64_t* ready = nullptr) {
        const auto overflow = BuildFollowerRow(gather, state.data(), token, slots, r, batch,
            r, r * 64, 2, nullptr, count, 0, finals, single ? &localPrefix : nullptr, true,
            AscendC::LocalTensor<uint32_t>{scratch.data()});
        FinishExportRound(state.data(), finals, ready, ready != nullptr, AscendC::LocalTensor<uint32_t>{scratch.data()});
        return overflow;
    };
    auto check = [&](unsigned r, unsigned at, unsigned count, ExportRowState ready) {
        auto plan = state.data() + r * kStateWords + kGatherPrefixLine * kPostWords;
        assert(plan[ExportFirst] == at && plan[ExportCount] == count && plan[ExportState] == ready);
    };
    assert(!row(0, 2, 0, false));
    assert(!row(1, 0, 2, false));
    check(1, 2, 0, ExportReady);
    assert(total == 99);  // The other group's final row is still outstanding.
    assert(!row(2, 1, 2, false));
    assert(total == 3);
    check(0, 0, 2, ExportReady);
    check(2, 2, 1, ExportReady);
    assert(indices[0] == 5 && indices[2] == 21 && offsets[0] == 656 && offsets[1] == 127 * 656);
    assert(output[0] == 2 && output[1] == 4 && output[2] == 130);

    // Reuse the allocations for a replay with zero misses, then with overflow.
    state.fill(0); localPrefix = 0;
    for (unsigned r = 0; r < batch; ++r) {
        assert(!row(r, 0, r == batch - 1 ? 1 : 0, true));
        check(r, 0, 0, ExportReady);
    }
    assert(total == 0);

    for (bool single : {true, false}) {
        for (unsigned count : {0U, 1U, 2U}) {
            state.fill(0);
            total = 88;
            localPrefix = 0;
            gather.capacity = 3;
            uint64_t signal[2]{};
            assert(!row(0, count, single ? 0 : 2, single, signal));
            assert(!row(1, 0, 0, single, signal));
            assert(!signal[0] && !signal[1] && total == 88);
            assert(row(2, count, single ? 1 : 2, single, signal) == (count == 2));
            assert(signal[0] == 1 && signal[1] && total == (count == 2 ? 0 : 2 * count));
        }
    }
    state.fill(0); localPrefix = 0; gather.capacity = 1;
    assert(row(0, 2, 0, false));
    assert(!row(1, 0, 2, false));
    assert(!row(2, 1, 2, false));
    check(0, 0, 0, ExportFailed);
    check(2, 0, 0, ExportFailed);
    assert(total == 0);

    // Exercise a nonzero slice with global owner/slot coordinates. Poison the
    // surrounding rows so any dependency on the previous chunk is observable.
    constexpr unsigned fullBatch = 11, firstRow = 3, rowCount = 5, groups = 4;
    constexpr uint32_t sentinel = 0xafffffff;
    std::array<uint32_t, fullBatch * kStateWords> globalState;
    globalState.fill(sentinel);
    auto chunkState = globalState.data() + firstRow * kStateWords;
    gather.capacity = indices.size();
    for (bool retained : {false, true}) {
        std::fill_n(chunkState, rowCount * kStateWords, 0U);
        total = 0;
        unsigned prefix = 0;
        for (unsigned local = 0; local < rowCount; ++local) {
            const unsigned global = firstRow + local;
            const unsigned count = !retained && (local % 2 == 0);
            const unsigned finals = local + groups >= rowCount ? groups : 0;
            assert(!BuildFollowerRow(gather, chunkState, token, slots, local, rowCount, global,
                global * 64, 2, nullptr, count, 0, finals, nullptr, true,
                AscendC::LocalTensor<uint32_t>{scratch.data()}));
            auto plan = globalState.data() + global * kStateWords + kGatherPrefixLine * kPostWords;
            assert(plan[ExportFirst] == prefix && plan[ExportCount] == count && plan[ExportState] == ExportReady);
            if (count) {
                assert(indices[prefix] == (global * 2 + 1) * 4 + 1);
                assert(offsets[prefix] == 656 && output[prefix] == global * 64 + 2);
            }
            prefix += count;
        }
        assert(total == (retained ? 0 : 3));
        for (unsigned row = 0; row < fullBatch; ++row) {
            if (row >= firstRow && row < firstRow + rowCount) continue;
            for (unsigned word = 0; word < kStateWords; ++word)
                assert(globalState[row * kStateWords + word] == sentinel);
        }
    }
    CheckPairedPost();
}
