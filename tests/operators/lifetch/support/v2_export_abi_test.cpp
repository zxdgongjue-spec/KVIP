// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cstdint>
#include <condition_variable>
#include <mutex>
#include <thread>

#include "launch.cpp"
#include "score_bindings.h"

namespace {
unsigned resets = 0, launches = 0;
void* resetPlan = nullptr;
unsigned reserve = 0;
unsigned resetFirst = 0, resetRows = 0;
unsigned launchedFirst = 0, launchedEnd = 0;
bool resetIssued = false;
bool launchedPerRound = false;
void* resetCountTable = nullptr;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t blocks, void*, void*, uint32_t, uint32_t rows, uint32_t, void*, uint32_t,
    void* gather, uint32_t firstRow, void* countTable) {
    assert(blocks == rows);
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
    uint32_t cubes, void*, void*, void*, void*, uint32_t batch, uint32_t round, uint32_t,
    uint32_t post, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, void*,
    uint32_t reserved, uint32_t firstRound, uint32_t endRound) {
    lifetchv2::RoundSchedule schedule{};
    assert(lifetchv2::MakeRoundSchedule(batch, round, cubes, post, schedule, reserved));
    assert(schedule.ScoreCores(0) == 32);
    assert(schedule.ScoreCores(1) == (reserved == 4 ? 22 : 24));
    launchedPerRound = (endRound & lifetchv2::kPerRoundGather) != 0;
    endRound &= ~lifetchv2::kPerRoundGather;
    assert(firstRound < endRound && endRound <= schedule.RoundCount());
    if (resetCountTable) {
        assert(resetIssued == (firstRound == 0));
        assert(resetFirst == 0 && resetRows == batch);
    } else {
        assert(resetIssued && resetFirst == schedule.FirstRow(firstRound));
        assert(resetRows == schedule.PastLastRow(endRound) - resetFirst);
    }
    resetIssued = false;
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
    void wait() {
        std::unique_lock<std::mutex> lock(mutex_);
        const auto generation = generation_;
        if (++arrived_ == lanes) {
            arrived_ = 0;
            ++generation_;
            cv_.notify_all();
        } else {
            cv_.wait(lock, [&] { return generation_ != generation; });
        }
    }
private:
    std::mutex mutex_;
    std::condition_variable cv_;
    unsigned arrived_{}, generation_{};
};
thread_local LaneBarrier* barrier = nullptr;
thread_local bool runConcurrentLanes = false;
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
template<auto vf, class... Args> void VF_CALL(Dim3 launch, Args... args) {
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
    return pages ? (pages[slot / 128] * 128 + slot % 128) * step : base + uint64_t(slot) * step;
}
#include "follower_gather.h"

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

int main() {
    CheckUnorderedExport();
    CheckPersistentRounds();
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
}
