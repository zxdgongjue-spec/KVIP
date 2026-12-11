// SPDX-License-Identifier: Apache-2.0
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>

#include "launch.cpp"
#include "score_bindings.h"

namespace {
unsigned resets = 0, launches = 0;
void* resetPlan = nullptr;
unsigned reserve = 0;
unsigned resetFirst = 0, resetRows = 0;
unsigned launchedFirst = 0, launchedEnd = 0;
bool resetIssued = false;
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

// CPU stand-ins for a completed SIMT call. Run lane zero last to test the
// row publication that follows its group barrier. Device ordering is verified
// by the NPU graph replay separately.
#define __simt_vf__
#define __aicore__
#define __gm__
#define __ubuf__
#define LAUNCH_BOUND(n)
inline void asc_threadfence() {}
inline void asc_syncthreads() {}
template<class T> T asc_ldcg(T* p) { return *p; }
template<class T> void asc_stcg(T* p, T v) { *p = v; }
template<class T> T asc_atomic_add(T* p, T v) { auto old = *p; *p += v; return old; }
constexpr int PIPE_ALL = 0;
template<int> void PipeBarrier() {}

namespace AscendC {
template<class T> struct LocalTensor {
    T* data;
    T* GetPhyAddr() const { return data; }
    T GetValue(unsigned i) const { return data[i]; }
};
namespace Simt {
struct Dim3 { unsigned x, y, z; };
unsigned lane;
inline unsigned GetThreadIdx() { return lane; }
template<auto vf, class... Args> void VF_CALL(Dim3 launch, Args... args) {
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

int main() {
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

    using namespace lifetchv2;
    constexpr unsigned batch = 3;
    std::array<uint32_t, batch * kStateWords> state{};
    std::array<uint32_t, 16> scratch{};
    std::array<uint32_t, 3> indices{}, offsets{}, output{};
    uint32_t total = 99, localPrefix = 0;
    uint32_t token[] = {129, 255}, slots[] = {1, 2};
    GatherBindings gather{uintptr_t(indices.data()), uintptr_t(offsets.data()), uintptr_t(output.data()),
                          uintptr_t(&total), 3, 2, 1, 4};
    auto row = [&](unsigned r, unsigned count, unsigned finals, bool single) {
        return BuildFollowerRow(gather, state.data(), token, slots, r, batch,
            r, r * 64, 2, nullptr, count, 0, finals, single ? &localPrefix : nullptr, true,
            AscendC::LocalTensor<uint32_t>{scratch.data()});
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
