// SPDX-License-Identifier: Apache-2.0
#include <array>
#include <cassert>
#include <cstdint>

#include "launch.cpp"
#include "score_bindings.h"

namespace {
unsigned resets = 0, launches = 0;
void* resetPlan = nullptr;
unsigned reserve = 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2_reset_ready(
    uint32_t, void*, void*, uint32_t, uint32_t, uint32_t, void*, uint32_t, void* gather) {
    resetPlan = gather;
    ++resets;
    return 0;
}

extern "C" uint32_t aclrtlaunch_lifetch_v2(
    uint32_t cubes, void*, void*, void*, void*, uint32_t batch, uint32_t round, uint32_t,
    uint32_t post, void*, void*, void*, void*, void*, uint32_t, uint32_t, uint32_t, void*, uint32_t reserved) {
    assert(resets == launches + 1);
    lifetchv2::RoundSchedule schedule{};
    assert(lifetchv2::MakeRoundSchedule(batch, round, cubes, post, schedule, reserved));
    assert(schedule.ScoreCores(0) == 32);
    assert(schedule.ScoreCores(1) == (reserved == 4 ? 22 : 24));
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
    assert(!resetPlan && reserve == 4);
    assert(!invoke(lifetch_v2_launch_model_fetch, &descriptor, &transport, 4));
    assert(!resetPlan);
    for (const unsigned idle : {4U, 0U}) {
        assert(!invoke(lifetch_v2_launch_model_export, &descriptor, nullptr, idle));
        assert(resetPlan == &descriptor && reserve == idle);
    }
    assert(invoke(lifetch_v2_launch_model_fetch, &descriptor, nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(invoke(lifetch_v2_launch_model_export, nullptr, nullptr, 0) == ACL_ERROR_INVALID_PARAM);
    assert(invoke(lifetch_v2_launch_model_export, &descriptor, &transport, 4) == ACL_ERROR_INVALID_PARAM);
    assert(resets == 4 && launches == 4);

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
}
