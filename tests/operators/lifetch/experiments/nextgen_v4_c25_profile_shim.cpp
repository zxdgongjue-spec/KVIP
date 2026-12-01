#include <chrono>
#include <cstdint>

// Include the exact planner translation unit so the profile entry calls the
// same internal geometry(), select_plan(), and pack_mtp() functions.
// This file is test-only and is never added to the production CMake target.
#include "mtp_planner.cpp"

namespace {
using ProfileClock = std::chrono::steady_clock;

inline uint64_t elapsed_ns(ProfileClock::time_point a,
                           ProfileClock::time_point b) {
    return static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(b - a).count());
}
}  // namespace

extern "C" int mtp_plan_profile(const uint32_t* ks,
                               const uint32_t* vis,
                               int mode,
                               MtpPacked* out,
                               uint64_t* timings_ns) {
    if (!out || !timings_ns || mode < 0 || mode > 1) return -1;

    const auto call_begin = ProfileClock::now();

    // Same thread-local lifetime and same workspace type as mtp_plan().
    thread_local PlannerWorkspace workspace;
    thread_local bool busy = false;

    const auto after_tls = ProfileClock::now();

    if (busy) return -3;
    struct BusyReset {
        bool& flag;
        ~BusyReset() { flag = false; }
    };
    busy = true;
    BusyReset reset{busy};

    Geometry g;
    const auto geometry_begin = after_tls;
    if (!geometry(ks, vis, g)) return -1;
    const auto geometry_end = ProfileClock::now();

    select_plan(g, mode == 0, workspace);
    const auto select_end = ProfileClock::now();

    const bool packed = pack_mtp(workspace.choice, g, *out);
    const auto pack_end = ProfileClock::now();
    if (!packed) return -2;

    timings_ns[0] = elapsed_ns(call_begin, after_tls);       // TLS init
    timings_ns[1] = elapsed_ns(geometry_begin, geometry_end);
    timings_ns[2] = elapsed_ns(geometry_end, select_end);   // Planner search
    timings_ns[3] = elapsed_ns(select_end, pack_end);       // MtpPacked output
    timings_ns[4] = elapsed_ns(after_tls, pack_end);        // post-TLS total
    timings_ns[5] = elapsed_ns(call_begin, pack_end);       // full call
    return 0;
}
