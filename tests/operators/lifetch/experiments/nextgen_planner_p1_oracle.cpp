// Host-only P1 Oracle. This translation unit includes the production planner
// implementation so the oracle evaluates the exact Plan / Geometry / Cost
// helpers without changing the production API or requiring CANN/NPU headers.
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

#include "../../../../csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/mtp_planner.cpp"
#include "../../../../csrc/operators/lightning_indexer_with_fetch/op_host/nextgen/device_plan.cpp"

namespace {

struct EffectiveResult {
    Plan plan;
    MFeatures features;
    int target = -1;
    int candidate_count = 0;
    double predicted = std::numeric_limits<double>::infinity();
};

struct GeneralResult {
    Plan plan;
    MFeatures f0;
    MFeatures f1;
    int target = -1;
    int cap = -1;
    double estimate_cost = std::numeric_limits<double>::infinity();
    double cost0 = std::numeric_limits<double>::infinity();
    double cost1 = std::numeric_limits<double>::infinity();
    double best_cost = std::numeric_limits<double>::infinity();
    int best_mode = 0;
};

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

std::array<int, C> effective_order(const Geometry& g) {
    std::array<int, C> order{};
    for (int i = 0; i < C; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) {
        return std::make_tuple(-g.ends[a], a) <
               std::make_tuple(-g.ends[b], b);
    });
    return order;
}

bool same_mfeatures(const MFeatures& a, const MFeatures& b) {
    return a.n == b.n && a.active == b.active &&
           a.max_tiles == b.max_tiles &&
           a.total_tiles == b.total_tiles && a.cores == b.cores &&
           a.candidates == b.candidates &&
           a.max_trunks == b.max_trunks &&
           a.max_shards == b.max_shards &&
           a.merge_rows == b.merge_rows && a.loads == b.loads;
}

// Evaluate the same Effective Capacity greedy assignment without constructing
// a full Plan. Only the state used by the greedy tie-break and MTP cost model
// is retained. The final winning Target is rebuilt through production
// effective_capacity() and checked against mf().
bool effective_capacity_summary(const Geometry& g,
                                const std::array<int, C>& order,
                                int target, MFeatures& out) {
    out = MFeatures{};
    std::array<uint32_t, C> load{};
    std::array<int, C> nt{};
    std::array<uint32_t, C> row_shards{};
    std::array<std::array<int, 2>, C> rounds{};

    auto push_summary = [&](int c, uint32_t b, uint32_t group,
                            uint32_t lo, uint32_t hi) {
        if (out.n >= static_cast<uint32_t>(MAX) ||
            c < 0 || c >= C || b >= static_cast<uint32_t>(B) ||
            group >= 2U || lo >= hi) {
            return false;
        }
        const int id = static_cast<int>(b * 2U + group);
        ++out.n;
        ++nt[c];
        const uint32_t shard_count = ++row_shards[id];
        out.max_shards = std::max(out.max_shards, shard_count);

        const int clipped_end =
            std::min(static_cast<int>(hi), g.ends[id]);
        const int work = std::max(0, clipped_end - static_cast<int>(lo));
        if (work > 0) {
            ++out.active;
            load[c] += static_cast<uint32_t>(work);
        }
        for (int lane = 0; lane < 2; ++lane) {
            const int len = std::max(
                0,
                std::min(static_cast<int>(hi) * TILE,
                         static_cast<int>(g.v[2 * id + lane])) -
                    static_cast<int>(lo) * TILE);
            out.candidates += static_cast<uint32_t>(std::min(K, len));
            rounds[c][lane] += ceildiv(len, 8192);
        }
        return true;
    };

    for (int id : order) {
        const int end = g.ends[id];
        const int physical = g.l[id / 2];
        const uint32_t b = static_cast<uint32_t>(id / 2);
        const uint32_t group = static_cast<uint32_t>(id % 2);

        if (end == 0) {
            int c = 0;
            for (int i = 1; i < C; ++i) {
                if (std::make_tuple(load[i], nt[i], i) <
                    std::make_tuple(load[c], nt[c], c)) {
                    c = i;
                }
            }
            if (!push_summary(c, b, group, 0,
                              static_cast<uint32_t>(physical))) {
                return false;
            }
            continue;
        }

        int lo = 0;
        int n = 0;
        uint32_t used = 0;
        while (lo < end) {
            if (n == 8) return false;
            const int rem = end - lo;
            int fit = -1;
            int largest = -1;
            for (int i = 0; i < C; ++i) {
                if (!(used & (uint32_t(1) << i)) &&
                    load[i] < static_cast<uint32_t>(target)) {
                    const int free =
                        target - static_cast<int>(load[i]);
                    if (largest < 0 ||
                        std::make_tuple(-free, nt[i], i) <
                        std::make_tuple(
                            static_cast<int>(load[largest]) - target,
                            nt[largest], largest)) {
                        largest = i;
                    }
                    if (free >= rem &&
                        (fit < 0 ||
                         std::make_tuple(free - rem, nt[i], i) <
                         std::make_tuple(
                             target - static_cast<int>(load[fit]) - rem,
                             nt[fit], fit))) {
                        fit = i;
                    }
                }
            }
            const int c = fit >= 0 ? fit : largest;
            if (c < 0) return false;
            const int take = std::min(
                rem, target - static_cast<int>(load[c]));
            const int next = lo + take;
            const int task_hi = next == end ? physical : next;
            if (take <= 0 ||
                !push_summary(c, b, group,
                              static_cast<uint32_t>(lo),
                              static_cast<uint32_t>(task_hi))) {
                return false;
            }
            lo = next;
            used |= uint32_t(1) << c;
            ++n;
        }
    }

    for (int c = 0; c < C; ++c) {
        out.loads[c] = load[c];
        out.total_tiles += load[c];
        out.cores += load[c] > 0;
        out.max_tiles = std::max(out.max_tiles, load[c]);
        out.max_trunks = std::max(
            out.max_trunks,
            static_cast<uint32_t>(std::max(rounds[c][0], rounds[c][1])));
    }
    for (int id = 0; id < C; ++id) {
        if (row_shards[id] > 1) {
            out.merge_rows += static_cast<uint32_t>(
                (g.v[2 * id] != 0) + (g.v[2 * id + 1] != 0));
        }
    }
    return true;
}

EffectiveResult choose_effective(const Geometry& g, bool exhaustive, bool lower_band = false) {
    std::vector<int> targets;
    if (exhaustive) {
        for (int target = g.lower; target <= g.upper; ++target) {
            targets.push_back(target);
        }
    } else {
        if (lower_band) {
            const int band_upper = std::min(
                g.upper, ceildiv(g.lower * 105, 100));
            for (int target = g.lower; target <= band_upper; ++target) {
                targets.push_back(target);
            }
        }
        constexpr int kPct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
        for (int pct : kPct) {
            const int target = ceildiv(g.lower * pct, 100);
            if (targets.empty() || targets.back() != target) {
                targets.push_back(target);
            }
        }
        if (lower_band) {
            targets.erase(
                std::remove_if(targets.begin(), targets.end(),
                    [&](int target) {
                        return target < g.lower || target > g.upper;
                    }),
                targets.end());
            std::sort(targets.begin(), targets.end());
            targets.erase(std::unique(targets.begin(), targets.end()),
                          targets.end());
        }
    }

    const auto order = effective_order(g);
    std::vector<EffectiveResult> candidates;
    for (int target : targets) {
        Plan p;
        if (!effective_capacity(g, order, target, p)) continue;
        MFeatures f = mf(p, g, true);
        candidates.push_back(
            EffectiveResult{p, f, target, 0, cost(f, g, Effective, 1)});
    }

    if (candidates.empty()) {
        Plan p = base_plan(g.l);
        MFeatures f = mf(p, g, true);
        return EffectiveResult{p, f, -1, 0, cost(f, g, Effective, 1)};
    }

    uint32_t best_max_tiles = std::numeric_limits<uint32_t>::max();
    for (const auto& candidate : candidates) {
        best_max_tiles = std::min(best_max_tiles, candidate.features.max_tiles);
    }

    int selected = -1;
    std::tuple<double, uint32_t, uint32_t, uint32_t, int> best_key{};
    for (int i = 0; i < static_cast<int>(candidates.size()); ++i) {
        const auto& candidate = candidates[i];
        if (100U * candidate.features.max_tiles > 105U * best_max_tiles) {
            continue;
        }
        const auto key = std::make_tuple(
            candidate.predicted,
            candidate.features.n,
            candidate.features.candidates,
            candidate.features.max_tiles,
            candidate.target);
        if (selected < 0 || key < best_key) {
            selected = i;
            best_key = key;
        }
    }
    require(selected >= 0, "Effective selection produced no admissible candidate");
    EffectiveResult result = candidates[selected];
    result.candidate_count = static_cast<int>(candidates.size());
    return result;
}

struct EffectiveSummary {
    bool valid = false;
    int target = -1;
    uint32_t n = 0;
    uint32_t candidates = 0;
    uint32_t max_tiles = 0;
    double predicted = std::numeric_limits<double>::infinity();
};

// Production-shaped reduced search: evaluate one Plan at a time, retain only
// the best summary for each max_tiles value, then rebuild the winning Plan.
// This avoids keeping dozens/hundreds of full Plan objects on the Host stack.
EffectiveResult choose_effective_band_streaming(const Geometry& g) {
    std::vector<int> targets;
    const int band_upper = std::min(g.upper, ceildiv(g.lower * 105, 100));
    for (int target = g.lower; target <= band_upper; ++target) {
        targets.push_back(target);
    }
    constexpr int kPct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
    for (int pct : kPct) {
        const int target = ceildiv(g.lower * pct, 100);
        if (target >= g.lower && target <= g.upper) {
            targets.push_back(target);
        }
    }
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

    const auto order = effective_order(g);
    std::vector<EffectiveSummary> best_by_load(
        static_cast<size_t>(g.upper) + 1U);
    uint32_t best_max_tiles = std::numeric_limits<uint32_t>::max();
    int feasible_count = 0;

    for (int target : targets) {
        Plan p;
        if (!effective_capacity(g, order, target, p)) continue;
        const MFeatures f = mf(p, g, true);
        const double predicted = cost(f, g, Effective, 1);
        require(f.max_tiles < best_by_load.size(),
                "Reduced-band max_tiles exceeds summary table");
        ++feasible_count;
        best_max_tiles = std::min(best_max_tiles, f.max_tiles);

        auto& slot = best_by_load[f.max_tiles];
        const auto key = std::make_tuple(
            predicted, f.n, f.candidates, f.max_tiles, target);
        const auto old_key = std::make_tuple(
            slot.predicted, slot.n, slot.candidates,
            slot.max_tiles, slot.target);
        if (!slot.valid || key < old_key) {
            slot.valid = true;
            slot.target = target;
            slot.n = f.n;
            slot.candidates = f.candidates;
            slot.max_tiles = f.max_tiles;
            slot.predicted = predicted;
        }
    }

    if (feasible_count == 0) {
        Plan p = base_plan(g.l);
        MFeatures f = mf(p, g, true);
        return EffectiveResult{p, f, -1, 0,
                               cost(f, g, Effective, 1)};
    }
    int selected = -1;
    std::tuple<double, uint32_t, uint32_t, uint32_t, int> best_key{};
    for (int load = 0; load < static_cast<int>(best_by_load.size()); ++load) {
        const auto& slot = best_by_load[load];
        if (!slot.valid ||
            100U * slot.max_tiles > 105U * best_max_tiles) {
            continue;
        }
        const auto key = std::make_tuple(
            slot.predicted, slot.n, slot.candidates,
            slot.max_tiles, slot.target);
        if (selected < 0 || key < best_key) {
            selected = load;
            best_key = key;
        }
    }
    require(selected >= 0,
            "Reduced-band selection produced no admissible candidate");

    const int selected_target = best_by_load[selected].target;
    Plan selected_plan;
    require(effective_capacity(g, order, selected_target, selected_plan),
            "Reduced-band winning Target could not be rebuilt");
    MFeatures selected_features = mf(selected_plan, g, true);
    return EffectiveResult{
        selected_plan, selected_features, selected_target,
        feasible_count, cost(selected_features, g, Effective, 1)};
}

struct CostOnlySummary {
    bool valid = false;
    int target = -1;
    uint32_t n = 0;
    uint32_t candidates = 0;
    uint32_t max_tiles = 0;
    uint32_t max_shards = 0;
    uint32_t max_trunks = 0;
    uint32_t merge_rows = 0;
    double predicted = std::numeric_limits<double>::infinity();
};

// Same Reduced Band, but each Target is evaluated by the feature-only greedy
// evaluator. A full Plan is materialized only once, for the winning Target.
EffectiveResult choose_effective_targets_summary(
    const Geometry& g, std::vector<int> targets) {
    targets.erase(
        std::remove_if(targets.begin(), targets.end(),
            [&](int target) {
                return target < g.lower || target > g.upper;
            }),
        targets.end());
    std::sort(targets.begin(), targets.end());
    targets.erase(std::unique(targets.begin(), targets.end()), targets.end());

    constexpr int kMaxHistoryTiles = 524288 / TILE;
    constexpr size_t kMaxTargetSummaries = 256;
    std::array<int, kMaxHistoryTiles + 1> slot_for_load{};
    slot_for_load.fill(-1);
    std::array<CostOnlySummary, kMaxTargetSummaries> summaries{};
    size_t summary_count = 0;
    const auto order = effective_order(g);
    uint32_t best_max_tiles = std::numeric_limits<uint32_t>::max();
    int feasible_count = 0;

    for (int target : targets) {
        MFeatures f;
        if (!effective_capacity_summary(g, order, target, f)) {
            continue;
        }
        require(f.max_tiles <= static_cast<uint32_t>(kMaxHistoryTiles),
                "Feature-only max_tiles exceeds fixed summary map");
        ++feasible_count;
        best_max_tiles = std::min(best_max_tiles, f.max_tiles);

        int slot_index = slot_for_load[f.max_tiles];
        if (slot_index < 0) {
            require(summary_count < summaries.size(),
                    "Feature-only target summary capacity exceeded");
            slot_index = static_cast<int>(summary_count++);
            slot_for_load[f.max_tiles] = slot_index;
        }
        auto& slot = summaries[static_cast<size_t>(slot_index)];
        const double predicted = cost(f, g, Effective, 1);
        const auto key = std::make_tuple(
            predicted, f.n, f.candidates, f.max_tiles, target);
        const auto old_key = std::make_tuple(
            slot.predicted, slot.n, slot.candidates,
            slot.max_tiles, slot.target);
        if (!slot.valid || key < old_key) {
            slot.valid = true;
            slot.target = target;
            slot.n = f.n;
            slot.candidates = f.candidates;
            slot.max_tiles = f.max_tiles;
            slot.max_shards = f.max_shards;
            slot.max_trunks = f.max_trunks;
            slot.merge_rows = f.merge_rows;
            slot.predicted = predicted;
        }
    }

    if (feasible_count == 0) {
        Plan p = base_plan(g.l);
        MFeatures f = mf(p, g, true);
        return EffectiveResult{p, f, -1, 0,
                               cost(f, g, Effective, 1)};
    }

    int selected = -1;
    std::tuple<double, uint32_t, uint32_t, uint32_t, int> best_key{};
    for (size_t i = 0; i < summary_count; ++i) {
        const auto& slot = summaries[i];
        if (!slot.valid ||
            100U * slot.max_tiles > 105U * best_max_tiles) {
            continue;
        }
        const auto key = std::make_tuple(
            slot.predicted, slot.n, slot.candidates,
            slot.max_tiles, slot.target);
        if (selected < 0 || key < best_key) {
            selected = static_cast<int>(i);
            best_key = key;
        }
    }
    require(selected >= 0,
            "Feature-only search selected no admissible candidate");

    const auto& winner = summaries[static_cast<size_t>(selected)];
    Plan selected_plan;
    require(effective_capacity(g, order, winner.target, selected_plan),
            "Feature-only winning Target could not be rebuilt");
    MFeatures selected_features = mf(selected_plan, g, true);
    require(selected_features.n == winner.n &&
                selected_features.candidates == winner.candidates &&
                selected_features.max_tiles == winner.max_tiles &&
                selected_features.max_shards == winner.max_shards &&
                selected_features.max_trunks == winner.max_trunks &&
                selected_features.merge_rows == winner.merge_rows,
            "Feature-only winner differs from rebuilt production Plan");
    return EffectiveResult{
        selected_plan, selected_features, winner.target,
        feasible_count, cost(selected_features, g, Effective, 1)};
}

EffectiveResult choose_effective_band_summary(const Geometry& g) {
    std::vector<int> targets;
    const int band_upper = std::min(g.upper, ceildiv(g.lower * 105, 100));
    for (int target = g.lower; target <= band_upper; ++target) {
        targets.push_back(target);
    }
    constexpr int kPct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
    for (int pct : kPct) {
        targets.push_back(ceildiv(g.lower * pct, 100));
    }
    return choose_effective_targets_summary(g, targets);
}

EffectiveResult choose_effective_grid_summary(const Geometry& g) {
    std::vector<int> targets;
    // Quarter-percent grid from 100% through 105%, plus the legacy coarse
    // ratios outside this interval.
    for (int pct_quarters = 400; pct_quarters <= 420; ++pct_quarters) {
        targets.push_back(ceildiv(g.lower * pct_quarters, 400));
    }
    constexpr int kPct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
    for (int pct : kPct) {
        targets.push_back(ceildiv(g.lower * pct, 100));
    }
    return choose_effective_targets_summary(g, targets);
}

EffectiveResult choose_effective_half_grid_summary(const Geometry& g) {
    std::vector<int> targets;
    // Half-percent grid from 100% through 105%, plus the legacy coarse ratios.
    for (int pct_halves = 200; pct_halves <= 210; ++pct_halves) {
        targets.push_back(ceildiv(g.lower * pct_halves, 200));
    }
    constexpr int kPct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
    for (int pct : kPct) {
        targets.push_back(ceildiv(g.lower * pct, 100));
    }
    return choose_effective_targets_summary(g, targets);
}

Choice select_plan_band(const Geometry& g, bool baseline,
                        int search_mode = 0) {
    Choice out;
    out.p = base_plan(g.l);
    out.f = mf(out.p, g, false);
    out.base = out.predicted = cost(out.f, g, Count, 0);
    if (baseline) return out;

    int scans = 0;
    for (auto v : g.v) scans += ceildiv(static_cast<int>(v), 8192);
    const double optimistic =
        25.28977509043643 +
        0.16685339451843886 * g.lower +
        0.015531602670248825 * (static_cast<double>(sum(g.l)) / B) +
        1.7811570487347388 * ceildiv(scans, B * Q) + 45.0;
    if (out.base - optimistic + 1e-8 <
        std::max(5.0, 0.05 * out.base)) {
        out.gate = 1;
        return out;
    }

    const double required = std::max(5.0, 0.05 * out.base);
    const double split_lower =
        optimistic + 8.100773020100553 + 40.0;
    if (out.base - split_lower + 1e-8 < required) {
        const double count_clip =
            cost(mf(out.p, g, true), g, Count, 1);
        if (out.base - count_clip + 1e-8 < required) {
            out.gate = 1;
            return out;
        }
    }

    auto consider = [&](const Plan& p, int label, int mode) {
        const MFeatures f = mf(p, g, mode != 0);
        const double predicted = cost(f, g, label, mode);
        if (out.base - predicted >= required &&
            predicted < out.predicted) {
            out.p = p;
            out.f = f;
            out.label = label;
            out.mode = mode;
            out.predicted = predicted;
        }
    };

    const auto candidates = generate(g.l, true);
    for (int i = 0; i < candidates.n; ++i) {
        for (int mode : {0, 1}) {
            consider(candidates.p[i], candidates.label[i], mode);
        }
    }
    EffectiveResult effective;
    if (search_mode == 4) {
        effective = choose_effective(g, true);
    } else if (search_mode == 3) {
        effective = choose_effective_half_grid_summary(g);
    } else if (search_mode == 2) {
        effective = choose_effective_grid_summary(g);
    } else if (search_mode == 1) {
        effective = choose_effective_band_summary(g);
    } else {
        effective = choose_effective_band_streaming(g);
    }
    consider(effective.plan, Effective, 1);
    return out;
}

__attribute__((noinline)) int mtp_plan_reduced(
    const uint32_t* key_lengths, const uint32_t* visible,
    int mode, MtpPacked* out) {
    Geometry g;
    if (!out || mode < 0 || mode > 1 ||
        !geometry(key_lengths, visible, g)) {
        return -1;
    }
    const Choice choice = select_plan_band(g, mode == 0);
    return pack_mtp(choice, g, *out) ? 0 : -2;
}

__attribute__((noinline)) int mtp_plan_summary(
    const uint32_t* key_lengths, const uint32_t* visible,
    int mode, MtpPacked* out) {
    Geometry g;
    if (!out || mode < 0 || mode > 1 ||
        !geometry(key_lengths, visible, g)) {
        return -1;
    }
    const Choice choice = select_plan_band(g, mode == 0, 1);
    return pack_mtp(choice, g, *out) ? 0 : -2;
}

__attribute__((noinline)) int mtp_plan_grid(
    const uint32_t* key_lengths, const uint32_t* visible,
    int mode, MtpPacked* out) {
    Geometry g;
    if (!out || mode < 0 || mode > 1 ||
        !geometry(key_lengths, visible, g)) {
        return -1;
    }
    const Choice choice = select_plan_band(g, mode == 0, 2);
    return pack_mtp(choice, g, *out) ? 0 : -2;
}

__attribute__((noinline)) int mtp_plan_half_grid(
    const uint32_t* key_lengths, const uint32_t* visible,
    int mode, MtpPacked* out) {
    Geometry g;
    if (!out || mode < 0 || mode > 1 ||
        !geometry(key_lengths, visible, g)) {
        return -1;
    }
    const Choice choice = select_plan_band(g, mode == 0, 3);
    return pack_mtp(choice, g, *out) ? 0 : -2;
}

struct TimingSummary {
    double p50 = 0.0;
    double p95 = 0.0;
    double p99 = 0.0;
};

template <size_t N, typename Fn>
std::array<TimingSummary, N> benchmark_host_interleaved(
    Fn&& fn, int warmup, int repeats) {
    require(N > 0 && warmup >= 0 && repeats > 0,
            "Invalid interleaved Host benchmark dimensions");
    std::array<std::vector<double>, N> samples;
    for (auto& series : samples) {
        series.reserve(static_cast<size_t>(repeats));
    }

    // Warm up every path while rotating the execution order.
    for (int i = 0; i < warmup; ++i) {
        for (size_t offset = 0; offset < N; ++offset) {
            const size_t index =
                (static_cast<size_t>(i) + offset) % N;
            require(fn(index) == 0,
                    "Interleaved Host benchmark warmup failed");
        }
    }

    // Each round measures every strategy once. Rotate the first strategy so
    // no implementation always benefits from being measured first or last.
    for (int i = 0; i < repeats; ++i) {
        for (size_t offset = 0; offset < N; ++offset) {
            const size_t index =
                (static_cast<size_t>(i) + offset) % N;
            const auto start = std::chrono::steady_clock::now();
            const int rc = fn(index);
            const auto stop = std::chrono::steady_clock::now();
            require(rc == 0,
                    "Interleaved Host benchmark iteration failed");
            samples[index].push_back(
                std::chrono::duration<double, std::micro>(
                    stop - start).count());
        }
    }

    std::array<TimingSummary, N> result{};
    for (size_t i = 0; i < N; ++i) {
        auto& series = samples[i];
        std::sort(series.begin(), series.end());
        const auto percentile = [&](double p) {
            const size_t index = std::min(
                series.size() - 1U,
                static_cast<size_t>(
                    std::ceil(p * static_cast<double>(series.size()))) - 1U);
            return series[index];
        };
        result[i] = TimingSummary{
            percentile(0.50), percentile(0.95), percentile(0.99)};
    }
    return result;
}

// Enumerate every distinct General Plan that the existing cap/percentage
// loops can construct. The production generate() keeps only the minimum
// estimate(features(plan), lengths) candidate; the Oracle retains all of them
// and evaluates them with the actual MTP cost() used by select_plan().
std::vector<GeneralResult> enumerate_general(const Lens& lengths,
                                             const Geometry& g) {
    const Candidates base = generate(lengths, false);
    std::array<Plan, 12> seen{};
    int seen_count = 0;
    std::array<int, 12> attempted_target{};
    std::array<int, 12> attempted_cap{};
    std::array<bool, 12> succeeded{};
    int attempts = 0;

    const int lower = ceildiv(sum(lengths), B);
    const int upper = *std::max_element(lengths.begin(), lengths.end());
    auto ordered = original(lengths);
    std::sort(ordered.begin(), ordered.end(), less_task);

    std::vector<GeneralResult> results;
    for (int cap : {2, 4, 8}) {
        for (int pct : {0, 5, 10, 20}) {
            const int target = std::max(
                ceildiv(lower * (100 + pct), 100),
                ceildiv(upper, cap));
            if (target >= upper) continue;

            bool skip = false;
            for (int j = 0; j < attempts; ++j) {
                if (attempted_target[j] == target &&
                    (succeeded[j] || attempted_cap[j] == cap)) {
                    skip = true;
                    break;
                }
            }
            if (skip) continue;

            Plan p;
            const bool ok = capacity(ordered, target, cap, p);
            require(attempts < 12, "General attempt array overflow");
            attempted_target[attempts] = target;
            attempted_cap[attempts] = cap;
            succeeded[attempts] = ok;
            ++attempts;
            if (!ok || base.contains(p)) continue;

            bool duplicate = false;
            for (int i = 0; i < seen_count; ++i) {
                if (same(seen[i], p)) {
                    duplicate = true;
                    break;
                }
            }
            if (duplicate) continue;

            require(seen_count < 12, "General seen array overflow");
            seen[seen_count++] = p;

            const Features core = features(p);
            const MFeatures f0 = mf(p, g, false);
            const MFeatures f1 = mf(p, g, true);
            const double c0 = cost(f0, g, General, 0);
            const double c1 = cost(f1, g, General, 1);
            const bool mode1 = c1 < c0;
            results.push_back(GeneralResult{
                p, f0, f1, target, cap,
                estimate(core, lengths), c0, c1,
                mode1 ? c1 : c0, mode1 ? 1 : 0});
        }
    }
    return results;
}

bool pack_and_validate(const Plan& plan, const MFeatures& features,
                       int label, int mode, double predicted, double base,
                       const Geometry& g, uint32_t h,
                       const uint32_t* key_lengths,
                       const uint32_t* visible) {
    Choice choice;
    choice.p = plan;
    choice.f = features;
    choice.label = label;
    choice.mode = mode;
    choice.gate = 0;
    choice.predicted = predicted;
    choice.base = base;

    MtpPacked packed{};
    if (!pack_mtp(choice, g, packed)) return false;
    nextgen::DevicePlan image{};
    return nextgen::PackDevicePlan(
        packed, h, key_lengths, visible, image) == 0;
}

void build_visible(const std::array<uint32_t, B>& key_lengths,
                   const std::array<uint32_t, B>& gaps,
                   const std::array<uint32_t, B>& actual_q,
                   std::array<uint32_t, B * Q>& visible) {
    visible.fill(0);
    for (int b = 0; b < B; ++b) {
        for (int q = 0; q < Q; ++q) {
            if (static_cast<uint32_t>(q) < actual_q[b]) {
                visible[b * Q + q] =
                    key_lengths[b] - gaps[b] - actual_q[b] +
                    static_cast<uint32_t>(q) + 1U;
            }
        }
    }
}

void run_known_case(const char* name,
                    const std::array<uint32_t, B>& key_lengths,
                    const std::array<uint32_t, B>& gaps,
                    const std::array<uint32_t, B>& actual_q,
                    int expected_label, uint32_t expected_tasks,
                    double expected_cost) {
    std::array<uint32_t, B * Q> visible{};
    build_visible(key_lengths, gaps, actual_q, visible);
    Geometry g;
    require(geometry(key_lengths.data(), visible.data(), g),
            std::string(name) + ": Geometry rejected known case");

    const Choice choice = select_plan(g, false);
    require(choice.label == expected_label,
            std::string(name) + ": selected label changed");
    require(choice.p.n == static_cast<int>(expected_tasks),
            std::string(name) + ": task count changed");
    require(std::abs(choice.predicted - expected_cost) < 1e-3,
            std::string(name) + ": Planner model drift");
    require(pack_and_validate(
                choice.p, choice.f, choice.label, choice.mode,
                choice.predicted, choice.base, g, 524288,
                key_lengths.data(), visible.data()),
            std::string(name) + ": current plan failed DevicePlan pack");
    std::cout << "P1_BASELINE_PASS " << name
              << " label=" << choice.label
              << " tasks=" << choice.p.n
              << " model=" << std::fixed << std::setprecision(6)
              << choice.predicted << '\n';
}

void run_target_sweep_counterexample() {
    // Valid B16 / Q56-64 MTP geometry with small 0..255-token causal gaps.
    // The existing 9-point Target set selects General; integer Target Sweep
    // finds a lower-cost Effective plan that changes the final strategy.
    constexpr int kTiles[B] = {
        768, 1536, 3072, 768, 4096, 768, 1024, 512,
        1024, 1024, 1024, 3072, 3072, 4096, 2048, 3072};
    constexpr uint32_t kActualQ[B] = {
        4, 4, 4, 3, 3, 3, 3, 4, 3, 3, 3, 4, 4, 4, 4, 4};
    constexpr uint32_t kGaps[B] = {
        128, 255, 0, 0, 255, 255, 0, 255,
        129, 129, 128, 128, 255, 128, 129, 255};

    std::array<uint32_t, B> key_lengths{};
    std::array<uint32_t, B> gaps{};
    std::array<uint32_t, B> actual_q{};
    for (int b = 0; b < B; ++b) {
        key_lengths[b] = static_cast<uint32_t>(kTiles[b] * TILE);
        gaps[b] = kGaps[b];
        actual_q[b] = kActualQ[b];
    }
    std::array<uint32_t, B * Q> visible{};
    build_visible(key_lengths, gaps, actual_q, visible);
    Geometry g;
    require(geometry(key_lengths.data(), visible.data(), g),
            "Target Sweep case: Geometry rejected input");

    const Choice current = select_plan(g, false);
    const EffectiveResult coarse = choose_effective(g, false);
    const EffectiveResult sweep = choose_effective(g, true);
    const EffectiveResult band = choose_effective(g, false, true);
    const EffectiveResult streaming_band =
        choose_effective_band_streaming(g);
    const EffectiveResult summary_band =
        choose_effective_band_summary(g);
    const EffectiveResult grid_band =
        choose_effective_grid_summary(g);
    const EffectiveResult half_grid_band =
        choose_effective_half_grid_summary(g);
    const Choice reduced_choice = select_plan_band(g, false);
    const Choice summary_choice = select_plan_band(g, false, 1);
    const Choice grid_choice = select_plan_band(g, false, 2);
    const Choice half_grid_choice = select_plan_band(g, false, 3);
    const double required = std::max(5.0, 0.05 * current.base);
    const bool sweep_passes_gate =
        current.base - sweep.predicted + 1e-8 >= required;
    const bool changes_selection =
        current.gate == 0 && sweep_passes_gate &&
        sweep.predicted + 1e-8 < current.predicted;

    require(current.label == General,
            "Target Sweep case: expected current General selection");
    require(coarse.target == 1974,
            "Target Sweep case: coarse target changed");
    require(sweep.target == 1952,
            "Target Sweep case: exhaustive target changed");
    require(sweep.predicted + 1e-8 < coarse.predicted,
            "Target Sweep did not improve current Effective candidate");
    require(band.target == sweep.target && same(band.plan, sweep.plan) &&
                std::abs(band.predicted - sweep.predicted) < 1e-8,
            "Lower+5% reduced search differs from exhaustive Target Sweep");
    require(streaming_band.target == sweep.target &&
                same(streaming_band.plan, sweep.plan) &&
                std::abs(streaming_band.predicted - sweep.predicted) < 1e-8,
            "Streaming Reduced Band differs from exhaustive Target Sweep");
    require(summary_band.target == sweep.target &&
                same(summary_band.plan, sweep.plan) &&
                std::abs(summary_band.predicted - sweep.predicted) < 1e-8,
            "Feature-only Reduced Band differs from exhaustive Target Sweep");
    require(grid_band.target == 1955 &&
                grid_band.predicted >= sweep.predicted &&
                grid_band.predicted - sweep.predicted <= 0.6,
            "Quarter-percent grid exceeds fixed-case cost tolerance");
    require(grid_choice.label == Effective &&
                same(grid_choice.p, grid_band.plan) &&
                std::abs(grid_choice.predicted - grid_band.predicted) < 1e-8,
            "Quarter-percent grid full Planner mismatch");
    require(reduced_choice.label == Effective &&
                same(reduced_choice.p, sweep.plan) &&
                std::abs(reduced_choice.predicted - sweep.predicted) < 1e-8,
            "Reduced-band full Planner did not select the sweep winner");
    require(summary_choice.label == Effective &&
                same(summary_choice.p, sweep.plan) &&
                std::abs(summary_choice.predicted - sweep.predicted) < 1e-8,
            "Feature-only full Planner did not select the sweep winner");

    const auto row_order = effective_order(g);
    const int band_upper = std::min(g.upper, ceildiv(g.lower * 105, 100));
    std::vector<int> summary_targets;
    for (int target = g.lower; target <= band_upper; ++target) {
        summary_targets.push_back(target);
    }
    constexpr int kCoarsePct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
    for (int pct : kCoarsePct) {
        summary_targets.push_back(ceildiv(g.lower * pct, 100));
    }
    for (int pct_quarters = 400; pct_quarters <= 420; ++pct_quarters) {
        summary_targets.push_back(ceildiv(g.lower * pct_quarters, 400));
    }
    for (int pct_halves = 200; pct_halves <= 210; ++pct_halves) {
        summary_targets.push_back(ceildiv(g.lower * pct_halves, 200));
    }
    std::sort(summary_targets.begin(), summary_targets.end());
    summary_targets.erase(
        std::remove_if(summary_targets.begin(), summary_targets.end(),
            [&](int target) { return target < g.lower || target > g.upper; }),
        summary_targets.end());
    summary_targets.erase(
        std::unique(summary_targets.begin(), summary_targets.end()),
        summary_targets.end());
    int summary_parity_targets = 0;
    for (int target : summary_targets) {
        Plan reference_plan;
        const bool reference_ok =
            effective_capacity(g, row_order, target, reference_plan);
        MFeatures reference_features;
        if (reference_ok) reference_features = mf(reference_plan, g, true);
        MFeatures summary_features;
        const bool summary_ok =
            effective_capacity_summary(g, row_order, target,
                                       summary_features);
        require(reference_ok == summary_ok,
                "Feature-only evaluator feasibility mismatch");
        if (reference_ok) {
            require(same_mfeatures(reference_features, summary_features),
                    "Feature-only evaluator MFeatures mismatch");
        }
        ++summary_parity_targets;
    }
    require(summary_parity_targets == static_cast<int>(summary_targets.size()),
            "Feature-only parity did not cover all search targets");
    require(changes_selection,
            "Target Sweep did not change final strategy in counterexample");
    require(pack_and_validate(
                sweep.plan, sweep.features, Effective, 1,
                sweep.predicted, current.base, g, 524288,
                key_lengths.data(), visible.data()),
            "Target Sweep candidate failed DevicePlan pack");
    require(pack_and_validate(
                band.plan, band.features, Effective, 1,
                band.predicted, current.base, g, 524288,
                key_lengths.data(), visible.data()),
            "Reduced-band candidate failed DevicePlan pack");
    require(pack_and_validate(
                summary_band.plan, summary_band.features, Effective, 1,
                summary_band.predicted, current.base, g, 524288,
                key_lengths.data(), visible.data()),
            "Feature-only candidate failed DevicePlan pack");
    require(pack_and_validate(
                grid_band.plan, grid_band.features, Effective, 1,
                grid_band.predicted, current.base, g, 524288,
                key_lengths.data(), visible.data()),
            "Quarter-percent grid candidate failed DevicePlan pack");
    require(pack_and_validate(
                half_grid_band.plan, half_grid_band.features, Effective, 1,
                half_grid_band.predicted, current.base, g, 524288,
                key_lengths.data(), visible.data()),
            "Half-percent grid candidate failed DevicePlan pack");

    MtpPacked current_packed{};
    MtpPacked reduced_packed{};
    MtpPacked summary_packed{};
    MtpPacked grid_packed{};
    MtpPacked half_grid_packed{};
    require(mtp_plan(key_lengths.data(), visible.data(), 1,
                     &current_packed) == 0,
            "Production mtp_plan failed on target-sweep case");
    require(mtp_plan_reduced(key_lengths.data(), visible.data(), 1,
                             &reduced_packed) == 0,
            "Reduced-band mtp_plan failed on target-sweep case");
    require(mtp_plan_summary(key_lengths.data(), visible.data(), 1,
                             &summary_packed) == 0,
            "Feature-only mtp_plan failed on target-sweep case");
    require(mtp_plan_grid(key_lengths.data(), visible.data(), 1,
                          &grid_packed) == 0,
            "Quarter-percent grid mtp_plan failed on target-sweep case");
    require(mtp_plan_half_grid(key_lengths.data(), visible.data(), 1,
                               &half_grid_packed) == 0,
            "Half-percent grid mtp_plan failed on target-sweep case");
    require(current_packed.label == static_cast<uint32_t>(current.label),
            "Production mtp_plan output label mismatch");
    require(reduced_packed.label == Effective &&
                reduced_packed.n == static_cast<uint32_t>(sweep.plan.n) &&
                std::abs(reduced_packed.predicted - sweep.predicted) < 1e-8,
            "Reduced-band mtp_plan output mismatch");
    require(summary_packed.label == Effective &&
                summary_packed.n == static_cast<uint32_t>(sweep.plan.n) &&
                std::abs(summary_packed.predicted - sweep.predicted) < 1e-8,
            "Feature-only mtp_plan output mismatch");
    require(grid_packed.label == Effective &&
                grid_packed.n == static_cast<uint32_t>(grid_band.plan.n) &&
                std::abs(grid_packed.predicted - grid_band.predicted) < 1e-8,
            "Quarter-percent grid mtp_plan output mismatch");
    require(half_grid_packed.label == static_cast<uint32_t>(half_grid_choice.label) &&
                half_grid_packed.n == static_cast<uint32_t>(half_grid_choice.p.n) &&
                std::abs(half_grid_packed.predicted - half_grid_choice.predicted) < 1e-8,
            "Half-percent grid mtp_plan output mismatch");

    const auto timings = benchmark_host_interleaved<5>(
        [&](size_t index) {
            switch (index) {
                case 0:
                    return mtp_plan(key_lengths.data(), visible.data(), 1,
                                    &current_packed);
                case 1:
                    return mtp_plan_reduced(key_lengths.data(), visible.data(), 1,
                                            &reduced_packed);
                case 2:
                    return mtp_plan_summary(key_lengths.data(), visible.data(), 1,
                                             &summary_packed);
                case 3:
                    return mtp_plan_grid(key_lengths.data(), visible.data(), 1,
                                         &grid_packed);
                case 4:
                    return mtp_plan_half_grid(key_lengths.data(), visible.data(), 1,
                                              &half_grid_packed);
                default:
                    return -1;
            }
        }, 10, 100);
    const TimingSummary& current_timing = timings[0];
    const TimingSummary& reduced_timing = timings[1];
    const TimingSummary& summary_timing = timings[2];
    const TimingSummary& grid_timing = timings[3];
    const TimingSummary& half_grid_timing = timings[4];
    std::cout << "P1_HOST_BENCHMARK_PASS"
              << " samples=100 warmup=10 benchmark=interleaved_rotating_order"
              << " current_p50_us=" << std::fixed << std::setprecision(3)
              << current_timing.p50
              << " current_p95_us=" << current_timing.p95
              << " current_p99_us=" << current_timing.p99
              << " reduced_p50_us=" << reduced_timing.p50
              << " reduced_p95_us=" << reduced_timing.p95
              << " reduced_p99_us=" << reduced_timing.p99
              << " summary_p50_us=" << summary_timing.p50
              << " summary_p95_us=" << summary_timing.p95
              << " summary_p99_us=" << summary_timing.p99
              << " grid_p50_us=" << grid_timing.p50
              << " grid_p95_us=" << grid_timing.p95
              << " grid_p99_us=" << grid_timing.p99
              << " half_grid_p50_us=" << half_grid_timing.p50
              << " half_grid_p95_us=" << half_grid_timing.p95
              << " half_grid_p99_us=" << half_grid_timing.p99
              << " host=execution_environment"
              << '\n';

    std::cout << "P1_TARGET_SWEEP_PASS"
              << " lower=" << g.lower
              << " upper=" << g.upper
              << " coarse_target=" << coarse.target
              << " coarse_cost=" << std::fixed << std::setprecision(6)
              << coarse.predicted
              << " sweep_target=" << sweep.target
              << " sweep_cost=" << sweep.predicted
              << " reduced_target=" << band.target
              << " streaming_target=" << streaming_band.target
              << " summary_target=" << summary_band.target
              << " grid_target=" << grid_band.target
              << " reduced_feasible_candidates=" << streaming_band.candidate_count
              << " summary_feasible_candidates=" << summary_band.candidate_count
              << " grid_feasible_candidates=" << grid_band.candidate_count
              << " half_grid_target=" << half_grid_band.target
              << " half_grid_cost=" << half_grid_band.predicted
              << " half_grid_regret=" << (half_grid_band.predicted - sweep.predicted)
              << " half_grid_feasible_candidates=" << half_grid_band.candidate_count
              << " full_feasible_candidates=" << sweep.candidate_count
              << " summary_parity_targets=" << summary_parity_targets
              << " grid_cost=" << grid_band.predicted
              << " grid_regret=" << (grid_band.predicted - sweep.predicted)
              << " delta=" << (coarse.predicted - sweep.predicted)
              << " current_label=" << current.label
              << " current_cost=" << current.predicted
              << " reduced_label=" << reduced_choice.label
              << " summary_label=" << summary_choice.label
              << " grid_label=" << grid_choice.label
              << " half_grid_label=" << half_grid_choice.label
              << " sweep_changes_selection=" << (changes_selection ? 1 : 0)
              << " tasks=" << sweep.plan.n
              << " max_tiles=" << sweep.features.max_tiles
              << '\n';
}


void run_target_grid_holdout_matrix() {
    constexpr int kCases = 12;
    constexpr int kGapValues[] = {0, 1, 127, 128, 129, 255, 256};
    constexpr int kRandomTileValues[] = {
        19, 32, 64, 128, 256, 512, 1024, 2048, 4096};
    std::mt19937 rng(0x20261202U);

    int grid_strategy_matches = 0;
    int half_grid_strategy_matches = 0;
    int summary_parity_total = 0;
    double max_abs_grid_cost_delta = 0.0;
    double max_abs_half_grid_cost_delta = 0.0;

    for (int case_id = 0; case_id < kCases; ++case_id) {
        std::array<uint32_t, B> key_lengths{};
        std::array<uint32_t, B> gaps{};
        std::array<uint32_t, B> actual_q{};
        std::array<uint32_t, B * Q> visible{};

        // Q2 empty-group cases are included while keeping the production
        // Geometry contract: every request has >=2 valid queries and the
        // batch has 56..64 valid queries in total.
        const int q2_count = case_id % 5;
        const int q3_count =
            (case_id * 3 + 1) % (9 - 2 * q2_count);
        for (int b = 0; b < B; ++b) {
            const int qn = b < q2_count ? 2 :
                (b < q2_count + q3_count ? 3 : 4);
            actual_q[b] = static_cast<uint32_t>(qn);

            int tiles = 0;
            switch (case_id) {
                case 0: tiles = 17; break;                         // short boundary
                case 1: tiles = 19; break;                         // first gap-safe length
                case 2: tiles = b < 2 ? 4096 : 512; break;         // 2 long + 14 short
                case 3: tiles = b < 8 ? 4096 : 1024; break;        // 8 long + 8 short
                case 4: tiles = b == 0 ? 4096 : 256; break;        // 1 long + 15 short
                case 5: tiles = b < 4 ? 2048 : 512; break;         // 4 long + 12 short
                case 6: tiles = b < 8 ? 1024 : 256; break;         // medium / short
                case 7: tiles = b % 4 == 0 ? 4096 :
                                (b % 4 == 1 ? 2048 :
                                 (b % 4 == 2 ? 512 : 128)); break;
                case 8: tiles = kRandomTileValues[rng() %
                                      (sizeof(kRandomTileValues) /
                                       sizeof(kRandomTileValues[0]))]; break;
                case 9: tiles = b < 2 ? 3072 : (b < 8 ? 1024 : 256); break;
                case 10: tiles = b % 3 == 0 ? 4096 :
                                 (b % 3 == 1 ? 256 : 1024); break;
                default: tiles = b < 4 ? 4096 : (b < 12 ? 512 : 64); break;
            }
            key_lengths[b] = static_cast<uint32_t>(tiles * TILE);

            uint32_t gap = case_id == 0 ? 0U :
                static_cast<uint32_t>(
                    kGapValues[(b + case_id * 2) %
                               (sizeof(kGapValues) / sizeof(kGapValues[0]))]);
            const uint32_t min_visible =
                static_cast<uint32_t>(K) + actual_q[b] - 1U;
            if (key_lengths[b] < min_visible + gap) gap = 0;
            gaps[b] = gap;
        }

        build_visible(key_lengths, gaps, actual_q, visible);
        Geometry g;
        require(geometry(key_lengths.data(), visible.data(), g),
                "Holdout matrix: generated invalid Geometry");

        const Choice full_choice = select_plan_band(g, false, 4);
        const Choice grid_choice = select_plan_band(g, false, 2);
        const Choice half_grid_choice = select_plan_band(g, false, 3);
        const EffectiveResult grid_effective =
            choose_effective_grid_summary(g);
        const EffectiveResult half_grid_effective =
            choose_effective_half_grid_summary(g);

        const auto order = effective_order(g);
        std::vector<int> targets;
        for (int pct_quarters = 400; pct_quarters <= 420; ++pct_quarters) {
            targets.push_back(ceildiv(g.lower * pct_quarters, 400));
        }
        for (int pct_halves = 200; pct_halves <= 210; ++pct_halves) {
            targets.push_back(ceildiv(g.lower * pct_halves, 200));
        }
        constexpr int kCoarsePct[] = {100, 102, 105, 110, 115, 120, 130, 150, 200};
        for (int pct : kCoarsePct) {
            targets.push_back(ceildiv(g.lower * pct, 100));
        }
        std::sort(targets.begin(), targets.end());
        targets.erase(
            std::remove_if(targets.begin(), targets.end(),
                [&](int target) {
                    return target < g.lower || target > g.upper;
                }),
            targets.end());
        targets.erase(std::unique(targets.begin(), targets.end()),
                      targets.end());

        int case_parity = 0;
        for (int target : targets) {
            Plan reference_plan;
            const bool reference_ok =
                effective_capacity(g, order, target, reference_plan);
            MFeatures reference_features;
            if (reference_ok) {
                reference_features = mf(reference_plan, g, true);
            }
            MFeatures summary_features;
            const bool summary_ok =
                effective_capacity_summary(g, order, target,
                                           summary_features);
            require(reference_ok == summary_ok,
                    "Holdout matrix: feature-only feasibility mismatch");
            if (reference_ok) {
                require(same_mfeatures(reference_features, summary_features),
                        "Holdout matrix: feature-only MFeatures mismatch");
            }
            ++case_parity;
        }
        summary_parity_total += case_parity;

        require(pack_and_validate(
                    full_choice.p, full_choice.f, full_choice.label,
                    full_choice.mode, full_choice.predicted, full_choice.base,
                    g, 524288, key_lengths.data(), visible.data()),
                "Holdout matrix: Full Sweep selected Plan failed DevicePlan pack");
        require(pack_and_validate(
                    grid_effective.plan, grid_effective.features, Effective, 1,
                    grid_effective.predicted, full_choice.base, g, 524288,
                    key_lengths.data(), visible.data()),
                "Holdout matrix: quarter-grid Effective Plan failed DevicePlan pack");
        require(pack_and_validate(
                    half_grid_effective.plan, half_grid_effective.features,
                    Effective, 1, half_grid_effective.predicted,
                    full_choice.base, g, 524288,
                    key_lengths.data(), visible.data()),
                "Holdout matrix: half-grid Effective Plan failed DevicePlan pack");
        require(pack_and_validate(
                    grid_choice.p, grid_choice.f, grid_choice.label,
                    grid_choice.mode, grid_choice.predicted, grid_choice.base,
                    g, 524288, key_lengths.data(), visible.data()),
                "Holdout matrix: quarter-grid full Planner Plan failed DevicePlan pack");
        require(pack_and_validate(
                    half_grid_choice.p, half_grid_choice.f,
                    half_grid_choice.label, half_grid_choice.mode,
                    half_grid_choice.predicted, half_grid_choice.base,
                    g, 524288, key_lengths.data(), visible.data()),
                "Holdout matrix: half-grid full Planner Plan failed DevicePlan pack");

        const bool grid_match = grid_choice.label == full_choice.label;
        const bool half_grid_match =
            half_grid_choice.label == full_choice.label;
        grid_strategy_matches += grid_match ? 1 : 0;
        half_grid_strategy_matches += half_grid_match ? 1 : 0;
        const double grid_delta =
            grid_choice.predicted - full_choice.predicted;
        const double half_grid_delta =
            half_grid_choice.predicted - full_choice.predicted;
        max_abs_grid_cost_delta =
            std::max(max_abs_grid_cost_delta, std::abs(grid_delta));
        max_abs_half_grid_cost_delta =
            std::max(max_abs_half_grid_cost_delta, std::abs(half_grid_delta));

        std::cout << "P1_HOLDOUT_CASE_PASS"
                  << " case=" << case_id
                  << " q2_requests=" << q2_count
                  << " q3_requests=" << q3_count
                  << " valid_queries=" << std::accumulate(
                         actual_q.begin(), actual_q.end(), 0U)
                  << " lower=" << g.lower
                  << " upper=" << g.upper
                  << " full_label=" << full_choice.label
                  << " grid_label=" << grid_choice.label
                  << " half_grid_label=" << half_grid_choice.label
                  << " grid_cost_delta=" << std::fixed
                  << std::setprecision(6) << grid_delta
                  << " half_grid_cost_delta=" << half_grid_delta
                  << " grid_target=" << grid_effective.target
                  << " half_grid_target=" << half_grid_effective.target
                  << " parity_targets=" << case_parity
                  << '\n';
    }

    require(summary_parity_total > 0,
            "Holdout matrix: no summary parity targets were tested");
    std::cout << "P1_HOLDOUT_MATRIX_PASS"
              << " cases=" << kCases
              << " grid_strategy_matches=" << grid_strategy_matches
              << " half_grid_strategy_matches=" << half_grid_strategy_matches
              << " summary_parity_targets=" << summary_parity_total
              << " grid_max_abs_cost_delta=" << std::fixed
              << std::setprecision(6) << max_abs_grid_cost_delta
              << " half_grid_max_abs_cost_delta="
              << max_abs_half_grid_cost_delta
              << '\n';
}

void run_general_ranking_counterexample() {
    // This valid MTP shape demonstrates that the General candidate selected
    // by estimate(features(plan), lengths) need not minimize the production
    // MTP cost() among the other feasible General plans.
    constexpr int kTiles[B] = {
        512, 640, 512, 1024, 896, 512, 640, 768,
        640, 640, 384, 256, 640, 384, 256, 1024};
    constexpr uint32_t kActualQ[B] = {
        4, 4, 3, 3, 4, 3, 3, 3, 4, 4, 3, 4, 4, 3, 4, 3};
    constexpr uint32_t kGaps[B] = {
        255, 255, 129, 128, 255, 0, 0, 129,
        255, 0, 0, 128, 129, 255, 0, 0};

    std::array<uint32_t, B> key_lengths{};
    std::array<uint32_t, B> gaps{};
    std::array<uint32_t, B> actual_q{};
    for (int b = 0; b < B; ++b) {
        key_lengths[b] = static_cast<uint32_t>(kTiles[b] * TILE);
        gaps[b] = kGaps[b];
        actual_q[b] = kActualQ[b];
    }
    std::array<uint32_t, B * Q> visible{};
    build_visible(key_lengths, gaps, actual_q, visible);
    Geometry g;
    require(geometry(key_lengths.data(), visible.data(), g),
            "General ranking case: Geometry rejected input");

    const Candidates production = generate(g.l, true);
    const Plan* production_general = nullptr;
    for (int i = 0; i < production.n; ++i) {
        if (production.label[i] == General) {
            production_general = &production.p[i];
            break;
        }
    }
    require(production_general != nullptr,
            "General ranking case: production did not generate General");

    const auto all = enumerate_general(g.l, g);
    require(all.size() >= 2,
            "General ranking case: expected multiple feasible candidates");

    double selected_cost = std::numeric_limits<double>::infinity();
    bool selected_found = false;
    for (const auto& candidate : all) {
        if (same(candidate.plan, *production_general)) {
            selected_cost = candidate.best_cost;
            selected_found = true;
            break;
        }
    }
    require(selected_found,
            "General ranking case: selected General plan absent from Oracle");

    const auto best = std::min_element(
        all.begin(), all.end(),
        [](const GeneralResult& a, const GeneralResult& b) {
            return std::make_tuple(a.best_cost, a.plan.n, a.target, a.cap) <
                   std::make_tuple(b.best_cost, b.plan.n, b.target, b.cap);
        });
    const double gap = selected_cost - best->best_cost;
    require(gap > 0.1,
            "General estimate ranking counterexample no longer reproduces");

    const MFeatures& best_features =
        best->best_mode == 0 ? best->f0 : best->f1;
    require(pack_and_validate(
                best->plan, best_features, General, best->best_mode,
                best->best_cost, 0.0, g, 524288,
                key_lengths.data(), visible.data()),
            "General Oracle candidate failed DevicePlan pack");

    std::cout << "P1_GENERAL_RANKING_PASS"
              << " candidates=" << all.size()
              << " selected_target=";
    for (const auto& candidate : all) {
        if (same(candidate.plan, *production_general)) {
            std::cout << candidate.target
                      << " selected_cap=" << candidate.cap
                      << " estimate=" << candidate.estimate_cost;
            break;
        }
    }
    std::cout << " selected_mtp_cost=" << selected_cost
              << " oracle_target=" << best->target
              << " oracle_cap=" << best->cap
              << " oracle_mtp_cost=" << best->best_cost
              << " gap=" << gap
              << " oracle_tasks=" << best->plan.n
              << '\n';
}

}  // namespace

int main() {
    try {
        const std::array<uint32_t, B> zero_gaps{};
        const std::array<uint32_t, B> all_q4 = {
            4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4};
        const std::array<uint32_t, B> v07_lengths = {
            524288, 524288, 65536, 65536, 65536, 65536, 65536, 65536,
            65536, 65536, 65536, 65536, 65536, 65536, 65536, 65536};
        const std::array<uint32_t, B> v08_lengths = {
            524288, 32768, 32768, 32768, 32768, 32768, 32768, 32768,
            32768, 32768, 32768, 32768, 32768, 32768, 32768, 32768};
        const std::array<uint32_t, B> v09_lengths = {
            524288, 524288, 524288, 524288, 524288, 524288, 524288, 524288,
            131072, 131072, 131072, 131072, 131072, 131072, 131072, 131072};
        const std::array<uint32_t, B> v09_q = {
            3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4, 3, 4};
        const std::array<uint32_t, B> v09_gaps = {
            0, 128, 129, 255, 0, 128, 129, 255,
            0, 128, 129, 255, 0, 128, 129, 255};
        const std::array<uint32_t, B> v10_q = {
            3, 4, 4, 4, 3, 4, 4, 4, 3, 4, 4, 4, 3, 4, 4, 4};

        run_known_case("v07", v07_lengths, zero_gaps, all_q4,
                       Split4, 44, 341.3519736271327);
        run_known_case("v08", v08_lengths, zero_gaps, all_q4,
                       Split8, 46, 239.0184506511817);
        run_known_case("v09", v09_lengths, v09_gaps, v09_q,
                       Fill, 48, 667.9488666382553);
        run_known_case("v10", v07_lengths, v09_gaps, v10_q,
                       Split4, 44, 341.15822845424657);

        run_target_sweep_counterexample();
        run_target_grid_holdout_matrix();
        run_general_ranking_counterexample();
        std::cout << "NEXTGEN_PLANNER_P1_ORACLE_PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "NEXTGEN_PLANNER_P1_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 2;
    }
}
