// Host-only P1 Oracle. This translation unit includes the production planner
// implementation so the oracle evaluates the exact Plan / Geometry / Cost
// helpers without changing the production API or requiring CANN/NPU headers.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <iomanip>
#include <iostream>
#include <limits>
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

    std::cout << "P1_TARGET_SWEEP_PASS"
              << " lower=" << g.lower
              << " upper=" << g.upper
              << " coarse_target=" << coarse.target
              << " coarse_cost=" << std::fixed << std::setprecision(6)
              << coarse.predicted
              << " sweep_target=" << sweep.target
              << " sweep_cost=" << sweep.predicted
              << " reduced_target=" << band.target
              << " reduced_feasible_candidates=" << band.candidate_count
              << " full_feasible_candidates=" << sweep.candidate_count
              << " delta=" << (coarse.predicted - sweep.predicted)
              << " current_label=" << current.label
              << " current_cost=" << current.predicted
              << " sweep_changes_selection=" << (changes_selection ? 1 : 0)
              << " tasks=" << sweep.plan.n
              << " max_tiles=" << sweep.features.max_tiles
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
        run_general_ranking_counterexample();
        std::cout << "NEXTGEN_PLANNER_P1_ORACLE_PASS\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "NEXTGEN_PLANNER_P1_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 2;
    }
}
