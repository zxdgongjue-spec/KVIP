#include "nextgen_prefetch_abi.h"
#include "nextgen_stage_status.h"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <vector>

namespace {

struct OracleResult {
    std::vector<uint32_t> ids;
    bool invalid_token = false;
};

OracleResult BuildOracle(const std::vector<uint32_t>& topk,
                         const std::vector<uint32_t>& locations,
                         uint32_t history,
                         uint32_t budget) {
    OracleResult result;
    std::vector<uint8_t> seen(history, 0);
    const uint32_t limit = std::min(budget, nextgen::kPrefetchMaxCandidates);

    for (uint32_t q = 0; q < nextgen::kPrefetchQueries; ++q) {
        for (uint32_t rank = 0; rank < nextgen::kPrefetchTopK; ++rank) {
            const uint32_t index = q * nextgen::kPrefetchTopK + rank;
            const uint32_t token = topk[index];
            const uint32_t location = locations[index];

            if (token == UINT32_MAX) continue;
            if (token >= history) {
                result.invalid_token = true;
                continue;
            }
            if (location != UINT32_MAX || seen[token]) continue;

            seen[token] = 1;
            if (result.ids.size() < limit) result.ids.push_back(token);
        }
    }

    if (result.invalid_token) result.ids.clear();
    return result;
}

bool ValidateRequestStageEpochs(
    const std::array<nextgen::StageLaneStatus, nextgen::kStageStatusLanes>& status,
    uint32_t request, uint32_t expected_epoch) {
    if (request >= 16U || expected_epoch == 0U) return false;
    for (uint32_t q = 0; q < nextgen::kPrefetchQueries; ++q) {
        const auto& lane = status[request * nextgen::kPrefetchQueries + q];
        if (lane.expected_epoch != expected_epoch ||
            lane.published_epoch != expected_epoch ||
            lane.error != 0U ||
            (lane.code != nextgen::kStageComplete &&
             lane.code != nextgen::kStageEmpty)) {
            return false;
        }
    }
    return true;
}

bool ValidateFinalizeRecords(
    const std::array<uint32_t, nextgen::kStageStatusLanes * 32>& records,
    uint32_t request, uint32_t expected_epoch) {
    if (request >= 16U || expected_epoch == 0U) return false;
    for (uint32_t q = 0; q < nextgen::kPrefetchQueries; ++q) {
        const uint32_t base =
            (request * nextgen::kPrefetchQueries + q) *
            nextgen::kPrefetchQueryErrorStrideWords;
        if (records[base] != 0U ||
            records[base + nextgen::kPrefetchQueryFinalizeEpochWord] !=
                expected_epoch) {
            return false;
        }
    }
    return true;
}

// Host model of the device's 512-thread / 16-warp stable compaction.
// Global TopK guarantees uniqueness within each Query row; this model preserves
// the device's thread-major order and request-wide first-Query deduplication.
OracleResult BuildKernelCompactionModel(
    const std::vector<uint32_t>& topk,
    const std::vector<uint32_t>& locations,
    uint32_t history,
    uint32_t budget) {
    OracleResult result;
    std::vector<uint8_t> seen(history, 0);
    const uint32_t limit = std::min(budget, nextgen::kPrefetchMaxCandidates);

    for (uint32_t q = 0; q < nextgen::kPrefetchQueries; ++q) {
        std::array<uint32_t, 512> masks{};
        std::array<uint32_t, 512> counts{};
        std::array<uint32_t, 16> warp_prefix{};

        for (uint32_t tid = 0; tid < 512U; ++tid) {
            for (uint32_t j = 0; j < 4U; ++j) {
                const uint32_t rank = tid * 4U + j;
                const uint32_t index = q * nextgen::kPrefetchTopK + rank;
                const uint32_t token = topk[index];
                const uint32_t location = locations[index];
                if (token == UINT32_MAX) continue;
                if (token >= history) {
                    result.invalid_token = true;
                    continue;
                }
                if (location != UINT32_MAX || seen[token]) continue;
                seen[token] = 1U;
                masks[tid] |= 1U << j;
            }
            counts[tid] = static_cast<uint32_t>(__builtin_popcount(masks[tid]));
        }

        uint32_t total = 0U;
        for (uint32_t warp = 0; warp < 16U; ++warp) {
            warp_prefix[warp] = total;
            for (uint32_t lane = 0; lane < 32U; ++lane) {
                total += counts[warp * 32U + lane];
            }
        }

        const uint32_t output_base = static_cast<uint32_t>(result.ids.size());
        for (uint32_t tid = 0; tid < 512U; ++tid) {
            const uint32_t warp = tid / 32U;
            uint32_t output = warp_prefix[warp];
            for (uint32_t prior = warp * 32U; prior < tid; ++prior) {
                output += counts[prior];
            }
            for (uint32_t j = 0; j < 4U; ++j) {
                if ((masks[tid] & (1U << j)) == 0U) continue;
                const uint32_t rank = tid * 4U + j;
                const uint32_t token =
                    topk[q * nextgen::kPrefetchTopK + rank];
                if (output_base + output < limit) result.ids.push_back(token);
                ++output;
            }
        }
    }

    if (result.invalid_token) result.ids.clear();
    return result;
}

bool ExpectKernelModel(const char* name, const OracleResult& model,
                       const OracleResult& oracle) {
    if (model.invalid_token != oracle.invalid_token || model.ids != oracle.ids) {
        std::fprintf(stderr, "%s: kernel compaction model differs from oracle\n", name);
        return false;
    }
    std::printf("KERNEL_COMPACTION_MODEL_PASS %s count=%zu\n",
                name, model.ids.size());
    return true;
}

void Init(std::vector<uint32_t>& topk, std::vector<uint32_t>& locations) {
    topk.assign(nextgen::kPrefetchQueries * nextgen::kPrefetchTopK, UINT32_MAX);
    locations.assign(nextgen::kPrefetchQueries * nextgen::kPrefetchTopK, UINT32_MAX);
}

void Put(std::vector<uint32_t>& topk, std::vector<uint32_t>& locations,
         uint32_t q, uint32_t rank, uint32_t token, uint32_t location = UINT32_MAX) {
    const uint32_t index = q * nextgen::kPrefetchTopK + rank;
    topk[index] = token;
    locations[index] = location;
}

bool Expect(const char* name, const OracleResult& got,
            const std::vector<uint32_t>& expected, bool invalid = false) {
    if (got.invalid_token != invalid || got.ids != expected) {
        std::fprintf(stderr, "%s: mismatch, invalid=%d count=%zu expected_invalid=%d expected_count=%zu\n",
                     name, got.invalid_token ? 1 : 0, got.ids.size(),
                     invalid ? 1 : 0, expected.size());
        return false;
    }
    std::printf("CANDIDATE_ORACLE_PASS %s count=%zu\n", name, got.ids.size());
    return true;
}

}  // namespace

int main() {
    static_assert(sizeof(nextgen::NextgenPrefetchArgs) == 192);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, score_stage_status) == 128);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, local_stage_status) == 144);
    static_assert(offsetof(nextgen::NextgenPrefetchArgs, visible_lengths) == 160);
    static_assert(sizeof(nextgen::PrefetchWorkspaceHeader) == 128);
    static_assert(sizeof(nextgen::PrefetchRequestState) == 128);
    static_assert(sizeof(nextgen::StageLaneStatus) == 64);
    static_assert(nextgen::kStageStatusBytes == 4096);

    std::vector<uint32_t> topk, locations;
    OracleResult result;

    // 0. Each request's four Global TopK lanes and four Finalize rows must
    // publish the current invocation epoch.
    constexpr uint32_t epoch = 17U;
    std::array<nextgen::StageLaneStatus, nextgen::kStageStatusLanes> stage{};
    for (auto& lane : stage) {
        lane.expected_epoch = epoch;
        lane.published_epoch = epoch;
        lane.code = nextgen::kStageComplete;
        lane.error = 0U;
    }
    stage[15].code = nextgen::kStageEmpty;
    stage[63].code = nextgen::kStageEmpty;
    if (!ValidateRequestStageEpochs(stage, 2U, epoch)) return 10;
    if (!ValidateRequestStageEpochs(stage, 3U, epoch)) return 11;
    stage[9].published_epoch = epoch - 1U;
    if (ValidateRequestStageEpochs(stage, 2U, epoch)) return 12;
    if (!ValidateRequestStageEpochs(stage, 3U, epoch)) return 13;
    stage[9].published_epoch = epoch;
    stage[9].error = 1U;
    if (ValidateRequestStageEpochs(stage, 2U, epoch)) return 14;
    stage[9].error = 0U;
    if (ValidateRequestStageEpochs(stage, 2U, 0U)) return 15;

    std::array<uint32_t, nextgen::kStageStatusLanes * 32> finalize_records{};
    for (uint32_t request = 0; request < 16U; ++request) {
        for (uint32_t q = 0; q < nextgen::kPrefetchQueries; ++q) {
            const uint32_t base =
                (request * nextgen::kPrefetchQueries + q) *
                nextgen::kPrefetchQueryErrorStrideWords;
            finalize_records[base + nextgen::kPrefetchQueryFinalizeEpochWord] = epoch;
            // Word 1 is the existing compact-miss count, not the error flag.
            finalize_records[base + 1U] = 3U;
        }
    }
    if (!ValidateFinalizeRecords(finalize_records, 2U, epoch)) return 16;
    if (!ValidateFinalizeRecords(finalize_records, 3U, epoch)) return 17;
    const uint32_t stale =
        (2U * nextgen::kPrefetchQueries + 2U) *
        nextgen::kPrefetchQueryErrorStrideWords;
    finalize_records[stale + nextgen::kPrefetchQueryFinalizeEpochWord] = epoch - 1U;
    if (ValidateFinalizeRecords(finalize_records, 2U, epoch)) return 18;
    if (!ValidateFinalizeRecords(finalize_records, 3U, epoch)) return 19;
    finalize_records[stale + nextgen::kPrefetchQueryFinalizeEpochWord] = epoch;
    finalize_records[stale] = 1U;
    if (ValidateFinalizeRecords(finalize_records, 2U, epoch)) return 20;
    finalize_records[stale] = 0U;
    if (ValidateFinalizeRecords(finalize_records, 2U, 0U)) return 21;
    std::puts("EPOCH_GATE_ORACLE_PASS");

    // 1. All TopK rows already resolve to a valid slot: no Prefetch candidates.
    Init(topk, locations);
    for (uint32_t q = 0; q < 4; ++q) {
        for (uint32_t r = 0; r < 2048; ++r) {
            Put(topk, locations, q, r, q * 2048 + r, q * 2048 + r);
        }
    }
    result = BuildOracle(topk, locations, 32768, 2048);
    if (!Expect("all_resolved", result, {})) return 1;
    if (!ExpectKernelModel("all_resolved",
            BuildKernelCompactionModel(topk, locations, 32768, 2048), result)) return 22;

    // 2. Cross-query duplicates retain the first Query/rank occurrence.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 7);
    Put(topk, locations, 0, 1, 8);
    Put(topk, locations, 0, 2, 9);
    Put(topk, locations, 1, 0, 8);
    Put(topk, locations, 1, 1, 10);
    Put(topk, locations, 1, 2, 7);
    Put(topk, locations, 1, 3, 11);
    Put(topk, locations, 2, 0, 11);
    Put(topk, locations, 2, 1, 12);
    Put(topk, locations, 3, 0, 12);
    Put(topk, locations, 3, 1, 13);
    result = BuildOracle(topk, locations, 32768, 2048);
    if (!Expect("cross_query_dedup", result, {7, 8, 9, 10, 11, 12, 13})) return 2;
    if (!ExpectKernelModel("cross_query_dedup",
            BuildKernelCompactionModel(topk, locations, 32768, 2048), result)) return 23;

    // 3. Existing slots are excluded; -1 padding is ignored.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 1, 1);
    Put(topk, locations, 0, 1, 2);
    Put(topk, locations, 1, 0, 2);
    Put(topk, locations, 1, 1, 3, 20000);
    Put(topk, locations, 2, 0, UINT32_MAX);
    Put(topk, locations, 3, 0, 4);
    result = BuildOracle(topk, locations, 32768, 2048);
    if (!Expect("resolved_and_padding", result, {2, 4})) return 3;
    if (!ExpectKernelModel("resolved_and_padding",
            BuildKernelCompactionModel(topk, locations, 32768, 2048), result)) return 24;

    // 4. Budget truncation is stable and happens after deduplication.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 20);
    Put(topk, locations, 0, 1, 21);
    Put(topk, locations, 1, 0, 22);
    Put(topk, locations, 1, 1, 20);
    result = BuildOracle(topk, locations, 32768, 1);
    if (!Expect("budget_one", result, {20})) return 4;
    if (!ExpectKernelModel("budget_one",
            BuildKernelCompactionModel(topk, locations, 32768, 1), result)) return 25;
    result = BuildOracle(topk, locations, 32768, 0);
    if (!Expect("budget_zero", result, {})) return 5;
    if (!ExpectKernelModel("budget_zero",
            BuildKernelCompactionModel(topk, locations, 32768, 0), result)) return 28;

    // 5. Query priority is deterministic: empty Q0 does not block later rows.
    Init(topk, locations);
    Put(topk, locations, 1, 0, 40);
    Put(topk, locations, 1, 1, 41);
    Put(topk, locations, 2, 0, 42);
    Put(topk, locations, 3, 0, 43);
    result = BuildOracle(topk, locations, 32768, 4);
    if (!Expect("q0_empty_later_queries", result, {40, 41, 42, 43})) return 29;
    if (!ExpectKernelModel("q0_empty_later_queries",
            BuildKernelCompactionModel(topk, locations, 32768, 4), result)) return 30;

    // 6. When Q0 fills the budget, later Query candidates are not emitted.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 50);
    Put(topk, locations, 0, 1, 51);
    Put(topk, locations, 1, 0, 52);
    Put(topk, locations, 2, 0, 53);
    result = BuildOracle(topk, locations, 32768, 2);
    if (!Expect("q0_budget_priority", result, {50, 51})) return 31;
    if (!ExpectKernelModel("q0_budget_priority",
            BuildKernelCompactionModel(topk, locations, 32768, 2), result)) return 32;

    // 7. More than the output capacity: only the first 2048 stable misses remain.
    Init(topk, locations);
    for (uint32_t r = 0; r < 2048; ++r) Put(topk, locations, 0, r, r);
    for (uint32_t r = 0; r < 2048; ++r) Put(topk, locations, 1, r, 4096 + r);
    result = BuildOracle(topk, locations, 32768, 2048);
    if (!ExpectKernelModel("capacity_2048",
            BuildKernelCompactionModel(topk, locations, 32768, 2048), result)) return 26;
    if (result.ids.size() != 2048 || result.ids.front() != 0 ||
        result.ids.back() != 2047) {
        std::fprintf(stderr, "capacity_2048: mismatch\n");
        return 6;
    }
    std::puts("CANDIDATE_ORACLE_PASS capacity_2048 count=2048");

    // 8. A non-padding ID outside History is an error; no partial list is exposed.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 30);
    Put(topk, locations, 1, 0, 32768);
    result = BuildOracle(topk, locations, 32768, 2048);
    if (!Expect("invalid_token", result, {}, true)) return 7;

    // 9. Invalid IDs in later Query rows must still fail after the budget fills.
    Init(topk, locations);
    Put(topk, locations, 0, 0, 30);
    Put(topk, locations, 1, 0, 31);
    Put(topk, locations, 3, 2047, 32768);
    result = BuildOracle(topk, locations, 32768, 1);
    if (!Expect("invalid_after_budget", result, {}, true)) return 8;
    if (!ExpectKernelModel("invalid_after_budget",
            BuildKernelCompactionModel(topk, locations, 32768, 1), result)) return 27;

    std::puts("NEXTGEN_PREFETCH_CANDIDATE_ORACLE_PASS");
    return 0;
}
