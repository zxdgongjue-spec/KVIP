#include <assert.h>
#include <stdint.h>

#include "prefetch_policy_model.h"

using lifetchv2::PrefetchOperation;
using lifetchv2::PrefetchSlotState;
using lifetchv2::PrefetchSlotRecord;
using namespace lifetchv2::prefetch_model;

namespace {

BudgetInput BaseBudget() {
    return BudgetInput{
        128, 0, 0, 0,
        2048, 8192, 1024, 2048, 512,
        4096, 0, 256,
        8, 2, 0, 0, 1,
        false
    };
}

void TestBudgetUsesTightestCap() {
    auto input = BaseBudget();
    auto result = ComputeBudget(input);
    assert(result.valid);
    assert(result.prefetchBatchAllowance == 1);
    assert(result.tokenAllowance == 128);

    input.candidateCapacity = 64;
    assert(ComputeBudget(input).tokenAllowance == 64);
    input.candidateCapacity = 2048;
    input.slotCapacity = 40;
    assert(ComputeBudget(input).tokenAllowance == 40);
    input.slotCapacity = 8192;
    input.requestLimit = 32;
    assert(ComputeBudget(input).tokenAllowance == 32);
    input.requestLimit = 1024;
    input.transportLimit = 24;
    assert(ComputeBudget(input).tokenAllowance == 24);
    input.transportLimit = 2048;
    input.windowLimit = 12;
    assert(ComputeBudget(input).tokenAllowance == 12);
}

void TestFinalFetchSqReserve() {
    auto input = BaseBudget();
    input.sqDepth = 1024;
    input.outstandingSq = 900;
    input.finalFetchSqReserve = 100;
    assert(ComputeBudget(input).tokenAllowance == 24);

    input.outstandingSq = 924;
    assert(ComputeBudget(input).tokenAllowance == 0);
    input.outstandingSq = 1024;
    assert(ComputeBudget(input).tokenAllowance == 0);
}

void TestFinalFetchCqReserveAndMixedBatches() {
    auto input = BaseBudget();
    input.pendingPrefetchBatches = 0;
    input.pendingFinalMissBatches = 0;
    input.finalFetchCqReserve = 1;
    assert(ComputeBudget(input).prefetchBatchAllowance == 1);

    input.pendingPrefetchBatches = 1;
    assert(ComputeBudget(input).prefetchBatchAllowance == 0);

    input.pendingPrefetchBatches = 0;
    input.pendingFinalMissBatches = 1;
    assert(ComputeBudget(input).prefetchBatchAllowance == 0);

    input.finalFetchCqReserve = 0;
    assert(ComputeBudget(input).prefetchBatchAllowance == 1);
    input.pendingPrefetchBatches = 1;
    assert(ComputeBudget(input).prefetchBatchAllowance == 0);
}

void TestPoisonAndInvalidGeometry() {
    auto input = BaseBudget();
    input.queuePoisoned = true;
    auto poisoned = ComputeBudget(input);
    assert(poisoned.valid && poisoned.tokenAllowance == 0);

    input.queuePoisoned = false;
    input.sqDepth = 1000;
    assert(!ComputeBudget(input).valid);
    input.sqDepth = 1024;
    input.cqDepth = 2;
    assert(!ComputeBudget(input).valid);
    input.cqDepth = 8;
    input.pendingPrefetchBatches = 2;
    input.pendingFinalMissBatches = 1;
    assert(!ComputeBudget(input).valid);
}

void TestCandidateUnionStableAndColdOnly() {
    constexpr uint32_t history = 128;
    constexpr uint32_t stride = 8;
    uint32_t candidates[4 * stride] = {
        5, 6, 7, 8, 9, 10, 11, 12,
        6, 20, 21, 22, 23, 24, 25, 26,
        5, 30, 31, 32, 33, 34, 35, 36,
        40, 41, 42, 43, 44, 45, 46, 47
    };
    uint32_t counts[4] = {8, 8, 8, 8};
    uint32_t mapping[history];
    uint32_t reserved[history / 32]{};
    uint32_t seen[history / 32]{};
    uint32_t output[32]{};
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;
    mapping[7] = 3;  // Resident hit.
    mapping[22] = 19;  // Existing mapped hot slot beyond the resident prefix.
    reserved[20 / 32] |= uint32_t{1} << (20 % 32);
    reserved[41 / 32] |= uint32_t{1} << (41 % 32);

    const auto result = BuildColdCandidateUnion(
        candidates, counts, 4, stride, history, 16, 8192, mapping, reserved,
        seen, history / 32, 32, output);

    assert(result.valid);
    assert(result.residentHitCount == 1);
    assert(result.mappedSlotHitCount == 1);
    assert(result.reservedCount == 2);
    assert(result.duplicateCount == 2);
    assert(result.count == 26);
    assert(output[0] == 5 && output[1] == 6 && output[2] == 40);
    assert(output[3] == 30);
    assert(output[7] == 8);
    assert(output[12] == 33);
    assert(output[19] == 25);
}

void TestCandidateScanLimitPreservesRankMajorPrefix() {
    constexpr uint32_t history = 128;
    constexpr uint32_t stride = 8;
    uint32_t candidates[4 * stride] = {
        5, 6, 7, 8, 9, 10, 11, 12,
        6, 20, 21, 22, 23, 24, 25, 26,
        5, 30, 31, 32, 33, 34, 35, 36,
        40, 41, 42, 43, 44, 45, 46, 47
    };
    uint32_t counts[4] = {8, 8, 8, 8};
    uint32_t mapping[history];
    uint32_t reserved[history / 32]{};
    uint32_t fullSeen[history / 32]{};
    uint32_t limitedSeen[history / 32]{};
    uint32_t fullOutput[32]{};
    uint32_t limitedOutput[32]{};
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;

    const auto full = BuildColdCandidateUnion(
        candidates, counts, 4, stride, history, 16, 8192, mapping, reserved,
        fullSeen, history / 32, 32, fullOutput);
    const auto limited = BuildColdCandidateUnion(
        candidates, counts, 4, stride, history, 16, 8192, mapping, reserved,
        limitedSeen, history / 32, 32, limitedOutput, 3);

    assert(full.valid && full.count > 3 && !full.scanLimited);
    assert(limited.valid && limited.count == 3 && limited.scanLimited);
    assert(limited.truncatedCount == 0);
    for (uint32_t i = 0; i < limited.count; ++i) {
        assert(limitedOutput[i] == fullOutput[i]);
    }
}

bool SameCandidateUnionResult(
    const CandidateUnionResult& lhs, const CandidateUnionResult& rhs) {
    return lhs.valid == rhs.valid && lhs.count == rhs.count &&
        lhs.invalidCount == rhs.invalidCount &&
        lhs.duplicateCount == rhs.duplicateCount &&
        lhs.residentHitCount == rhs.residentHitCount &&
        lhs.mappedSlotHitCount == rhs.mappedSlotHitCount &&
        lhs.reservedCount == rhs.reservedCount &&
        lhs.truncatedCount == rhs.truncatedCount &&
        lhs.scanLimited == rhs.scanLimited;
}

void TestCandidateUnionRankStart() {
    constexpr uint32_t history = 64;
    constexpr uint32_t stride = 4;
    const uint32_t candidates[4 * stride] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    const uint32_t counts[4] = {4, 4, 4, 4};
    uint32_t mapping[history];
    uint32_t reserved[history / 32]{};
    uint32_t serialSeen[history / 32]{};
    uint32_t windowSeen[history / 32]{};
    uint32_t serialOutput[16]{};
    uint32_t windowOutput[16]{};
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;

    const auto serial = BuildColdCandidateUnion(
        candidates, counts, 4, stride, history, 16, 64, mapping, reserved,
        serialSeen, history / 32, 16, serialOutput, UINT32_MAX, 2);
    const auto windowed = BuildColdCandidateUnionWindowed(
        candidates, counts, 4, stride, history, 16, 64, mapping, reserved,
        windowSeen, history / 32, 16, windowOutput, UINT32_MAX, 2, 1);

    assert(SameCandidateUnionResult(serial, windowed));
    const uint32_t expected[8] = {3, 7, 11, 15, 4, 8, 12, 16};
    assert(serial.count == 8);
    for (uint32_t i = 0; i < 8; ++i) {
        assert(serialOutput[i] == expected[i]);
        assert(windowOutput[i] == expected[i]);
    }
}

void TestCandidateUnionProductionRankStart1024() {
    constexpr uint32_t history = 8192;
    constexpr uint32_t stride = 2048;
    constexpr uint32_t capacity = 65;
    constexpr uint32_t scanLimit = 64;
    uint32_t candidates[4 * stride];
    uint32_t counts[4] = {stride, stride, stride, stride};
    uint32_t mapping[history];
    uint32_t serialSeen[history / 32]{};
    uint32_t windowSeen[history / 32]{};
    uint32_t serialOutput[capacity]{};
    uint32_t windowOutput[capacity]{};
    for (uint32_t q = 0; q < 4; ++q) {
        for (uint32_t rank = 0; rank < stride; ++rank) {
            candidates[q * stride + rank] = q * stride + rank;
        }
    }
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;

    const auto serial = BuildColdCandidateUnion(
        candidates, counts, 4, stride, history, 2048, history, mapping, nullptr,
        serialSeen, history / 32, capacity, serialOutput, scanLimit, 1024);
    const auto windowed = BuildColdCandidateUnionWindowed(
        candidates, counts, 4, stride, history, 2048, history, mapping, nullptr,
        windowSeen, history / 32, capacity, windowOutput,
        scanLimit, 1024, 256);

    assert(SameCandidateUnionResult(serial, windowed));
    assert(serial.valid && serial.count == scanLimit && serial.scanLimited);
    for (uint32_t i = 0; i < scanLimit; ++i) {
        const uint32_t rank = 1024 + i / 4;
        const uint32_t query = i % 4;
        const uint32_t expected = query * stride + rank;
        assert(serialOutput[i] == expected);
        assert(windowOutput[i] == expected);
    }
}

void TestCandidateUnionWindowedCutoffEdges() {
    constexpr uint32_t history = 64;
    constexpr uint32_t stride = 4;
    uint32_t candidates[4 * stride] = {
        5, 6, UINT32_MAX, 8,
        9, 10, 11, 12,
        13, 14, 15, 16,
        17, 18, 19, 20
    };
    uint32_t mapping[history];
    uint32_t seen[history / 32]{};
    uint32_t output[8]{};
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;

    // Reaching the limit on the final active item is not scan-limited:
    // there is no next active (rank, Query) position to reject.
    uint32_t oneCount[4] = {1, 0, 0, 0};
    auto exactEnd = BuildColdCandidateUnionWindowed(
        candidates, oneCount, 4, stride, history, 16, 64, mapping, nullptr,
        seen, history / 32, 8, output, 1, 0, 1);
    assert(exactEnd.valid && exactEnd.count == 1 && !exactEnd.scanLimited);

    // A next active item causes scanLimited before that item is classified
    // into the visible result. The invalid token at rank 2 is beyond cutoff.
    uint32_t twoCount[4] = {3, 0, 0, 0};
    auto beforeInvalid = BuildColdCandidateUnionWindowed(
        candidates, twoCount, 4, stride, history, 16, 64, mapping, nullptr,
        seen, history / 32, 8, output, 1, 0, 1);
    assert(beforeInvalid.valid && beforeInvalid.count == 1);
    assert(beforeInvalid.invalidCount == 0 && beforeInvalid.scanLimited);

    // Cutoff can occur at the first active item of a later Query in the same
    // rank. Rank-Major ordering must be preserved across Query lanes.
    uint32_t fourCounts[4] = {1, 1, 1, 1};
    auto crossQueryCutoff = BuildColdCandidateUnionWindowed(
        candidates, fourCounts, 4, stride, history, 16, 64, mapping, nullptr,
        seen, history / 32, 8, output, 1, 0, 2);
    assert(crossQueryCutoff.valid && crossQueryCutoff.count == 1);
    assert(crossQueryCutoff.scanLimited && crossQueryCutoff.invalidCount == 0);
}

uint32_t NextDeterministic(uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state;
}

void TestCandidateUnionWindowedMatchesSerialRandomized() {
    constexpr uint32_t history = 128;
    constexpr uint32_t stride = 32;
    constexpr uint32_t capacity = 16;
    constexpr uint32_t bitmapWords = history / 32;
    const uint32_t windows[] = {1, 3, 7, 16, 31, 64};
    uint32_t rng = 0x51f15eedU;

    for (uint32_t iteration = 0; iteration < 10000; ++iteration) {
        uint32_t candidates[4 * stride];
        uint32_t counts[4];
        uint32_t mapping[history];
        uint32_t reserved[bitmapWords];
        uint32_t serialSeen[bitmapWords];
        uint32_t windowSeen[bitmapWords];
        uint32_t serialOutput[capacity];
        uint32_t windowOutput[capacity];

        for (uint32_t i = 0; i < 4 * stride; ++i) {
            candidates[i] = NextDeterministic(rng) % (history + 8);
        }
        for (uint32_t q = 0; q < 4; ++q) {
            counts[q] = NextDeterministic(rng) % (stride + 1);
        }
        for (uint32_t token = 0; token < history; ++token) {
            const uint32_t choice = NextDeterministic(rng) % 4;
            mapping[token] = choice == 0
                ? NextDeterministic(rng) % 80
                : UINT32_MAX;
        }
        for (uint32_t word = 0; word < bitmapWords; ++word) {
            reserved[word] = NextDeterministic(rng);
            serialSeen[word] = 0xa5a5a5a5U;
            windowSeen[word] = 0x5a5a5a5aU;
        }
        for (uint32_t i = 0; i < capacity; ++i) {
            serialOutput[i] = 0xdeadbeefU;
            windowOutput[i] = 0xdeadbeefU;
        }

        const uint32_t scanLimit = NextDeterministic(rng) % (capacity + 2);
        const uint32_t rankStart = NextDeterministic(rng) % (stride + 1);
        const uint32_t windowSize = windows[
            NextDeterministic(rng) % (sizeof(windows) / sizeof(windows[0]))];

        const auto serial = BuildColdCandidateUnion(
            candidates, counts, 4, stride, history, 16, 64, mapping, reserved,
            serialSeen, bitmapWords, capacity, serialOutput, scanLimit, rankStart);
        const auto windowed = BuildColdCandidateUnionWindowed(
            candidates, counts, 4, stride, history, 16, 64, mapping, reserved,
            windowSeen, bitmapWords, capacity, windowOutput,
            scanLimit, rankStart, windowSize);

        assert(SameCandidateUnionResult(serial, windowed));
        for (uint32_t i = 0; i < capacity; ++i) {
            assert(serialOutput[i] == windowOutput[i]);
        }
        for (uint32_t word = 0; word < bitmapWords; ++word) {
            assert(serialSeen[word] == windowSeen[word]);
        }
    }
}

void TestCandidateCapacityAndInvalidIds() {
    constexpr uint32_t history = 64;
    uint32_t candidates[8] = {1, 2, 3, 4, 5, 6, 7, 8};
    uint32_t counts[1] = {8};
    uint32_t mapping[history];
    uint32_t seen[history / 32]{};
    uint32_t output[3]{};
    for (uint32_t i = 0; i < history; ++i) mapping[i] = UINT32_MAX;

    auto truncated = BuildColdCandidateUnion(
        candidates, counts, 1, 8, history, 8, 64, mapping, nullptr,
        seen, history / 32, 3, output);
    assert(truncated.valid && truncated.count == 3);
    assert(truncated.truncatedCount == 5);
    assert(output[0] == 1 && output[1] == 2 && output[2] == 3);

    candidates[4] = UINT32_MAX;
    auto invalid = BuildColdCandidateUnion(
        candidates, counts, 1, 8, history, 8, 64, mapping, nullptr,
        seen, history / 32, 3, output);
    assert(!invalid.valid);
    assert(invalid.invalidCount == 1);
    assert(invalid.count == 0);

    candidates[4] = 5;
    mapping[1] = 64;  // A non-sentinel slot outside slotCapacity is corrupt.
    candidates[0] = 1;
    auto badMapping = BuildColdCandidateUnion(
        candidates, counts, 1, 8, history, 8, 64, mapping, nullptr,
        seen, history / 32, 3, output);
    assert(!badMapping.valid);
    assert(badMapping.invalidCount == 1);
    assert(badMapping.count == 0);

    auto badResident = BuildColdCandidateUnion(
        candidates, counts, 1, 8, history, 65, 64, mapping, nullptr,
        seen, history / 32, 3, output);
    assert(!badResident.valid);
    assert(badResident.count == 0);
}

PrefetchSlotRecord MakeSlot(uint32_t generation, uint32_t epoch) {
    PrefetchSlotRecord slot{};
    slot.token = 9;
    slot.physicalSlot = 17;
    slot.victimToken = 3;
    slot.generation = generation;
    slot.epoch = epoch;
    slot.state = static_cast<uint32_t>(PrefetchSlotState::Empty);
    slot.operation = static_cast<uint32_t>(PrefetchOperation::Prefetch);
    return slot;
}

void TestSlotCommitGatingAndGeneration() {
    auto slot = MakeSlot(7, 2);
    assert(TransitionSlot(slot, 7, 2, PrefetchSlotState::Empty, PrefetchSlotState::Reserved));
    assert(!TransitionSlot(slot, 7, 2, PrefetchSlotState::Reserved, PrefetchSlotState::Consumable));
    assert(TransitionSlot(slot, 7, 2, PrefetchSlotState::Reserved, PrefetchSlotState::Submitted));
    assert(TransitionSlot(slot, 7, 2, PrefetchSlotState::Submitted, PrefetchSlotState::CqCompleted));
    assert(!TransitionSlot(slot, 7, 2, PrefetchSlotState::CqCompleted, PrefetchSlotState::Consumable));
    assert(TransitionSlot(slot, 7, 2, PrefetchSlotState::CqCompleted, PrefetchSlotState::MappingCommitted));
    assert(!TransitionSlot(slot, 8, 2, PrefetchSlotState::MappingCommitted, PrefetchSlotState::Consumable));
    assert(TransitionSlot(slot, 7, 2, PrefetchSlotState::MappingCommitted, PrefetchSlotState::Consumable));
    assert(!TransitionSlot(slot, 7, 2, PrefetchSlotState::Consumable, PrefetchSlotState::Failed));
}

void TestQueuePoisonFailsOnlyInflightCurrentGeneration() {
    PrefetchSlotRecord slots[5] = {
        MakeSlot(4, 0), MakeSlot(4, 1), MakeSlot(4, 2),
        MakeSlot(3, 9), MakeSlot(4, 3)
    };
    slots[0].state = static_cast<uint32_t>(PrefetchSlotState::Reserved);
    slots[1].state = static_cast<uint32_t>(PrefetchSlotState::Submitted);
    slots[2].state = static_cast<uint32_t>(PrefetchSlotState::Consumable);
    slots[3].state = static_cast<uint32_t>(PrefetchSlotState::Submitted);
    slots[4].state = static_cast<uint32_t>(PrefetchSlotState::MappingCommitted);

    assert(FailInFlightSlots(slots, 5, 4) == 3);
    assert(slots[0].state == static_cast<uint32_t>(PrefetchSlotState::Failed));
    assert(slots[1].state == static_cast<uint32_t>(PrefetchSlotState::Failed));
    assert(slots[2].state == static_cast<uint32_t>(PrefetchSlotState::Consumable));
    assert(slots[3].state == static_cast<uint32_t>(PrefetchSlotState::Submitted));
    assert(slots[4].state == static_cast<uint32_t>(PrefetchSlotState::Failed));
}

}  // namespace

int main() {
    TestBudgetUsesTightestCap();
    TestFinalFetchSqReserve();
    TestFinalFetchCqReserveAndMixedBatches();
    TestPoisonAndInvalidGeometry();
    TestCandidateUnionStableAndColdOnly();
    TestCandidateScanLimitPreservesRankMajorPrefix();
    TestCandidateUnionRankStart();
    TestCandidateUnionProductionRankStart1024();
    TestCandidateUnionWindowedCutoffEdges();
    TestCandidateUnionWindowedMatchesSerialRandomized();
    TestCandidateCapacityAndInvalidIds();
    TestSlotCommitGatingAndGeneration();
    TestQueuePoisonFailsOnlyInflightCurrentGeneration();
    return 0;
}
