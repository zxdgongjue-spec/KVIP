// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace fixed_window_q {
constexpr uint32_t kCreditOptionOffset = 224;
constexpr uint32_t kScratchOffset = 232;
constexpr uint32_t kWindowModeOffset = 240;
constexpr uint32_t kScoreReassignOffset = 248;
enum WindowMode : uint32_t { LastOnly = 0, AllCold = 1, AllWindows = 2, LastPair = 3, LastQ3Remap = 4, LastDynamic = 5 };
constexpr uint32_t kBanks = 2;

__aicore__ inline bool DeferCredits(GM_ADDR workspace, const rotating::RuntimeShape& shape)
{
    return workspace && shape.batch == 4 && shape.rounds == 4 && shape.liCores == 8
        && *reinterpret_cast<__gm__ const uint64_t*>(workspace + kCreditOptionOffset) == 1;
}

__aicore__ inline bool DeferInWindow(bool enabled, uint32_t ownerEpoch, uint32_t epoch, uint32_t tile)
{
    // The first reuse can occur at the third tile. Leave all later waits
    // in their normal place and preserve both bank flags and loop parity.
    return enabled && (epoch == 2 || epoch == 3) && ownerEpoch + 1 == epoch && tile <= kBanks;
}
constexpr uint32_t kLineBytes = 128;
constexpr uint32_t kQueries = 4;
constexpr uint32_t kLinesPerRow = 5;
constexpr uint32_t kDynamicAivs = 64;
constexpr uint32_t kDynamicRows = 2;
constexpr uint32_t kGrantJobBits = 8;
static_assert(16 * kQueries < (1U << kGrantJobBits));

struct Snapshot {
    uint64_t frontier[kQueries];
    uint32_t coveredEmpty;
};

struct Completion {
    uint32_t ready;
    uint32_t calls;
    uint32_t scanned;
    uint32_t candidates;
};

static_assert(sizeof(Snapshot) <= kLineBytes && sizeof(Completion) <= kLineBytes);
static_assert(kScoreReassignOffset + sizeof(uint64_t) <= sizeof(pipeline_ab::Args));

__aicore__ inline GM_ADDR Scratch(GM_ADDR workspace, const rotating::RuntimeShape& shape)
{
    const auto batch = shape.batch;
    if (!workspace || !shape.splitQ || shape.aicCount != 32 || shape.indexHeads != 32 ||
        shape.finalWorkers != 4 || shape.liCores != 2 * batch ||
        shape.serviceAics != (batch + 1) / 2 || shape.serviceLanes != 2 * shape.serviceAics ||
        (batch != 1 && batch != 2 && batch != 4 && batch != 8 && batch != 16) ||
        shape.rounds != (batch == 1 ? 2U : 4U) || shape.resident != 16384 ||
        (shape.history != 131072 && shape.history != 131328) || shape.tokenBytes != 656) return nullptr;
    return reinterpret_cast<GM_ADDR>(*reinterpret_cast<__gm__ const uint64_t*>(workspace + kScratchOffset));
}

__aicore__ inline WindowMode Mode(GM_ADDR workspace)
{
    const auto mode = *reinterpret_cast<__gm__ const uint64_t*>(workspace + kWindowModeOffset);
    if (mode == AllWindows) return AllWindows;
    if (mode == LastPair) return LastPair;
    if (mode == LastQ3Remap) return LastQ3Remap;
    if (mode == LastDynamic) return LastDynamic;
    return mode == AllCold ? AllCold : LastOnly;
}

__aicore__ inline bool SupportsQ3Remap(const rotating::RuntimeShape& shape, bool fixedScore, uint32_t groups)
{
    return groups == 32 && (fixedScore ? shape.batch == 8 : shape.batch == 16);
}

__aicore__ inline bool ReassignScores(GM_ADDR workspace, const rotating::RuntimeShape& shape)
{
    return shape.batch == 4 && Scratch(workspace, shape) && Mode(workspace) == LastOnly &&
        *reinterpret_cast<__gm__ const uint64_t*>(workspace + kScoreReassignOffset) == 1;
}

// After W1/W2 Service, physical parts 1..3 cover the same logical half.
__aicore__ inline uint32_t FirstColdPart(bool enabled, uint32_t ownerEpoch, uint32_t window)
{
    return enabled && (window == 2 || window == 3) && ownerEpoch + 1 == window ? 1U : 0U;
}

__aicore__ inline uint32_t FirstEpoch(WindowMode mode, uint32_t rounds)
{
    if (mode == AllWindows) return 0;
    return mode == AllCold ? 1 : rounds - 1;
}

__aicore__ inline GM_ADDR EpochScratch(GM_ADDR scratch, const rotating::RuntimeShape& shape,
                                      WindowMode mode, uint32_t epoch)
{
    return scratch + (epoch - FirstEpoch(mode, shape.rounds)) *
        shape.batch * kLinesPerRow * kLineBytes;
}

struct Assignment {
    uint32_t row, query;
};

__aicore__ inline Assignment Helper(const rotating::RuntimeShape& shape, uint32_t aiv,
                                    uint32_t epoch)
{
    // Original logical scorer lanes are sufficient at every supported batch.
    // This maps the original logical partitions. A remapped helper can reuse
    // that row assignment from a second physical Score partition below.
    if (aiv >= shape.liCores * 2) return {0, 0};
    if (shape.batch == 1) {
        // Service row zero owns AIV0 in W0 and AIV2 in W1. Its three
        // helpers include the current epoch's empty-lane Service AIV.
        const uint32_t owner = epoch * 2;
        if (aiv == owner) return {0, 0};
        return {0, aiv < owner ? aiv + 1 : aiv};
    }
    const uint32_t group = aiv / 2;
    const uint32_t ownerEpoch =
        rotating::ServiceRank(shape.batch, shape.splitQ, group) / shape.serviceAics;
    const uint32_t row =
        rotating::ServiceLane(shape.batch, shape.splitQ, shape.serviceAics, group, aiv % 2);
    return {row, (ownerEpoch + shape.rounds - epoch) % shape.rounds};
}

__aicore__ inline Assignment Helper(const rotating::RuntimeShape& shape, uint32_t aiv)
{
    return Helper(shape, aiv, shape.rounds - 1);
}

__aicore__ inline Assignment LastHelper(const rotating::RuntimeShape& shape, uint32_t aiv, WindowMode mode)
{
    const uint32_t logicalAivs = 2 * shape.liCores;
    if (mode == LastQ3Remap && shape.batch == 8 && aiv >= logicalAivs) {
        // Reuse part 1 of the original Q1 lane's Score group. This partition
        // finishes its own Score work without doing rotating Service.
        const auto task = Helper(shape, aiv - logicalAivs);
        return task.query == 1 ? Assignment{task.row, 3} : Assignment{};
    }
    const auto task = Helper(shape, aiv);
    if (mode == LastPair && task.query != 2) return {};
    if (mode == LastQ3Remap && task.query == 3) return {};
    return task;
}

__aicore__ inline Assignment DynamicHelper(const rotating::RuntimeShape& shape, uint32_t aiv)
{
    // Fixed P4 has a second physical Score group for each logical group.
    // Mirror only the Q1–Q3 helpers. The original Q0 stays with its owner.
    return Helper(shape, aiv % (2 * shape.liCores));
}

__aicore__ inline bool DynamicDispatcher(const rotating::RuntimeShape& shape, uint32_t aiv,
                                         Assignment task)
{
    const bool mirror = aiv >= 2 * shape.liCores;
    return task.query == 1 && task.row % kDynamicRows == 0 && mirror == (shape.batch == 8);
}

// Keep snapshot and receipt offsets unchanged. Every dynamic mailbox has
// one Cold writer and its own cacheline, separate from the two other arrays.
__aicore__ inline GM_ADDR DynamicOffer(GM_ADDR scratch, uint32_t batch, uint32_t aiv)
{
    return scratch + (batch * kLinesPerRow + aiv) * kLineBytes;
}

__aicore__ inline GM_ADDR DynamicGrant(GM_ADDR scratch, uint32_t batch, uint32_t aiv)
{
    return DynamicOffer(scratch, batch, kDynamicAivs + aiv);
}

__aicore__ inline GM_ADDR DynamicClose(GM_ADDR scratch, uint32_t batch, uint32_t group)
{
    return DynamicOffer(scratch, batch, 2 * kDynamicAivs + group);
}

__aicore__ inline uint32_t LoadMailbox(GM_ADDR mailbox)
{
    kvaf_device::CleanCacheLines(mailbox, kLineBytes);
    return *reinterpret_cast<__gm__ volatile uint32_t*>(mailbox);
}

__aicore__ inline void StoreMailbox(GM_ADDR mailbox, uint32_t word)
{
    *reinterpret_cast<__gm__ volatile uint32_t*>(mailbox) = word;
    kvaf_device::CleanCacheLines(mailbox, kLineBytes);
}

__aicore__ inline uint32_t PackGrant(uint32_t token, uint32_t row, uint32_t query)
{
    return (token << kGrantJobBits) | (row * kQueries + query);
}

__aicore__ inline uint32_t GrantToken(uint32_t grant)
{
    return grant >> kGrantJobBits;
}

__aicore__ inline Assignment GrantJob(uint32_t grant)
{
    const uint32_t job = grant & ((1U << kGrantJobBits) - 1);
    return {job / kQueries, job % kQueries};
}

__aicore__ inline GM_ADDR Line(GM_ADDR scratch, uint32_t row, uint32_t line)
{
    return scratch + (row * kLinesPerRow + line) * kLineBytes;
}

__aicore__ inline __gm__ volatile Snapshot* Frontier(GM_ADDR scratch, uint32_t row)
{
    return reinterpret_cast<__gm__ volatile Snapshot*>(Line(scratch, row, 0));
}

// Q0 is the owner. Its ready flag publishes the snapshot.
__aicore__ inline __gm__ volatile Completion* Signal(GM_ADDR scratch, uint32_t row, uint32_t q)
{
    return reinterpret_cast<__gm__ volatile Completion*>(Line(scratch, row, q + 1));
}

__aicore__ inline void Wait(GM_ADDR scratch, uint32_t row, uint32_t q)
{
    auto flag = Signal(scratch, row, q);
    do {
        kvaf_device::CleanCacheLines(Line(scratch, row, q + 1), kLineBytes);
    } while (!flag->ready);
}

__aicore__ inline void Publish(GM_ADDR scratch, uint32_t row, uint32_t q, uint32_t ready)
{
    Signal(scratch, row, q)->ready = ready;
    kvaf_device::CleanCacheLines(Line(scratch, row, q + 1), kLineBytes);
}

__aicore__ inline void Reset(GM_ADDR workspace, const rotating::RuntimeShape& shape, uint32_t aiv)
{
    auto scratch = Scratch(workspace, shape);
    const uint32_t thresholdAivs = shape.batch * kQueries;
    if (!scratch || aiv >= thresholdAivs) return;
    const auto mode = Mode(workspace);
    for (uint32_t epoch = FirstEpoch(mode, shape.rounds); epoch < shape.rounds; ++epoch)
        Publish(EpochScratch(scratch, shape, mode, epoch), aiv / kQueries, aiv % kQueries, 0);
    if (mode == LastDynamic && (shape.batch == 8 || shape.batch == 16)) {
        // Threshold launches 4 AIVs per request, with fewer than 64 at BS8.
        for (uint32_t lane = aiv; lane < kDynamicAivs; lane += thresholdAivs) {
            StoreMailbox(DynamicOffer(scratch, shape.batch, lane), 0);
            StoreMailbox(DynamicGrant(scratch, shape.batch, lane), 0);
        }
        if (aiv < shape.batch / kDynamicRows)
            StoreMailbox(DynamicClose(scratch, shape.batch, aiv), 0);
    }
}
}
