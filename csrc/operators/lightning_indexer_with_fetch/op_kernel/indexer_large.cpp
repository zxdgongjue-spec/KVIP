// Native URMA large-batch entry points; the BS16 kernel stays a separate
// translation unit. Each block is a resident group of one cube and two vectors.
#define KVIP_URMA_WINDOW_LI 1
#define KVIP_LARGE_BATCH_LI 1
#include "large_batch_li.h"
#if KVIP_EXPERIMENT_BS20_ROLL
#include "rolling20.h"
#endif
#include "terminal/window_types.h"
#include "terminal/terminal_runtime_abi.h"

#if defined(__CCE_AICORE__)
namespace QLIKernel {
template <class T> __aicore__ inline void QuantLightningIndexerKernel<T>::ProcessLargeThreshold(uint32_t q) {
    CalcGS1LoopParams(assignedRow_);
    CalcS2LoopParams(assignedRow_, 0);
    QLICommon::RunInfo info;
    CalcRunInfo(0, 0, info, 0, 0);
    vectorService.AllocEventID();
    vectorService.ProcessResidentTopK(info, q);
    vectorService.FreeEventID();
    PipeBarrier<PIPE_ALL>();
}

// Fixpipe writes these two private banks at the start of each vector's UB.
// Rank and Post use different buffers reserved by the same live TPipe.
__aicore__ inline void PrimeLargeBanks() {
    using Flags = QLICommon::ConstInfo;
    CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(Flags::CROSS_VC_EVENT);
    CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(Flags::CROSS_VC_EVENT + 1);
}

template <class T>
__aicore__ inline void QuantLightningIndexerKernel<T>::ProcessLargeScore(uint32_t begin, uint32_t end, bool cold,
                                                                         bool loadThreshold, bool banksPrimed) {
    if (begin == end) {
        return;
    }
    using Flags = QLICommon::ConstInfo;
    constexpr uint32_t acknowledged = 4; // 0..1 return the banks; 2..3 publish the results.
    CalcGS1LoopParams(assignedRow_);
    CalcS2LoopParams(assignedRow_, 0);
    if ASCEND_IS_AIV {
        vectorService.AllocEventID();
        if (cold && loadThreshold) {
            vectorService.LoadSequenceSplitThresholds(assignedRow_);
        }
        if (!banksPrimed) PrimeLargeBanks();
    } else {
#if KVIP_MATRIX_COLD_KEY_AHEAD
        matmulService.SetColdReadEnd(cold ? end : 0);
#endif
        matmulService.AllocEventID();
    }
    uint32_t loop = 0, scaleLoop = 0;
    ScanSequenceHalf(begin, end, cold ? 0 : 2, loop, scaleLoop, true);
    if ASCEND_IS_AIV {
        vectorService.FreeEventID();
        CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_V>(acknowledged);
    } else {
        matmulService.FreeEventID();
        // Balance both return credits of both vector lanes, including an
        // untouched ping/pong bank on a one-tile job, before the next job.
#if KVIP_BS32_SCORE_WINDOW_ROLES
        for (uint32_t v = 0; v < 1; ++v) {
#else
        for (uint32_t v = 0; v < 2; ++v) {
#endif
            CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT +
                                                               v * Flags::AIV0_AIV1_OFFSET);
            CrossCoreWaitFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(Flags::CROSS_VC_EVENT +
                                                               v * Flags::AIV0_AIV1_OFFSET + 1);
        }
        // These flags, separate from both score buffers, acknowledge both
        // credits. A fast V cannot prime a still-set credit for the next job.
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(acknowledged);
#if !KVIP_BS32_SCORE_WINDOW_ROLES
        CrossCoreSetFlag<Flags::QLI_SYNC_MODE4, PIPE_FIX>(acknowledged + Flags::AIV0_AIV1_OFFSET);
#endif
    }
    PipeBarrier<PIPE_ALL>();
}
} // namespace QLIKernel

namespace {
using namespace AscendC;
using namespace QLICommon;
using Type = QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true, LI_LAYOUT::BSND, LI_LAYOUT::PA_BSND, bfloat16_t,
                     float, float, uint16_t>;
using Indexer = QLIKernel::QuantLightningIndexerKernel<Type>;

struct Inputs {
    __gm__ uint64_t* ptrs;
    __gm__ rotating::Context* ctx;
    __gm__ pipeline_ab::Args* stream;
    __gm__ uint32_t* flags;
    __gm__ uint32_t* stagedMisses;
#if KVIP_BS20_COLD_ROSTER || KVIP_BS20_READY_CLOCKS
    __gm__ uint32_t* roster;
    __aicore__ inline __gm__ uint32_t* ScoreReady(uint32_t row, uint32_t lane) const {
        return roster + 3 * 32 + (row * 2 + lane) * 32;
    }
#if KVIP_BS20_READY_CLOCKS
    __aicore__ inline __gm__ uint64_t* DutyClock(uint32_t row, uint32_t epoch, uint32_t lane) const {
        return reinterpret_cast<__gm__ uint64_t*>(roster + 3 * 32 + 20 * 2 * 32)
               + (((epoch - 1) * 20 + row) * 2 + lane) * 16;
    }
    __aicore__ inline void StampDutyEnd(uint32_t row, uint64_t end) const {
        auto line = DutyClock(row, shape.rounds - 1, 0);
        line[2] = end;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
    }
#endif
#endif
    rotating::RuntimeShape shape;
    uint32_t core, vecLane, helpers;

    __aicore__ inline Inputs(GM_ADDR bindings, GM_ADDR terminal) {
        ptrs = reinterpret_cast<__gm__ uint64_t*>(bindings);
        ctx = reinterpret_cast<__gm__ rotating::Context*>(ptrs[14]);
        auto binding = reinterpret_cast<__gm__ terminal_runtime::Binding*>(terminal);
        stream = reinterpret_cast<__gm__ pipeline_ab::Args*>(binding->pipeline);
        flags = reinterpret_cast<__gm__ uint32_t*>(binding->reserved[2]);
        stagedMisses = reinterpret_cast<__gm__ uint32_t*>(binding->reserved[4]);
#if KVIP_BS20_COLD_ROSTER || KVIP_BS20_READY_CLOCKS
        roster = reinterpret_cast<__gm__ uint32_t*>(binding->reserved[5]);
#endif
        shape = rotating::LoadRuntimeShape(ctx);
        if ASCEND_IS_AIV {
            core = GetBlockIdx() / 2;
            vecLane = GetBlockIdx() % 2;
        } else {
            core = GetBlockIdx();
            vecLane = 0;
        }
        helpers = shape.liCores - shape.batch;
    }

    __aicore__ inline GM_ADDR P(uint32_t i) const {
        return reinterpret_cast<GM_ADDR>(ptrs[i]);
    }

    __aicore__ inline uint32_t End(uint32_t row) const {
        uint32_t end = shape.history;
        if (ptrs[6]) {
            end = Min(end, reinterpret_cast<__gm__ uint32_t*>(ptrs[6])[row]);
        }
        if (ctx->queryEnds) {
            uint32_t upper = 0;
            auto q = reinterpret_cast<__gm__ uint32_t*>(ctx->queryEnds) + 4 * row;
            for (uint32_t j = 0; j < 4; ++j) {
                upper = Max(upper, q[j]);
            }
            end = Min(end, upper);
        }
        return end;
    }

    __aicore__ inline __gm__ uint32_t* Line(uint32_t row, uint32_t slot) const {
        return flags + (row * 8 + slot) * 32;
    }

    __aicore__ inline void Signal(uint32_t row, uint32_t slot, uint32_t value) const {
        auto p = Line(row, slot);
        *p = value;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p), 128);
    }

    __aicore__ inline void Wait(uint32_t row, uint32_t slot, uint32_t value) const {
        auto p = Line(row, slot);
        do {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(p), 128);
        } while (*reinterpret_cast<__gm__ volatile uint32_t*>(p) < value);
    }

    __aicore__ inline void Init(Indexer& op, TPipe& pipe, uint32_t row, bool threshold) const {
        QLITilingData tiling{shape.batch,
                             shape.batch * 4,
                             shape.indexHeads,
                             4,
                             shape.history,
                             2048,
                             shape.liCores,
                             128,
                             shape.history / 128,
                             0,
                             16384,
                             128,
                             shape.resident,
                             0,
                             shape.aicCount};
        op.runtimeShape_ = shape;
        op.rotationContext_ = P(14);
        op.assignedRow_ = row;
        op.sequenceSplit_ = true;
        op.sequenceTopKOnly_ = threshold;
        if ASCEND_IS_AIV {
            op.vectorService.SetStreamingWorkspace(P(15));
        }
        op.Init(P(0), P(1), P(2), P(3), P(4), P(5), P(6), P(7), P(9), P(12), &tiling, &pipe);
        if ASCEND_IS_AIV {
            op.vectorService.SetPrefixStorage(P(13));
            op.vectorService.SetRotationContext(P(14));
        }
    }

    __aicore__ inline bool Trace() const {
        return stream->times && (stream->prefetchCount & 0x80000000U);
    }

    __aicore__ inline void Stamp(uint32_t row, uint32_t q, uint32_t slot, uint64_t value) const {
        auto times = reinterpret_cast<__gm__ uint64_t*>(stream->times) + shape.batch * 64 + (row * 4 + q) * 16;
        times[slot] = value;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(times), 128);
    }

};

__aicore__ inline void Score(const Inputs& input, uint32_t row, large_li::Slice slice, bool cold) {
    if (slice.begin == slice.end) {
        return;
    }
    TPipe pipe;
    Indexer op;
    input.Init(op, pipe, row, false);
    op.ProcessLargeScore(slice.begin, slice.end, cold);
    pipe.Destroy();
}

struct RowPlan {
    uint32_t row, start, end, tiles, quota;
    large_li::Slice recent;
#if KVIP_EXPERIMENT_BS20_ROLL
    bool rollingHelpers;
#endif
};

template <bool Cold> __aicore__ inline RowPlan RowCost(const Inputs& input, uint32_t row) {
    uint32_t upper = input.End(row);
    RowPlan plan{};
    plan.row = row;
    if constexpr (Cold) {
        plan.start = input.shape.resident / 128;
        plan.end = Max(plan.start, large_li::CeilDiv(upper, 128));
    } else {
        plan.end = large_li::CeilDiv(Min(input.shape.resident, upper), 128);
        auto recent = kvip_recent_index::Tiles(kvip_recent_index::RecentRange(input.ctx, row, upper));
        plan.recent = {recent.begin, recent.end};
    }
    plan.tiles = plan.end - plan.start;
    return plan;
}

// Read the immutable per-request lengths at kernel entry, without waiting for
// a peer. Rank active work across the batch, then balance each helper and its
// at most seven rows. Owners and helpers derive identical physical boundaries.
template <bool Cold>
__aicore__ inline uint32_t Plan(const Inputs& input, bool helper, RowPlan* plans, uint32_t& own) {
    own = 0;
    if (!input.helpers) {
        plans[0] = RowCost<Cold>(input, input.core);
        return 1;
    }
#if KVIP_LARGE_MATRIX_LI
    // The fixed-shape replay certifies equal cold page counts before capture.
    // For BS24 and BS28 every helper has exactly three or seven rows. Both
    // sides derive the original quota from their own row. The general path
    // reads every row's GM length before detecting that the counts are equal.
    if constexpr (Cold) {
        if (input.shape.batch == 24 || input.shape.batch == 28) {
            const uint32_t count = input.shape.batch / input.helpers;
            const uint32_t first = helper ? input.core - input.shape.batch : input.core;
            RowPlan same = RowCost<true>(input, first);
            same.quota = same.tiles / (count + 1);
            plans[0] = same;
            if (helper) {
                for (uint32_t i = 1; i < count; ++i) {
                    plans[i] = same;
                    plans[i].row = first + i * input.helpers;
                }
            }
            return count;
        }
    }
#endif
    uint32_t costs[32], order[32];
    for (uint32_t row = 0; row < input.shape.batch; ++row) {
        auto plan = RowCost<Cold>(input, row);
        costs[row] = plan.tiles + plan.recent.end - plan.recent.begin;
    }
    uint32_t same = 1;
    while (same < input.shape.batch && costs[same] == costs[0]) ++same;
    if (same == input.shape.batch) {
        const uint32_t first = helper ? input.core - input.shape.batch : input.core % input.helpers;
        uint32_t count = 0, maxFixed = 0;
        for (uint32_t row = first; row < input.shape.batch; row += input.helpers) {
            auto& plan = plans[count];
            if constexpr (Cold) {
                plan = {};
                plan.row = row;
                plan.start = input.shape.resident / 128;
                plan.tiles = costs[0];
                plan.end = plan.start + plan.tiles;
#if KVIP_EXPERIMENT_BS20_ROLL
                plan.rollingHelpers = rolling20::Eligible(input.shape.batch, input.shape.rounds, plan.tiles);
#endif
            } else {
                plan = RowCost<false>(input, row);
                maxFixed = Max(maxFixed, plan.recent.end - plan.recent.begin);
            }
            if (!helper && row == input.core) own = count;
            ++count;
        }
        // For N equal totals T, the helper must process N*(T-owner) tiles.
        const uint32_t budget = Max(maxFixed, large_li::CeilDiv(count * costs[0], count + 1));
        for (uint32_t i = 0; i < count; ++i) plans[i].quota = costs[0] - budget;
        return count;
    }
    large_li::RankRows(costs, input.shape.batch, order);
    // A primary finds its rank so that it joins exactly its assigned helper.
    uint32_t rank = 0;
    if (!helper) {
        while (order[rank] != input.core) {
            ++rank;
        }
    }
    uint32_t first = helper ? input.core - input.shape.batch : rank % input.helpers;
    uint32_t total[7], fixed[7], count = 0;
    for (uint32_t i = first; i < input.shape.batch; i += input.helpers) {
        auto& plan = plans[count];
        plan = RowCost<Cold>(input, order[i]);
        fixed[count] = plan.recent.end - plan.recent.begin;
        total[count] = costs[plan.row];
        if (!helper && plan.row == input.core) {
            own = count;
        }
        ++count;
    }
    uint32_t budget = large_li::OwnerBudget(total, fixed, count);
    for (uint32_t i = 0; i < count; ++i) {
        plans[i].quota = large_li::SuffixQuota(plans[i].tiles, fixed[i], budget);
    }
    return count;
}

__aicore__ inline void Hot(const Inputs& input, const RowPlan& plan, bool helper) {
    uint32_t cut = plan.end - plan.quota;
    if (!helper) {
        if ASCEND_IS_AIV {
            if (!input.vecLane) {
                for (uint32_t f = 0; f < 8; ++f) {
                    input.Signal(plan.row, f, 0);
                }
            }
        }
        if (cut || plan.recent.begin != plan.recent.end) {
            // Hot and recent ranges share a Q row and the same UB/L1 layout.
            TPipe pipe;
            Indexer op;
            input.Init(op, pipe, plan.row, false);
            op.ProcessLargeScore(0, cut, false);
            op.ProcessLargeScore(plan.recent.begin, plan.recent.end, false);
            pipe.Destroy();
        }
    } else {
        Score(input, plan.row, {cut, plan.end}, false);
    }
}

__aicore__ inline void Threshold(const Inputs& input, uint32_t row, bool helper) {
    if ASCEND_IS_AIV {
        const uint32_t first = input.vecLane * 2 + uint32_t(helper);
        const uint32_t count = !helper && row >= input.helpers ? 2 : 1;
        TPipe pipe;
        Indexer op;
        input.Init(op, pipe, row, true);
        for (uint32_t q = first; q < first + count; ++q) {
            if (input.Trace()) {
                input.Stamp(row, q, 0, GetSystemCycle());
            }
            op.ProcessLargeThreshold(q);
            if (input.Trace()) {
                input.Stamp(row, q, 1, GetSystemCycle());
            }
            input.Signal(row, q, 1);
        }
        pipe.Destroy();
    }
}

__aicore__ inline void PublishProgress(const Inputs& input, uint32_t row, uint32_t first, uint32_t count,
                                       uint32_t end) {
    auto progress = reinterpret_cast<__gm__ uint32_t*>(input.ctx->progress) + row * 4 * 32;
    for (uint32_t q = first; q < first + count; ++q) {
        progress[q * 32] = end * 128;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(progress + q * 32), 128);
    }
}

__aicore__ inline void JoinThreshold(const Inputs& input, uint32_t row) {
#if KVIP_LARGE_MATRIX_LI
    // Only the vector stage reads the seed thresholds. Cube can enter cold
    // score setup early. Fixpipe still waits for both vector lanes' UB credits.
    if ASCEND_IS_AIC {
        if (input.shape.batch != 20) return;
    }
#endif
    for (uint32_t q = 0; q < 4; ++q) {
        input.Wait(row, q, 1);
    }
}

__aicore__ inline void ColdHelper(const Inputs& input, const RowPlan& plan, uint32_t epoch, uint32_t planCount) {
    const auto span = large_li::Window(plan.start, plan.end, input.shape.rounds, epoch);
    const uint32_t suffix = large_li::LaterSuffix(span, plan.start, plan.tiles, plan.quota, planCount, epoch);
    if (suffix) {
        Score(input, plan.row, {span.end - suffix, span.end}, true);
        if ASCEND_IS_AIV {
            input.Signal(plan.row, 6 + input.vecLane, epoch);
        }
    }
}

__aicore__ inline void FinishPair(const Inputs& input, const RowPlan& plan, Indexer& op, uint32_t epoch) {
    // The posting core needs both winner lists and both metadata writes. The
    // second vector may immediately start scoring its next range after this.
    auto line = input.Line(plan.row, 5);
    auto& vec = op.vectorService;
    if (input.vecLane) {
        if (input.Trace()) {
            line[1] = vec.incrementalCalls_;
            line[2] = vec.incrementalScanned_;
            line[3] = vec.incrementalCandidates_;
        }
        input.Signal(plan.row, 5, epoch);
        return;
    }
    input.Wait(plan.row, 5, epoch);
    if (input.Trace()) {
        auto event = reinterpret_cast<__gm__ rotating::Event*>(input.ctx->events) +
                     epoch * input.shape.serviceLanes + plan.row;
        auto stamp = reinterpret_cast<__gm__ uint64_t*>(event->pad);
        stamp[3] = GetSystemCycle();
        stamp[4] = uint64_t(vec.incrementalCalls_ + line[1]) |
                   (uint64_t(vec.incrementalScanned_ + line[2]) << 16) |
                   (uint64_t(vec.incrementalCandidates_ + line[3]) << 40);
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(event), 128);
    }
#if KVIP_BS20_COLD_ROSTER
    vec.PostWindow(epoch, 0, plan.row);
#else
    vec.PostWindow(epoch, 0);
#endif
}

#if KVIP_BS20_COLD_ROSTER
__aicore__ inline uint32_t Duty(const Inputs& input, uint32_t epoch) {
    return input.roster[(epoch - 1) * 32 + input.core];
}

__aicore__ inline void ServiceDuty(const Inputs& input, uint32_t row, Indexer& op, uint32_t epoch) {
    // Hot cleared the LI2 flags on the same stream. Q0 is signalled only
    // after this invocation's owner reset both score-ready lines.
    auto ready = input.ScoreReady(row, input.vecLane);
    if (row != input.core) {
        input.Wait(row, 0, 1);
        do {
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ready), 128);
        } while (*reinterpret_cast<__gm__ volatile uint32_t*>(ready) < epoch);
    }
    const auto plan = RowCost<true>(input, row);
    const auto span = large_li::Window(plan.start, plan.end, input.shape.rounds, epoch);
    op.vectorService.AllocEventID();
    op.vectorService.AdvanceLargeWindowPair(row, epoch, span.end * 128
#if KVIP_BS20_READY_CLOCKS
        , input.DutyClock(row, epoch, input.vecLane)
#elif KVIP_TEST_SIBLING_TRACE
        , reinterpret_cast<__gm__ uint64_t*>(ready)[1 + 3 * (epoch - 1)]
        , reinterpret_cast<__gm__ uint64_t*>(ready)[2 + 3 * (epoch - 1)]
#endif
    );
    // Publish only the service cursor. A score producer may already be a
    // window ahead, but must never expose that later frontier to this Post.
    PublishProgress(input, row, input.vecLane * 2, 2, span.end);
    FinishPair(input, plan, op, epoch);
    op.vectorService.FreeEventID();
    if (!input.vecLane && epoch + 1 == input.shape.rounds && input.Trace()) {
        const uint64_t end = GetSystemCycle();
#if KVIP_BS20_READY_CLOCKS
        input.StampDutyEnd(row, end);
#else
        for (uint32_t q = 0; q < 4; ++q) input.Stamp(row, q, 3, end);
#endif
    }
}
#endif

#if KVIP_BS32_SCORE_WINDOW_ROLES
#include "indexer/large_bs_split_owner.h"
#else
__aicore__ inline void ColdOwner(const Inputs& input, const RowPlan& plan, uint32_t planCount) {
    JoinThreshold(input, plan.row);
    TPipe pipe;
    Indexer op;
    input.Init(op, pipe, plan.row, false);
    const bool overlap = large_li::CanOverlapBanks(plan.tiles, plan.quota, input.shape.rounds);
    if ASCEND_IS_AIV {
        if (overlap) QLIKernel::PrimeLargeBanks();
        if (!input.vecLane) {
            if (input.Trace()) {
                uint64_t start = GetSystemCycle();
#if KVIP_BS20_READY_CLOCKS
                auto line = reinterpret_cast<__gm__ uint64_t*>(input.ScoreReady(plan.row, 0));
                line[10] = start;
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(line), 128);
#else
                for (uint32_t q = 0; q < 4; ++q) {
                    input.Stamp(plan.row, q, 2, start);
                }
#endif
            }
            PublishProgress(input, plan.row, 0, 4, plan.start);
            op.vectorService.AllocEventID();
            op.vectorService.RotateFetch(0, 0);
            op.vectorService.FreeEventID();
        }
    }
    bool thresholdLoaded = false;
    for (uint32_t epoch = 1; epoch < input.shape.rounds; ++epoch) {
        const auto span = large_li::Window(plan.start, plan.end, input.shape.rounds, epoch);
        const uint32_t suffix =
#if KVIP_EXPERIMENT_BS20_ROLL
            plan.rollingHelpers ? rolling20::Suffix(plan.row, epoch, plan.start, plan.end) :
#endif
            large_li::LaterSuffix(span, plan.start, plan.tiles, plan.quota, planCount, epoch);
        const uint32_t cut = span.end - suffix;
#if KVIP_BS32_STREAM_RANK
        if ASCEND_IS_AIV { op.vectorService.BeginStreamRank(span.begin, cut); }
#endif
#if KVIP_TEST_SIBLING_TRACE
        uint64_t scoreBegin = 0, scoreEnd = 0;
        if ASCEND_IS_AIV { scoreBegin = GetSystemCycle(); }
#endif
        if (span.begin < cut) {
            op.ProcessLargeScore(span.begin, cut, true, !thresholdLoaded, overlap);
            thresholdLoaded = true;
        }
        if ASCEND_IS_AIV {
#if KVIP_TEST_SIBLING_TRACE
            scoreEnd = GetSystemCycle();
#endif
            // After ProcessLargeScore acknowledges BOTH old credits per lane,
            // the cube may fill the next two banks while these lanes rank the
            // current window and its single owner rings the doorbell.
            if (overlap && epoch + 1 < input.shape.rounds) QLIKernel::PrimeLargeBanks();
            // One scorer always produces Q0/Q1; its sibling produces Q2/Q3.
            // Only the matching helper's suffix contributes to this pair.
            if (suffix) {
                input.Wait(plan.row, 6 + input.vecLane, epoch);
            }
#if KVIP_BS20_COLD_ROSTER || KVIP_BS20_READY_CLOCKS
            auto ready = input.ScoreReady(plan.row, input.vecLane);
#if KVIP_TEST_SIBLING_TRACE
            auto clock = reinterpret_cast<__gm__ uint64_t*>(ready) + 1 + 3 * (epoch - 1);
            clock[0] = scoreBegin;
            clock[1] = scoreEnd;
            clock[2] = GetSystemCycle();
#endif
            ready[0] = epoch;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ready), 128);
#endif
#if KVIP_BS20_COLD_ROSTER
            const uint32_t row = Duty(input, epoch);
            if (row < input.shape.batch) ServiceDuty(input, row, op, epoch);
#else
            PublishProgress(input, plan.row, input.vecLane * 2, 2, span.end);
            op.vectorService.AllocEventID();
            op.vectorService.AdvanceLargeWindowPair(plan.row, epoch, span.end * 128
#if KVIP_BS20_READY_CLOCKS
                                                    , input.DutyClock(plan.row, epoch, input.vecLane)
#elif KVIP_TEST_SIBLING_TRACE
                                                    , scoreBegin, scoreEnd
#endif
            );
            FinishPair(input, plan, op, epoch);
            op.vectorService.FreeEventID();
#endif
        }
    }
    if ASCEND_IS_AIV {
        if (input.stagedMisses) {
            // Probe once; a late row, an outstanding own Post or an ineligible Q
            // simply defers its exact classification to its original tail owner.
            auto last = reinterpret_cast<__gm__ rotating::Event*>(input.ctx->events) +
                        (input.shape.rounds - 1) * input.shape.serviceLanes;
            const uint32_t peer = (plan.row + input.shape.batch / 2) % input.shape.batch;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(last + peer), 128);
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(last + plan.row), 128);
            auto events = reinterpret_cast<__gm__ volatile rotating::Event*>(last);
            if (!events[peer].complete && events[plan.row].complete) {
                auto ends = reinterpret_cast<__gm__ const uint32_t*>(input.ctx->queryEnds);
                const uint32_t scan = large_li::ScanHistory(input.shape, ends, plan.row);
                op.vectorService.AllocEventID();
                for (uint32_t q = 2 * input.vecLane; q < 2 * input.vecLane + 2; ++q) {
                    const uint32_t query = plan.row * 4 + q;
                    const uint32_t valid = ends ? Min(ends[query], input.shape.history) : input.shape.history;
                    const uint32_t staged = op.vectorService.StagePublishedLargeMisses(
                        query, scan, valid, input.stagedMisses);
                    if (staged) input.Signal(plan.row, q, staged);
                }
                op.vectorService.FreeEventID();
            }
        }
    }
    pipe.Destroy();
    if ASCEND_IS_AIV {
#if !KVIP_BS20_COLD_ROSTER
        if (!input.vecLane && input.Trace()) {
            uint64_t end = GetSystemCycle();
#if KVIP_BS20_READY_CLOCKS
            input.StampDutyEnd(plan.row, end);
#else
            for (uint32_t q = 0; q < 4; ++q) {
                input.Stamp(plan.row, q, 3, end);
            }
#endif
        }
#endif
    }
}
#endif
#if KVIP_EXPERIMENT_BS20_ROLL
__aicore__ inline void ScoreRollingSuffixes(const Inputs& input, const RowPlan& range) {
    const uint32_t helper = input.core - input.shape.batch;
    for (uint32_t epoch = 1; epoch < input.shape.rounds; ++epoch) {
        const auto span = large_li::Window(range.start, range.end, input.shape.rounds, epoch);
        for (uint32_t visit = 0; visit < 2; ++visit) {
            const uint32_t row = rolling20::Row(helper, epoch, visit);
            if (row == input.shape.batch) break;
            const uint32_t suffix = rolling20::Suffix(row, epoch, range.start, range.end);
            if (epoch == 1) {
                JoinThreshold(input, row);
            } else if (rolling20::Helper(row, epoch - 1) != helper) {
                // Complete the previous writer's per-lane publication before
                // replacing its epoch, even if our own score range is ready.
                if ASCEND_IS_AIV { input.Wait(row, 6 + input.vecLane, epoch - 1); }
            }
            Score(input, row, {span.end - suffix, span.end}, true);
            if ASCEND_IS_AIV { input.Signal(row, 6 + input.vecLane, epoch); }
        }
    }
}
#endif
} // namespace
#endif

#if !KVIP_BS32_SCORE_WINDOW_ROLES
#if !KVIP_LARGE_FOUR_WINDOW_CREDIT
extern "C" __global__ __aicore__ void v9_li_large_hot(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Inputs input(bindings, terminal);
    bool helper = input.core >= input.shape.batch;
    RowPlan plans[7];
    uint32_t own;
    uint32_t planCount = Plan<false>(input, helper, plans, own);
    if (helper) {
        for (uint32_t i = 0; i < planCount; ++i) {
            Hot(input, plans[i], true);
        }
    } else {
        Hot(input, plans[own], false);
    }
#endif
}

#endif
extern "C" __global__ __aicore__ void v9_li_large_threshold_cold(GM_ADDR bindings, GM_ADDR terminal) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    Inputs input(bindings, terminal);
    bool helper = input.core >= input.shape.batch;
    uint32_t first = helper ? input.core - input.shape.batch : input.core;
#if KVIP_BS20_COLD_ROSTER
    if ASCEND_IS_AIV {
        if (!helper && !input.vecLane) {
            for (uint32_t lane = 0; lane < 2; ++lane) {
                auto ready = input.ScoreReady(first, lane);
                ready[0] = 0;
                kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ready), 128);
            }
        }
    }
#endif
    Threshold(input, first, helper);
    RowPlan plans[7];
    uint32_t own;
    uint32_t planCount = Plan<true>(input, helper, plans, own);
    if (!helper) {
        ColdOwner(input, plans[own], planCount);
    } else {
#if KVIP_EXPERIMENT_BS20_ROLL
        if (plans[0].rollingHelpers) {
            ScoreRollingSuffixes(input, plans[0]);
            return;
        }
#endif
        // Finish the current window for every assigned row before moving to
        // the next window. Rows with no suffix never wait for this helper.
        bool ready[7]{};
        for (uint32_t epoch = 1; epoch < input.shape.rounds; ++epoch) {
            for (uint32_t i = 0; i < planCount; ++i) {
                if (!plans[i].quota) {
                    continue;
                }
                if (!ready[i]) {
                    JoinThreshold(input, plans[i].row);
                    ready[i] = true;
                }
                ColdHelper(input, plans[i], epoch, planCount);
            }
#if KVIP_BS20_COLD_ROSTER
            // Finish EVERY assigned suffix first. Never wait for another
            // row's service with an unpublished suffix or a held result bank.
            if ASCEND_IS_AIV {
                const uint32_t row = Duty(input, epoch);
                if (row < input.shape.batch) {
                    TPipe pipe;
                    Indexer op;
                    input.Init(op, pipe, row, false);
                    ServiceDuty(input, row, op, epoch);
                    pipe.Destroy();
                }
            }
#endif
        }
    }
#endif
}
#endif
