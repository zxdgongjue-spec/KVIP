// SPDX-License-Identifier: Apache-2.0
#pragma once

constexpr uint32_t kPairTopK = 2048;
constexpr uint32_t kPairRowWords = 2 * kPairTopK;
using PairType = QLICommon::QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true,
    QLICommon::LI_LAYOUT::BSND, QLICommon::LI_LAYOUT::PA_BSND, bfloat16_t, float, float, uint16_t>;
using PairVector = QLIKernel::QLIVector<PairType>;

__aicore__ inline void InitPairVector(PairVector& op, TPipe& pipe, QLICommon::ConstInfo& ci,
        QLITilingData& tiling, __gm__ pipeline_ab::Args* args, __gm__ rotating::Context* ctx) {
    constexpr uint32_t mSize = 64, s2Size = 128;
    static_assert(mSize * s2Size == 2 * kPairRowWords, "private bank holds two final lists and two miss lists");
    ci.gSize = ci.qHeadNum = 32;
    ci.kHeadNum = 1;
    ci.headDim = 128;
    ci.mBaseSize = mSize;
    ci.s1BaseSize = 2;
    ci.s2BaseSize = s2Size;
    ci.sparseCount = kPairTopK;
    ci.kSeqSize = ctx->shape.history;
    ci.kCacheBlockSize = 128;
    ci.maxBlockNumPerBatch = ci.kSeqSize / ci.kCacheBlockSize;
    op.SetStreamingWorkspace(reinterpret_cast<GM_ADDR>(args));
    op.InitParams(ci, &tiling, false);
    op.InitBuffers(&pipe, false);
    op.SetRotationContext(reinterpret_cast<GM_ADDR>(ctx));
    GlobalTensor<uint16_t> scores;
    GlobalTensor<bfloat16_t> weights;
    GlobalTensor<float> queryScale, keyScale;
    GlobalTensor<int32_t> output, blocks;
    output.SetGlobalBuffer(reinterpret_cast<__gm__ int32_t*>(ctx->selected));
    op.InitVecWorkspaceTensor(scores);
    op.InitVecInputTensor(weights, queryScale, keyScale, output, blocks);
    op.AllocEventID();
}

// bank is private to this (row,Q). Other Qs only consume the published counts and tags.
__aicore__ inline void CollectFinal(__gm__ terminal_runtime::Binding* r, __gm__ rotating::Context* ctx,
        uint32_t row, uint32_t q, RowState& saved, PairVector& op, LocalTensor<uint32_t> bank) {
    const auto shape = rotating::LoadRuntimeShape(ctx);
    const uint32_t query = row * 4 + q;
    auto flags = reinterpret_cast<__gm__ uint32_t*>(r->flags) + terminal_runtime::RowFlagOffset(row);
    auto ts = reinterpret_cast<__gm__ uint64_t*>(r->times) + terminal_runtime::QueryTraceOffset(row, q);
    const bool profile = r->options & 1U;
    if (profile || r->reserved[8]) ts[0] = GetSystemCycle();
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(flags + q * 32), 128);
    saved.generation = flags[q * 32 + 1] + 1;
    saved.priorJournalCount = ctx->mappingJournal
        ? (reinterpret_cast<__gm__ volatile rotating::MappingJournal*>(ctx->mappingJournal) + row)->count : 0;
    saved.priorSlots = (reinterpret_cast<__gm__ volatile rotating::Row*>(ctx->rows) + row)->slots;
    saved.scan = large_li::ScanHistory(shape, reinterpret_cast<__gm__ const uint32_t*>(ctx->queryEnds), row);
    auto header = op.IncrementalMeta(query);
    auto ready = reinterpret_cast<__gm__ uint32_t*>(r->reserved[2]) + (row * 8 + q) * 32;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ready), 128);
    const uint32_t marker = *reinterpret_cast<__gm__ volatile uint32_t*>(ready);
    saved.staged = r->reserved[4] && large_li::HasStagedMisses(marker);
    if (profile) ts[1] = GetSystemCycle();
    if (saved.staged) {
        saved.candidateCount = marker - large_li::kStagedBase;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(header), 128);
        header[3] = saved.candidateCount;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(header), 128);
        op.LoadPairWinners(query, bank);
        GlobalTensor<uint32_t> misses;
        misses.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(r->reserved[4]) + query * kPairTopK);
        if (saved.candidateCount) DataCopy(bank[kPairTopK], misses, (saved.candidateCount + 7) / 8 * 8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    } else {
        saved.topError = op.template TerminalQueryRuntime<true>(query, saved.scan);
        saved.candidateCount = reinterpret_cast<__gm__ volatile uint32_t*>(header)[6];
        DataCopy(bank, op.TerminalIds(), kPairTopK);
        if (saved.candidateCount) DataCopy(bank[kPairTopK], op.TerminalCompact(), (saved.candidateCount + 7) / 8 * 8);
        PipeBarrier<PIPE_V>();
    }
    if (profile) ts[2] = GetSystemCycle();
    Signal(flags, q, saved.generation);
}

// Restore the native unfiltered input when either row may need extended slots.
__aicore__ inline void SpillForCapacity(__gm__ rotating::Context* ctx, uint32_t row, uint32_t q,
        const RowState& state, LocalTensor<uint32_t> bank) {
    if (state.staged) return;
    const uint32_t offset = (row * 4 + q) * kPairTopK;
    GlobalTensor<uint32_t> winners, misses;
    winners.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->selected) + offset);
    misses.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->locations) + offset);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    DataCopy(winners, bank, kPairTopK);
    if (state.candidateCount) DataCopy(misses, bank[kPairTopK], (state.candidateCount + 7) / 8 * 8);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
    WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
}
