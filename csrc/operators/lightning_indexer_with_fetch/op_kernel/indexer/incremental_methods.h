bool taggedLocations_=false;
__aicore__ inline void TagResident(uint32_t query) {
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    auto work=reinterpret_cast<__gm__ pipeline_ab::Args*>(streamingWorkspace_);
    bool profile=streamingWorkspace_ && (work->prefetchCount&0x80000000U);
    auto ticks=streamingWorkspace_?reinterpret_cast<__gm__ uint64_t*>(work->times)+uint64_t(runtimeShape_.batch)*64+uint64_t(query)*16:nullptr;
    if(profile)ticks[12]=GetSystemCycle();
    uint32_t b=query/4,owner=ctx->rowOwners?reinterpret_cast<__gm__ uint32_t*>(ctx->rowOwners)[b]:b;
    uint32_t tailBegin=0,tailEnd=0;
    if(ctx->tailBounds){auto bounds=reinterpret_cast<__gm__ uint32_t*>(ctx->tailBounds)+b*2;tailBegin=bounds[0];tailEnd=bounds[1];
        uint32_t capacity=(ctx->outputStride?ctx->outputStride:runtimeShape_.resident)-runtimeShape_.resident;
        tailEnd=Min(tailEnd,Min(runtimeShape_.history,tailBegin+capacity));}
    LocalTensor<uint32_t> hot,reserved;uint32_t chunk;
    if(streamingTopkOnly_){hot=streamingValid_;reserved=streamingReserved_;chunk=8192;}
    else {
        PipeBarrier<PIPE_ALL>();
        // ProcessVec1 has returned the MM result banks to the AIC. Fixpipe
        // may already write the next tile there while resident TopK runs;
        // an AIV pipe barrier cannot reclaim those cross-core buffers.
        // TopK is finished here, so its scratch is private until tagging ends.
        hot=topkSharedTmpLocal_;
        reserved=mrgValueLocal_.template ReinterpretCast<uint32_t>();
        chunk=4096;
    }
    GlobalTensor<uint32_t> h,r;
    if(ctx->hotValid)h.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->hotValid)+uint64_t(owner)*runtimeShape_.resident);
    if(ctx->reservedHot)r.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->reservedHot)+uint64_t(b)*runtimeShape_.resident);
    for(uint32_t base=0;base<runtimeShape_.resident;base+=chunk){
        // EVENT_ID4 already carries ProcessTopK's next-query signal here.
        // Use the balanced scratch-copy event so this wait cannot consume
        // that older signal and overwrite metadata still read by tagging.
        if(base){SetFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);WaitFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);}
        uint32_t n=Min(chunk,runtimeShape_.resident-base);
        if(!base && streamingTopkOnly_ && streamingPrefetched_) {}
        else {if(ctx->hotValid)DataCopy(hot,h[base],n);if(ctx->reservedHot)DataCopy(reserved,r[base],n);}
        if(!ctx->hotValid)Duplicate(hot,uint32_t(1),n);if(!ctx->reservedHot)Duplicate(reserved,UINT32_MAX,n);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID4);WaitFlag<HardEvent::MTE2_V>(EVENT_ID4);
        kvip_prefetch_rank::TagResidentHalf(reinterpret_cast<__ubuf__ uint32_t*>(indicesOutLocal_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(hot.GetPhyAddr()),reinterpret_cast<__ubuf__ int32_t*>(reserved.GetPhyAddr()),base,n,tailBegin,tailEnd);
    }
    PipeBarrier<PIPE_V>();streamingPrefetched_=false;
    if(profile){SetFlag<HardEvent::V_S>(EVENT_ID4);WaitFlag<HardEvent::V_S>(EVENT_ID4);ticks[13]=GetSystemCycle();kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(ticks),128);}
}
// Optimized B window path; A retains methods.h for the fixed comparison.
bool incrementalIdsPending_=false;
// Do not consume the primed LI/TopK events (MTE3_V 3, 4, 7).
static constexpr uint32_t WINDOW_COLD_OUTPUT_EVENT = EVENT_ID1;
bool coldOutputPending_=false;
__aicore__ inline void JoinColdOutput() {
    static_assert(WINDOW_COLD_OUTPUT_EVENT != TOPK_MTE3_V_EVENT &&
                  WINDOW_COLD_OUTPUT_EVENT != VEC1_MTE3_V_EVENT &&
                  WINDOW_COLD_OUTPUT_EVENT != VEC1_MTE3_V_EVENT + 1);
    if (coldOutputPending_) {
        WaitFlag<HardEvent::MTE3_V>(WINDOW_COLD_OUTPUT_EVENT);
        coldOutputPending_ = false;
    }
}
bool mappedExport_=false;uint32_t mappedValid_=0;
// QLIVector member: called after ID recovery while the complete Q is in UB.
bool exportWindowCold_=false;bool rankTrace_=false;
uint32_t rankedEpoch_=0;bool windowCoveredEmpty_=false;
__aicore__ inline uint32_t WindowRank(__gm__ rotating::Context* ctx, uint32_t valid,
    uint32_t end0, uint32_t end1, uint32_t half, kvip_recent_index::Range recent, uint32_t& covered) const {
    const auto resident = runtimeShape_.resident;
    const auto initial = kvip_coverage::Covered(0, 0, resident, valid, 0, recent.begin, recent.end);
    covered = kvip_coverage::Covered(end0, end1, resident, valid, half, recent.begin, recent.end);
    return kvip_coverage::Rank(covered, initial, valid, ctx->prefetchRankStart ? uint32_t(ctx->prefetchRankStart) : 1024);
}
template<bool LargeFinal = false>
__aicore__ inline void ExportWindowCold(uint32_t query, uint32_t cutoff = 0) {
    // Even a window with zero newly compacted scores exports the saved TopK.
    // Its output bank may still feed the preceding Q's asynchronous DMA.
    JoinColdOutput();
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    uint32_t valid=ctx->queryEnds?reinterpret_cast<__gm__ uint32_t*>(ctx->queryEnds)[query]:runtimeShape_.history;
    if(valid>runtimeShape_.history)valid=runtimeShape_.history;
    // The complete Top2048 remains untouched for the next incremental window.
    auto compact=incrementalNew_.template ReinterpretCast<uint32_t>();
    auto recent=kvip_recent_index::RecentRange(ctx,query/4,valid);
    uint32_t coveredCount;
    uint32_t rank=WindowRank(ctx, valid, rankEnd0_, rankEnd1_, rankHalf_, recent, coveredCount);
    if(rankTrace_ && rankedEpoch_<32) {
        uint32_t ready=kvip_coverage::Covered(uint32_t(rankReady_),uint32_t(rankReady_>>32),runtimeShape_.resident,valid,rankHalf_,recent.begin,recent.end);
        uint64_t record=uint64_t(ready)|(uint64_t(coveredCount)<<18)|(uint64_t(rank)<<36);
        if(runtimeShape_.history>=(1U<<18))
            record=(1ULL<<63)|uint64_t(ready)|(uint64_t(coveredCount)<<26)|(uint64_t(rank-1)<<52);
        auto trace=reinterpret_cast<__gm__ uint64_t*>(ctx->incremental+
            runtimeShape_.batch*(512+4*2048*6+1024+(runtimeShape_.history+255)/256*32));
        trace[query*32+rankedEpoch_]=record;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(trace+query*32+rankedEpoch_),8);
    }
    uint32_t b=query/4;
    auto covered=reinterpret_cast<__gm__ uint32_t*>(kvip_prefetch_rank::CoveredAddress(
        ctx->incremental,runtimeShape_.batch,runtimeShape_.history,b));
    uint64_t rankClocks[5];
    uint32_t bitmapLength=runtimeShape_.history, limit=ctx->windowLimit/4, minimum=limit/2, rankCut=UINT32_MAX;
#if KVIP_PARALLEL_TERMINAL
    if (rankedEpoch_==runtimeShape_.rounds) {
        // PackUncovered masks all IDs >= valid before consulting this row.
        bitmapLength=valid;
        rank=2048;
        limit=2048;
        minimum=0;
    }
#elif KVIP_URMA_WINDOW_LI
    bitmapLength=valid?valid:runtimeShape_.history;
    rankCut=windowRankCut_;
#endif
    uint32_t count;
    if (LargeFinal && cutoff && valid <= 131072) {
        count = kvip_prefetch_rank::CollectPositiveFinalMisses(
            indicesOutLocal_, compact, topkSharedTmpLocal_[128], covered, valid);
    } else {
        count = kvip_prefetch_rank::SelectBitmap(indicesOutLocal_, scoreOutLocal_, compact,
            topkSharedTmpLocal_[128], covered, bitmapLength, valid, rank, limit,
            rankTrace_ ? rankClocks : nullptr, minimum, windowCoveredEmpty_, rankCut);
    }
    if(rankTrace_) {
        uint64_t delta[3]={rankClocks[1]-rankClocks[0],rankClocks[4]-rankClocks[1],1};
        for(uint32_t k=0;k<3;++k) {
            if(incrementalMetadataActive_) {
                uint32_t i=incrementalMetadataIndex_*16+5+k;
                incrementalMetadata_.SetValue(i,incrementalMetadata_.GetValue(i)+delta[k]);
            } else {
                auto meta=IncrementalMeta(query);meta[5+k]+=delta[k];
            }
        }
    }
    mappedExport_=true;
    if(incrementalMetadataActive_)incrementalMetadata_.SetValue(incrementalMetadataIndex_*16+3,count);
    else {auto meta=IncrementalMeta(query);meta[3]=count;kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);}
#if KVIP_PARALLEL_TERMINAL
    if(count && rankedEpoch_!=runtimeShape_.rounds) {
        GlobalTensor<uint32_t> jobs;jobs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(rankedEpoch_==runtimeShape_.rounds?ctx->sourceBlocks:ctx->locations)+query*2048);
#else
    if(count) {
        GlobalTensor<uint32_t> jobs;jobs.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->locations)+query*2048);
#endif
        SetFlag<HardEvent::V_MTE3>(EVENT_ID5);WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
        DataCopy(jobs,compact,(count+7)/8*8);
        if(mappedExport_){SetFlag<HardEvent::MTE3_V>(WINDOW_COLD_OUTPUT_EVENT);coldOutputPending_=true;}
        else {SetFlag<HardEvent::MTE3_V>(EVENT_ID5);WaitFlag<HardEvent::MTE3_V>(EVENT_ID5);}
    }
}
__aicore__ inline GM_ADDR WindowTopkPrefix() {
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    return reinterpret_cast<GM_ADDR>(ctx->incremental)+runtimeShape_.batch*512;
}
#if KVIP_LARGE_BATCH_LI || KVIP_PARALLEL_TERMINAL
__aicore__ inline void LoadPublishedLargeIds(uint32_t query) {
    constexpr uint32_t prefixBytes = 4 * 2048 * 6 + 1024;
    auto row = WindowTopkPrefix() + uint64_t(query / 4) * prefixBytes;
    GlobalTensor<uint32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(row + 4 * 2048 * 2) + (query % 4) * 2048);
    DataCopy(indicesOutLocal_, ids, 2048);
}
#endif

// Included in QLIVector. Use the existing merge/output/TopK scratch buffers.
// Raw scores and predicates die before TopK reuses its scratch. ID maps
// follow the LI trunk geometry; optional next-Q input uses only spare LI UB.
uint32_t rankEnd0_=0,rankEnd1_=0,rankHalf_=0;uint64_t rankReady_=0;
uint32_t incrementalCalls_=0,incrementalScanned_=0,incrementalCandidates_=0;
TBuf<TPosition::VECCALC> incrementalIdsBuf_;
LocalTensor<uint32_t> incrementalOld_;
LocalTensor<uint16_t> incrementalNew_;
LocalTensor<uint64_t> incrementalMetadata_;
bool incrementalMetadataActive_=false;
uint32_t incrementalMetadataIndex_=0;
// One additional Q: 4 KiB old scores, 32 KiB raw and 4 KiB bitmap.
// Old IDs load separately into their final UB buffer while candidates compact.
static constexpr uint32_t kIncrementalInputTokens=16384;
static constexpr uint32_t kIncrementalInputBytes=40960;
TBuf<TPosition::VECCALC> incrementalInputBuf_;
LocalTensor<uint16_t> incrementalInput_;
bool incrementalPipeline_=false,incrementalInputPending_=false,incrementalOutputPending_=false;
uint32_t incrementalFinalValid_=0;
uint32_t incrementalInputQuery_=0,incrementalInputBase_=0,incrementalInputCount_=0;
uint32_t incrementalNextQuery_=0,incrementalNextIndex_=0,incrementalNextEnd0_=0,incrementalNextEnd1_=0;
bool incrementalHasNext_=false;
__aicore__ inline __gm__ uint64_t* IncrementalMeta(uint32_t query) {
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    return reinterpret_cast<__gm__ uint64_t*>(rotating::TopKHeader(ctx))+query*16;
}
__aicore__ inline void SeedIncremental(uint32_t query,uint32_t row) {
    auto meta=IncrementalMeta(query);
    meta[0]=reinterpret_cast<uint64_t>(scoreGm.GetPhyAddr())+
        uint64_t(row)*runtimeShape_.history*2;
    meta[1]=uint64_t(runtimeShape_.resident)|(uint64_t(runtimeShape_.resident)<<32);
    meta[2]=0;
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);
}
#if KVIP_URMA_WINDOW_LI
// The staged window winners and the prefetch cutoff are two ranks of the
// same input. The terminal uses the ordinary dense prefix and cursor.
uint32_t windowRank_ = 0, windowRankCut_ = UINT32_MAX;
uint16_t windowFloor_ = 0;
__aicore__ inline bool MergeWindowRanks(uint32_t added, uint32_t base) {
    if (!windowRank_ || windowRank_ > 2048 || added > 1024 || topkOp_.GetSharedTmpBufferSize() < 30000)
        return false;
    auto scratch = topkSharedTmpLocal_;
    // Scratch words 0..3071 hold IDs and 3072..6143 hold their selected positions.
    auto hist = scratch[7152].template ReinterpretCast<uint16_t>();
    auto cuts = scratch[7232].template ReinterpretCast<uint16_t>();
    auto slots = scratch[3072];
    PipeBarrier<PIPE_V>();
    DataCopy(mrgValueLocal_, scoreOutLocal_, 2048);
    uint32_t floor = windowFloor_;
    if (!floor) {
        lifetch_incremental::Minimum(reinterpret_cast<__ubuf__ uint16_t *>(scoreOutLocal_.GetPhyAddr()),
                                     reinterpret_cast<__ubuf__ uint32_t *>(scratch.GetPhyAddr()));
        SetFlag<HardEvent::V_S>(EVENT_ID5);
        WaitFlag<HardEvent::V_S>(EVENT_ID5);
        floor = scratch.template ReinterpretCast<uint16_t>().GetValue(0);
    }
    auto keys = reinterpret_cast<__ubuf__ uint16_t *>(mrgValueLocal_.GetPhyAddr());
    auto cdf = reinterpret_cast<__ubuf__ uint16_t *>(hist.GetPhyAddr());
    uint32_t count = 2048 + added;
    PipeBarrier<PIPE_V>();
    kvip_window_ranks::AddScores(keys, cdf, floor, count);
    PipeBarrier<PIPE_V>();
    kvip_window_ranks::ReadCuts(cdf, reinterpret_cast<__ubuf__ uint16_t *>(cuts.GetPhyAddr()), floor, count,
                                windowRank_);
    SetFlag<HardEvent::V_S>(EVENT_ID5);
    WaitFlag<HardEvent::V_S>(EVENT_ID5);
    uint32_t cut = cuts.GetValue(0), rankCut = cuts.GetValue(128);
    if (cut < floor || rankCut < floor || cut - floor >= 64 || rankCut - floor >= 64)
        return false;
    DataCopy(scratch, indicesOutLocal_, 2048);
    lifetch_incremental::BuildAddedMap(reinterpret_cast<__ubuf__ uint16_t *>(incrementalNew_.GetPhyAddr()),
                                       reinterpret_cast<__ubuf__ uint32_t *>(scratch[2048].GetPhyAddr()), added,
                                       base);
    auto positions = reinterpret_cast<__ubuf__ uint32_t *>(slots.GetPhyAddr());
    kvip_window_ranks::ScoreSlots(keys, count, cut, positions);
    PipeBarrier<PIPE_V>();
    kvip_window_ranks::GatherPairs(
        positions, reinterpret_cast<__ubuf__ uint32_t *>(scratch.GetPhyAddr()), keys, 2048,
        reinterpret_cast<__ubuf__ uint32_t *>(indicesOutLocal_.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t *>(scoreOutLocal_.GetPhyAddr()));
    SetFlag<HardEvent::V_S>(EVENT_ID5);
    WaitFlag<HardEvent::V_S>(EVENT_ID5);
    scratch.SetValue(0, cut);
    windowRankCut_ = rankCut;
    mappedExport_ = true;
    return true;
}
#endif
__aicore__ inline void FlushIncremental(uint32_t count,uint32_t base,bool clearCandidates=true) {
    if(incrementalIdsPending_){WaitFlag<HardEvent::MTE2_V>(EVENT_ID7);incrementalIdsPending_=false;}
    mappedExport_=false;
    if(!count)return;
    ++incrementalCalls_;
    if(incrementalOutputPending_) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);incrementalOutputPending_=false;
    }
#if KVIP_URMA_WINDOW_LI
    if (MergeWindowRanks(count,base)) return;
#endif
    PipeBarrier<PIPE_V>();
    DataCopy(mrgValueLocal_,scoreOutLocal_,2048);
    DataCopy(incrementalOld_,indicesOutLocal_,2048);
    PipeBarrier<PIPE_V>();
#if KVIP_LARGE_BATCH_LI
    if (count % 256) {
        auto block = mrgValueLocal_[2048 + count / 256 * 256];
        lifetch_incremental::PadFinalScoreBlock(
            reinterpret_cast<__ubuf__ uint16_t*>(block.GetPhyAddr()), count % 256);
        PipeBarrier<PIPE_V>();
    }
#endif
    topkOp_(mrgValueLocal_,indicesOutLocal_,scoreOutLocal_,2048+((count+255)/256)*256,0,1,true);
    PipeBarrier<PIPE_V>();
    // 32000-byte TopK scratch: 2048 old IDs plus at most 5952 added IDs.
    if(count<=5952) {
        DataCopy(topkSharedTmpLocal_,incrementalOld_,2048);
        lifetch_incremental::BuildAddedMap(reinterpret_cast<__ubuf__ uint16_t*>(incrementalNew_.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(topkSharedTmpLocal_[2048].GetPhyAddr()),count,base);
        PipeBarrier<PIPE_V>();
        lifetch_incremental::MapAndExport(reinterpret_cast<__ubuf__ uint32_t*>(indicesOutLocal_.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(topkSharedTmpLocal_.GetPhyAddr()),reinterpret_cast<__ubuf__ uint16_t*>(scoreOutLocal_.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(incrementalNew_.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(topkSharedTmpLocal_.GetPhyAddr()),runtimeShape_.resident,mappedValid_,!exportWindowCold_);
        mappedExport_=true;
    } else {
    Simt::VF_CALL<lifetch_incremental::MapBitmap>(Simt::Dim3{256,1,1},
        reinterpret_cast<__ubuf__ uint32_t*>(indicesOutLocal_.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(incrementalOld_.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint16_t*>(incrementalNew_.GetPhyAddr()),base);
    }
    PipeBarrier<PIPE_V>();
#if !KVIP_LARGE_BATCH_LI
    if(clearCandidates)Duplicate(mrgValueLocal_[2048],uint16_t(0),trunkLen_);
#endif
}
// Skipped windows do not own state. Follow them to the last real service.
__aicore__ inline bool PreviousServiceReady(uint32_t epoch,uint32_t lane) {
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    auto events=reinterpret_cast<__gm__ volatile rotating::Event*>(ctx->events);
    while(epoch) {
        auto previous=events+(--epoch)*runtimeShape_.serviceLanes+lane;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ rotating::Event*>(previous)),128);
        if(!previous->complete)return false;
        if(!previous->skipped)return true;
    }
    return true;
}
// Snapshot the next Q before submitting any DMA. The owner of this service
// lane is the only writer of these incremental states until the window ends.
__aicore__ inline void PreloadIncremental(uint32_t half) {
    if(!incrementalPipeline_ || !incrementalHasNext_)return;
    uint32_t mi=incrementalNextIndex_*16;
    uint64_t source=incrementalMetadata_.GetValue(mi);
    uint64_t cursor=incrementalMetadata_.GetValue(mi+1);
    uint32_t prior[2]={uint32_t(cursor),uint32_t(cursor>>32)};
    uint32_t ends[2]={incrementalNextEnd0_,incrementalNextEnd1_};
    if(!source || ends[0]<runtimeShape_.resident)return;
    uint32_t base=Min(prior[0],half?prior[1]:prior[0]),limit=ends[0];
    if(half && (prior[0]!=prior[1] || ends[0]!=ends[1])) {
    while(base<Max(ends[0],half?ends[1]:ends[0])) {
        if(!half)break;
        auto slice=rotating::SequenceSliceAt(base,runtimeShape_.resident,half);
        if(base<prior[slice.shard]){base=Min(slice.end,prior[slice.shard]);continue;}
        limit=Min(slice.end,ends[slice.shard]);
        if(base>=limit){base=slice.end;continue;}
        uint32_t next=limit;
        while(next<Max(ends[0],ends[1]) && next-base<kIncrementalInputTokens) {
            auto following=rotating::SequenceSliceAt(next,runtimeShape_.resident,half);
            if(next<prior[following.shard] || next>=ends[following.shard])break;
            uint32_t stop=Min(following.end,ends[following.shard]);
            if(stop<=next)break;
            limit=stop;next=stop;
        }
        break;
    }
    }
    if(base>=limit)return;
    uint32_t n=Min(kIncrementalInputTokens,limit-base);
    uint32_t query=incrementalNextQuery_,b=query/4,q=query%4;
    GlobalTensor<uint16_t> scores,raw,mask;
    GlobalTensor<uint32_t> ids;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(WindowTopkPrefix()+b*(4*2048*6+1024))+q*2048);
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(WindowTopkPrefix()+b*(4*2048*6+1024)+4*2048*2)+q*2048);
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    mask.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ctx->hits)+uint64_t(query)*runtimeShape_.history/8);
    static_assert(V_MTE2_EVENT3 != VEC1_V_MTE2_EVENT_QSCALE &&
                  V_MTE2_EVENT3 != VEC1_V_MTE2_EVENT_QSCALE + 1);
    // Q-scale bank 0 owns a primed V_MTE2 event 6 throughout this window.
    // Use the balanced scratch event: wait for this Q's reads, not that signal.
    SetFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);WaitFlag<HardEvent::V_MTE2>(V_MTE2_EVENT3);
    DataCopy(incrementalInput_,scores,2048);

    DataCopy(incrementalInput_[2048],raw[base],n);
    DataCopy(incrementalInput_[2048+kIncrementalInputTokens],mask[base/8],n/8);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID6);
    incrementalInputQuery_=query;incrementalInputBase_=base;incrementalInputCount_=n;
    incrementalInputPending_=true;
}
template<bool LargeFinal = false>
__aicore__ inline void AdvanceIncremental(uint32_t query,uint32_t end0,uint32_t end1,uint32_t half) {
#if KVIP_STAGE_TRACE
    const auto rankBase = KVIP_TRACE_WORKSPACE(streamingWorkspace_);
    const bool serviceWindow = exportWindowCold_ && rankedEpoch_ < runtimeShape_.rounds;
    const uint32_t rankKernel = serviceWindow ? kvip_trace::Cold : kvip_trace::Terminal;
    const uint32_t rankInput = serviceWindow ? kvip_trace::WindowInputMte2 : kvip_trace::TerminalInputMte2;
    const uint32_t rankVf = serviceWindow ? kvip_trace::WindowTopKVf : kvip_trace::TerminalTopKVf;
    const uint32_t rankOutput = serviceWindow ? kvip_trace::WindowOutputMte3 : kvip_trace::TerminalTopKMte3;
    const uint32_t rankWindow = serviceWindow ? rankedEpoch_ : 0;
#endif
#if KVIP_URMA_WINDOW_LI
    windowRank_=0; windowRankCut_=UINT32_MAX;
#endif
    constexpr uint32_t prefixBytes=4*2048*6+1024;
    auto meta=IncrementalMeta(query);
    if(!incrementalMetadataActive_)kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);
    uint32_t mi=incrementalMetadataIndex_*16;
    uint64_t source=incrementalMetadataActive_?incrementalMetadata_.GetValue(mi):meta[0];
    uint64_t cursor=incrementalMetadataActive_?incrementalMetadata_.GetValue(mi+1):meta[1];
    uint32_t prior[2]={uint32_t(cursor),uint32_t(cursor>>32)};
    uint32_t ends[2]={end0,end1};
    rankEnd0_=prior[0];rankEnd1_=prior[1];
    if (!source) return;
    const uint32_t callsBefore=incrementalCalls_;
    mappedExport_=false;
    if (end0<=prior[0] && (!half || end1<=prior[1])) {
        JoinColdOutput();
        if(exportWindowCold_) {
            KVIP_TRACE_RECORD(savedRead, rankBase, rankKernel, rankInput, rankWindow, query);
            GlobalTensor<uint32_t> saved; saved.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(WindowTopkPrefix()+uint64_t(query/4)*prefixBytes+4*2048*2)+(query%4)*2048);
            GlobalTensor<uint16_t> savedScores;
            savedScores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(WindowTopkPrefix()+uint64_t(query/4)*prefixBytes)+(query%4)*2048);
            PipeBarrier<PIPE_ALL>();
            DataCopy(indicesOutLocal_,saved,2048);
            const uint16_t finalCutoff = LargeFinal ? uint16_t(meta[2]) : 0U;
            // end0 covers every valid slot of this row. The positive final path consumes only IDs.
            if (!finalCutoff || end0 > 131072U) {
                DataCopy(scoreOutLocal_,savedScores,2048);
            }
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            KVIP_TRACE_END(savedRead);
            ExportWindowCold<LargeFinal>(query, finalCutoff);
        }
        return;
    }
    const uint32_t batch=query/4,q=query%4;
    mappedValid_=incrementalFinalValid_ ? Min(runtimeShape_.history,incrementalFinalValid_) : runtimeShape_.history;
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    if(ctx->queryEnds)mappedValid_=Min(mappedValid_,reinterpret_cast<__gm__ uint32_t*>(ctx->queryEnds)[query]);
    GlobalTensor<uint16_t> stateScores,raw,bitmap;
    GlobalTensor<uint32_t> stateIds;
    stateScores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(WindowTopkPrefix()+batch*prefixBytes)+q*2048);
    stateIds.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(WindowTopkPrefix()+batch*prefixBytes+4*2048*2)+q*2048);
    raw.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(source));
    bitmap.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(ctx->hits)+uint64_t(query)*runtimeShape_.history/8);
    if(!incrementalInputPending_ && incrementalPipeline_ && incrementalMetadataActive_) {
        uint32_t nq=incrementalNextQuery_,ni=incrementalNextIndex_,e0=incrementalNextEnd0_,e1=incrementalNextEnd1_;bool hn=incrementalHasNext_;
        incrementalNextQuery_=query;incrementalNextIndex_=incrementalMetadataIndex_;incrementalNextEnd0_=end0;incrementalNextEnd1_=end1;incrementalHasNext_=true;
        PreloadIncremental(half);
        incrementalNextQuery_=nq;incrementalNextIndex_=ni;incrementalNextEnd0_=e0;incrementalNextEnd1_=e1;incrementalHasNext_=hn;
    }
    bool staged=incrementalInputPending_ && incrementalInputQuery_==query;
    incrementalIdsPending_=staged;
    if(staged) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);
        DataCopy(scoreOutLocal_,incrementalInput_,2048);
        DataCopy(indicesOutLocal_,stateIds,2048);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);
        PipeBarrier<PIPE_V>();
        incrementalInputPending_=false;
    } else {
        PipeBarrier<PIPE_ALL>();
        DataCopy(scoreOutLocal_,stateScores,2048);DataCopy(indicesOutLocal_,stateIds,2048);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID7);incrementalIdsPending_=true;
    }
    // Join state and first score tile together below; they use disjoint UB.
    auto rawLocal=topkSharedTmpLocal_.template ReinterpretCast<uint16_t>();
    const uint32_t rawCapacity=((topkOp_.GetSharedTmpBufferSize()-128)*4/9/128)*128;
    auto scratchRaw=rawLocal;
    auto maskLocal=rawLocal[rawCapacity];
    auto scratchMask=maskLocal;
    auto countLocal=maskLocal[rawCapacity/8].template ReinterpretCast<uint32_t>();
    uint32_t packed=0,packBase=0;
    const uint16_t cutoff=uint16_t(incrementalMetadataActive_?incrementalMetadata_.GetValue(mi+2):meta[2]);
#if !KVIP_LARGE_BATCH_LI
    Duplicate(mrgValueLocal_[2048],uint16_t(0),trunkLen_);
#endif
    for (uint32_t base=Min(prior[0],half?prior[1]:prior[0]);base<Max(end0,half?end1:end0);) {
        uint32_t shard=0,limit=end0;
        bool contiguous=!half || (prior[0]==prior[1] && end0==end1);
        if (half && !contiguous) {
            auto slice=rotating::SequenceSliceAt(base,runtimeShape_.resident,half);
            shard=slice.shard;limit=Min(slice.end,ends[shard]);
            if (base<prior[shard]) {base=Min(slice.end,prior[shard]);continue;}
            if (base>=limit) {base=slice.end;continue;}
        }
        // Adjacent ready shards are contiguous score input. Load them together
        // instead of paying a separate MTE2 round trip for every half-window.
        if(half && !contiguous) {
            uint32_t next=limit;
            while(next<Max(end0,end1) && next-base<rawCapacity) {
                auto slice=rotating::SequenceSliceAt(next,runtimeShape_.resident,half);
                if(next<prior[slice.shard] || next>=ends[slice.shard])break;
                uint32_t stop=Min(slice.end,ends[slice.shard]);
                if(stop<=next)break;
                limit=stop;next=stop;
            }
        }
        uint32_t n=Min(Min(rawCapacity,kIncrementalInputTokens),limit-base);
        if (!n) break;
        // Published boundaries are whole 128-score tiles. Final causal bounds
        // use the ordinary path unless aligned, avoiding padded score reads.
        if(staged && base==incrementalInputBase_) {
            n=incrementalInputCount_;
            rawLocal=incrementalInput_[2048];maskLocal=incrementalInput_[2048+kIncrementalInputTokens];
            staged=false;
        } else {
            rawLocal=scratchRaw;maskLocal=scratchMask;
        SetFlag<HardEvent::V_MTE2>(EVENT_ID5);WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
        KVIP_TRACE_RECORD(inputScope, rankBase, rankKernel, rankInput, rankWindow, query);
        DataCopy(rawLocal,raw[base],n);DataCopy(maskLocal,bitmap[base/8],n/8);
        SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
        KVIP_TRACE_END(inputScope);
        }
        auto seeded=kvip_recent_index::RecentRange(reinterpret_cast<__gm__ rotating::Context*>(rotationContext_),query/4,mappedValid_);
        if(base<seeded.end && base+n>seeded.begin) {
            kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,seeded.begin,seeded.end);
            PipeBarrier<PIPE_V>();
        }
        // Final causal Q lengths can end inside a 128-token bitmap tile.
        // The last aligned read includes later Q tokens; remove those bits
        // before counting or packing candidates, including on scratch reloads.
        if (base+n>mappedValid_) {
            kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,mappedValid_,base+n);
            PipeBarrier<PIPE_V>();
        }
        auto tileList=indicesOutLocal_[2048].template ReinterpretCast<uint16_t>();
        lifetch_incremental::MarkNonemptyTiles(
            reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(tileList.GetPhyAddr()),n);
        PipeBarrier<PIPE_V>();
        lifetch_incremental::PackTileList(reinterpret_cast<__ubuf__ uint16_t*>(tileList.GetPhyAddr()),reinterpret_cast<__ubuf__ uint32_t*>(countLocal.GetPhyAddr()));
        SetFlag<HardEvent::V_S>(EVENT_ID5);WaitFlag<HardEvent::V_S>(EVENT_ID5);
        uint32_t bound=countLocal.GetValue(0),blocks=countLocal.GetValue(8);
        if(bound<=trunkLen_-packed && (!packed || base+n-packBase<=65536)) {
        if(!packed)packBase=base;
        JoinColdOutput();
        lifetch_incremental::CompactSparseTiles(
            reinterpret_cast<__ubuf__ uint16_t*>(rawLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(tileList.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(mrgValueLocal_[2048+packed].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(incrementalNew_[packed].GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(countLocal.GetPhyAddr()),blocks,uint16_t(base-packBase),cutoff);
        SetFlag<HardEvent::V_S>(EVENT_ID5);WaitFlag<HardEvent::V_S>(EVENT_ID5);
        uint32_t count=countLocal.GetValue(0);packed+=count;incrementalScanned_+=n;incrementalCandidates_+=count;
        } else {
        lifetch_incremental::Count(reinterpret_cast<__ubuf__ uint16_t*>(rawLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(countLocal.GetPhyAddr()),n,cutoff);
        SetFlag<HardEvent::V_S>(EVENT_ID5);WaitFlag<HardEvent::V_S>(EVENT_ID5);
        uint32_t count=countLocal.GetValue(0);
        // Dense input must still fit the unchanged merge capacity.
        if(count>trunkLen_) {
            n=trunkLen_;
            SetFlag<HardEvent::V_MTE2>(EVENT_ID5);WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
            KVIP_TRACE_RECORD(inputScope, rankBase, rankKernel, rankInput, rankWindow, query);
            DataCopy(rawLocal,raw[base],n);DataCopy(maskLocal,bitmap[base/8],n/8);
            SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
            KVIP_TRACE_END(inputScope);
            if(base<seeded.end && base+n>seeded.begin) {
                kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,seeded.begin,seeded.end);
                PipeBarrier<PIPE_V>();
            }
            if (base+n>mappedValid_) {
                kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,mappedValid_,base+n);
                PipeBarrier<PIPE_V>();
            }
            lifetch_incremental::Count(reinterpret_cast<__ubuf__ uint16_t*>(rawLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint32_t*>(countLocal.GetPhyAddr()),n,cutoff);
            SetFlag<HardEvent::V_S>(EVENT_ID5);WaitFlag<HardEvent::V_S>(EVENT_ID5);
            count=countLocal.GetValue(0);
        }
        incrementalScanned_+=n;incrementalCandidates_+=count;
        if (count) {
            JoinColdOutput();
            // Capacity is measured in compact candidates, not raw score tiles.
            // Reuse the demo's uint16 relative IDs across both sequence halves.
            if(packed && (packed+count>trunkLen_ || base+n-packBase>65536)) {
                KVIP_TRACE_RECORD(topkScope, rankBase, rankKernel, rankVf, rankWindow, query);
                FlushIncremental(packed,packBase);packed=0;
                KVIP_TRACE_END(topkScope);
                // TopK reuses raw/mask scratch; reload only on a capacity flush.
                SetFlag<HardEvent::V_MTE2>(EVENT_ID5);WaitFlag<HardEvent::V_MTE2>(EVENT_ID5);
                KVIP_TRACE_RECORD(inputScope, rankBase, rankKernel, rankInput, rankWindow, query);
                DataCopy(rawLocal,raw[base],n);DataCopy(maskLocal,bitmap[base/8],n/8);
                SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
                KVIP_TRACE_END(inputScope);
                if(base<seeded.end && base+n>seeded.begin) {
                kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,seeded.begin,seeded.end);
                PipeBarrier<PIPE_V>();
            }
            if (base+n>mappedValid_) {
                kvip_recent_index::ExcludeSeeded(reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),base,n,mappedValid_,base+n);
                PipeBarrier<PIPE_V>();
            }
            lifetch_incremental::Count(reinterpret_cast<__ubuf__ uint16_t*>(rawLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
                    reinterpret_cast<__ubuf__ uint32_t*>(countLocal.GetPhyAddr()),n,cutoff);
                PipeBarrier<PIPE_V>();
            }
            if(!packed)packBase=base;
            lifetch_incremental::Compact(reinterpret_cast<__ubuf__ uint16_t*>(rawLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(maskLocal.GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(mrgValueLocal_[2048+packed].GetPhyAddr()),
                reinterpret_cast<__ubuf__ uint16_t*>(incrementalNew_[packed].GetPhyAddr()),n,uint16_t(base-packBase));
            packed+=count;
        }
        }
        uint32_t stop=base+n;
        if(contiguous && (!half || (stop-runtimeShape_.resident)%(2*half)==0)) {prior[0]=stop;prior[1]=stop;base=stop;}
        while(base<stop) {
            auto slice=half?rotating::SequenceSliceAt(base,runtimeShape_.resident,half):rotating::SequenceSlice{0,stop};
            base=Min(slice.end,stop);prior[slice.shard]=base;
        }
    }
    // Current input is dead after compaction. Start the next Q's MTE2 while
    // this Q performs TopK, ID mapping, threshold reduction and writeback.

    PreloadIncremental(half);
#if KVIP_URMA_WINDOW_LI
    if (packed && packed<=1024 && exportWindowCold_ && rankedEpoch_<runtimeShape_.rounds) {
        const auto recent=kvip_recent_index::RecentRange(ctx,query/4,mappedValid_);
        uint32_t covered;
        windowRank_=WindowRank(ctx, mappedValid_, prior[0], prior[1], half, recent, covered);
        windowFloor_=cutoff;
    }
#endif
    KVIP_TRACE_RECORD(topkScope, packed ? rankBase : 0, rankKernel, rankVf, rankWindow, query);
    FlushIncremental(packed,packBase,false);
    KVIP_TRACE_END(topkScope);
    PipeBarrier<PIPE_V>();
    // A nonzero cutoff already describes the unchanged TopK when this
    // window did not flush any candidates. Final TopK keeps its old path.
    uint32_t threshold=cutoff;
    if(!exportWindowCold_ || mappedExport_ || !cutoff || incrementalCalls_!=callsBefore) {
        if(!mappedExport_)lifetch_incremental::Minimum(reinterpret_cast<__ubuf__ uint16_t*>(scoreOutLocal_.GetPhyAddr()),
            reinterpret_cast<__ubuf__ uint32_t*>(topkSharedTmpLocal_.GetPhyAddr()));
        SetFlag<HardEvent::V_S>(EVENT_ID5);WaitFlag<HardEvent::V_S>(EVENT_ID5);
        threshold=topkSharedTmpLocal_.template ReinterpretCast<uint16_t>().GetValue(0);
    }
    rankEnd0_=prior[0];rankEnd1_=prior[1];
    if(exportWindowCold_)ExportWindowCold<LargeFinal>(query,threshold);
    KVIP_TRACE_RECORD(outputScope, rankBase, rankKernel, rankOutput, rankWindow, query);
    SetFlag<HardEvent::V_MTE3>(EVENT_ID5);WaitFlag<HardEvent::V_MTE3>(EVENT_ID5);
    if(incrementalPipeline_ && incrementalMetadataActive_) {
        if(incrementalOutputPending_) {
            WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);incrementalOutputPending_=false;
        }
        // TopK prefix/old-ID maps are dead until the NEXT FlushIncremental.
        // Stage here so next Q can overwrite working outputs immediately.
        DataCopy(mrgValueLocal_,scoreOutLocal_,2048);
        DataCopy(incrementalOld_,indicesOutLocal_,2048);
        SetFlag<HardEvent::V_MTE3>(EVENT_ID6);WaitFlag<HardEvent::V_MTE3>(EVENT_ID6);
        DataCopy(stateScores,mrgValueLocal_,2048);DataCopy(stateIds,incrementalOld_,2048);
        SetFlag<HardEvent::MTE3_V>(EVENT_ID6);incrementalOutputPending_=true;
    } else {
        DataCopy(stateScores,scoreOutLocal_,2048);DataCopy(stateIds,indicesOutLocal_,2048);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    }
    KVIP_TRACE_END(outputScope);
    if(incrementalMetadataActive_) {
        incrementalMetadata_.SetValue(mi+1,uint64_t(prior[0])|(uint64_t(prior[1])<<32));
        incrementalMetadata_.SetValue(mi+2,threshold);
    } else {
        meta[1]=uint64_t(prior[0])|(uint64_t(prior[1])<<32);meta[2]=threshold;
        kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(meta),128);
    }
}
__aicore__ inline void DrainWindowCopies() {
    JoinColdOutput();
    if(incrementalInputPending_) {
        WaitFlag<HardEvent::MTE2_V>(EVENT_ID6);incrementalInputPending_=false;
    }
    incrementalHasNext_=false;
    if(incrementalOutputPending_) {
        WaitFlag<HardEvent::MTE3_V>(EVENT_ID6);incrementalOutputPending_=false;
    }
}
#if KVIP_URMA_WINDOW_LI && !KVIP_LARGE_BATCH_LI
GM_ADDR fixedWindowScratch_ = nullptr;
fixed_window_q::WindowMode fixedWindowMode_ = fixed_window_q::LastOnly;

__aicore__ inline void BindFixedWindowQ() {
    const uint32_t aiv = blockId_;
    const bool extra = aiv >= runtimeShape_.liCores * 2;
#if KVIP_FIXED_SCORE_SHARDS
    constexpr bool fixedScore = true;
    if (extra && runtimeShape_.batch != 8) return;
#else
    constexpr bool fixedScore = false;
    if (extra) return;
#endif
    const auto scratch = fixed_window_q::Scratch(streamingWorkspace_, runtimeShape_);
    if (!scratch) return;
    const auto mode = fixed_window_q::Mode(streamingWorkspace_);
    if (mode == fixed_window_q::LastDynamic && extra &&
        !fixed_window_q::DynamicHelper(runtimeShape_, aiv).query) return;
    if (mode == fixed_window_q::LastQ3Remap && extra &&
        !fixed_window_q::LastHelper(runtimeShape_, aiv, mode).query) return;
    if (mode == fixed_window_q::LastQ3Remap || mode == fixed_window_q::LastDynamic) {
        if (!fixed_window_q::SupportsQ3Remap(runtimeShape_, fixedScore, GetBlockNum())) return;
    } else if (extra) {
        return;
    }
    fixedWindowMode_ = mode;
    fixedWindowScratch_ = scratch;
}

__aicore__ inline GM_ADDR FixedWindowScratch(uint32_t epoch) const {
    return fixed_window_q::EpochScratch(fixedWindowScratch_, runtimeShape_, fixedWindowMode_, epoch);
}

__aicore__ inline bool UseFixedWindowQ(uint32_t epoch) const {
    return fixedWindowScratch_ && epoch >= fixed_window_q::FirstEpoch(fixedWindowMode_, runtimeShape_.rounds);
}

__aicore__ inline void RunFixedWindowQuery(GM_ADDR scratch, uint32_t row, uint32_t q,
                                          uint32_t half, uint32_t epoch, bool metadataLoaded) {
#if KVIP_STAGE_TRACE
    const auto stageBase = KVIP_TRACE_WORKSPACE(streamingWorkspace_);
#endif
    KVIP_TRACE_BEGIN(workerScope, stageBase, Cold, WindowQWorker, epoch, row * 4 + q);
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    GlobalTensor<uint64_t> metadata;
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rotating::TopKHeader(ctx)));
    const uint32_t offset = row * 64 + q * 16;
    auto snapshot = fixed_window_q::Frontier(scratch, row);
    if (!metadataLoaded) {
        DataCopy(incrementalMetadata_[q * 16], metadata[offset], 16);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5); WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
        kvaf_device::CleanCacheLines(fixed_window_q::Line(scratch, row, 0), fixed_window_q::kLineBytes);
        windowCoveredEmpty_ = snapshot->coveredEmpty != 0;
    }
    const uint64_t ready = metadataLoaded ? incrementalMetadata_.GetValue(q * 16 + 4) : snapshot->frontier[q];
    const uint32_t cap = rotating::SequenceWindowEnd(runtimeShape_.history, runtimeShape_.resident, half, epoch);
    rankReady_ = ready;
    rankHalf_ = half;
    exportWindowCold_ = true;
    rankTrace_ = streamingWorkspace_ &&
        (reinterpret_cast<__gm__ pipeline_ab::Args*>(streamingWorkspace_)->prefetchCount & 0x80000000U);
    rankedEpoch_ = epoch;
    incrementalCalls_ = incrementalScanned_ = incrementalCandidates_ = 0;
    incrementalMetadataActive_ = true;
    incrementalMetadataIndex_ = q;
    incrementalMetadata_.SetValue(q * 16 + 4, ready);
    const uint32_t end0 = Min(uint32_t(ready), cap);
    const uint32_t end1 = Min(uint32_t(ready >> 32), cap);
    if (end0 >= runtimeShape_.resident) {
        KVIP_TRACE_BEGIN(queryScope, stageBase, Cold, WindowQueryTopK, epoch, row * 4 + q);
        AdvanceIncremental(row * 4 + q, end0, end1, half);
    }
    DrainWindowCopies();

    // Each AIV publishes a separate query header and winner/candidate range.
    KVIP_TRACE_BEGIN(publishScope, stageBase, Cold, WindowOutputMte3, epoch, row * 4 + q);
    SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
    DataCopy(metadata[offset], incrementalMetadata_[q * 16], 16);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    incrementalMetadataActive_ = false;
    exportWindowCold_ = false;
}

__aicore__ inline void PublishFixedWindowQuery(GM_ADDR scratch, uint32_t row, uint32_t q) {
    auto done = fixed_window_q::Signal(scratch, row, q);
    done->calls = incrementalCalls_;
    done->scanned = incrementalScanned_;
    done->candidates = incrementalCandidates_;
    fixed_window_q::Publish(scratch, row, q, 1);
}

__aicore__ inline void RunFixedWindowHelper(fixed_window_q::Assignment task, uint32_t epoch,
                                            uint32_t secondQuery = 0) {
    const auto scratch = FixedWindowScratch(epoch);
    KVIP_TRACE_BEGIN(snapshotWait, KVIP_TRACE_WORKSPACE(streamingWorkspace_), Cold, WindowQSnapshotWait,
        epoch, task.row * 4 + task.query);
    fixed_window_q::Wait(scratch, task.row, 0);
    KVIP_TRACE_END(snapshotWait);
    const auto ctx = reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    const auto ends = reinterpret_cast<__gm__ const uint32_t*>(ctx->queryEnds);
    const uint32_t scan = rotating::ActiveScanHistory(runtimeShape_, ends, task.row);
    const uint32_t half = rotating::SequenceHalfWindow(runtimeShape_, scan);
    RunFixedWindowQuery(scratch, task.row, task.query, half, epoch, false);
    PublishFixedWindowQuery(scratch, task.row, task.query);
    if (secondQuery) {
        RunFixedWindowQuery(scratch, task.row, secondQuery, half, epoch, false);
        PublishFixedWindowQuery(scratch, task.row, secondQuery);
    }
}

__aicore__ inline void HelpFixedIntermediateWindowQ(uint32_t epoch) {
    // W0 consumes resident state from Threshold. For later windows the fixed
    // scorer has already drained and published its own progress at this point.
    // Finish any native Score publication before waiting for the owner.
    if (epoch + 1 == runtimeShape_.rounds || !UseFixedWindowQ(epoch)) return;
    const auto task = fixed_window_q::Helper(runtimeShape_, blockId_, epoch);
    if (!task.query) return;
#if !KVIP_FIXED_SCORE_SHARDS
    if (epoch) {
        KVIP_TRACE_BEGIN(drain, KVIP_TRACE_WORKSPACE(streamingWorkspace_), Cold,
            LiScoreOutputDrain, epoch, task.row);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);
        WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    }
#endif
    RunFixedWindowHelper(task, epoch);
    KVIP_TRACE_BEGIN(restoreScope, KVIP_TRACE_WORKSPACE(streamingWorkspace_), Cold,
        ColdProgressPrepare, epoch, task.row);
    PrepareRotationProgress();
}

__aicore__ inline void RunDynamicWindowDispatcher(uint32_t group) {
    using namespace fixed_window_q;
    const auto& shape = runtimeShape_;
    const auto scratch = fixedWindowScratch_;
    KVIP_TRACE_BEGIN(dispatch, KVIP_TRACE_WORKSPACE(streamingWorkspace_), Cold, WindowQDispatch,
        shape.rounds - 1, group);

    constexpr uint32_t maxWorkers = 2 * (kQueries - 1) * kDynamicRows - 1;
    uint32_t workers[maxWorkers];
    uint32_t granted[maxWorkers]{};
    uint32_t count = 0;
    const uint32_t parts = shape.batch == 8 ? 2U : 1U;
    // W0–W2 owners become W3 helpers. Both members of a request pair
    // belong to the same MIX group in each window.
    for (uint32_t part = 0; part < parts; ++part) {
        for (uint32_t window = 0; window < kQueries - 1; ++window) {
            const uint32_t first = 2 * (rotating::ServiceCore(shape.batch, shape.splitQ,
                shape.serviceAics, window, group) + part * shape.liCores);
            for (uint32_t sub = 0; sub < kDynamicRows; ++sub) {
                if (first + sub != uint32_t(blockId_)) workers[count++] = first + sub;
            }
        }
    }

    const uint32_t firstRow = group * kDynamicRows;
    uint32_t next[kDynamicRows]{1, 1};
    uint32_t readyRows = 0;
    uint32_t cursor = 0;
    for (uint32_t issued = 0; issued < kDynamicRows * (kQueries - 1);) {
        uint32_t selected = kDynamicRows;
        for (uint32_t i = 0; i < kDynamicRows; ++i) {
            if (next[i] == kQueries) continue;
            if (!(readyRows & (1U << i))) {
                if (!LoadMailbox(Line(scratch, firstRow + i, 1))) continue;
                readyRows |= 1U << i;
            }
            // Continue granting the already started row first, but skip
            // an unpublished row so an available neighbor can make progress.
            if (selected == kDynamicRows || next[i] > next[selected]) selected = i;
        }
        if (selected == kDynamicRows) continue;

        for (uint32_t probed = 0; probed < count; ++probed) {
            const uint32_t index = cursor;
            if (++cursor == count) cursor = 0;
            const uint32_t lane = workers[index];
            const uint32_t token = LoadMailbox(DynamicOffer(scratch, shape.batch, lane));
            if (token <= granted[index]) continue;
            StoreMailbox(DynamicGrant(scratch, shape.batch, lane),
                         PackGrant(token, firstRow + selected, next[selected]++));
            granted[index] = token;
            ++issued;
            break;
        }
    }
    // All grants are visible before closure. Owners are still responsible
    // for joining their workers and completing each request's WQE.
    StoreMailbox(DynamicClose(scratch, shape.batch, group), 1);
}

__aicore__ inline void RunDynamicWindowWorker(uint32_t group) {
    using namespace fixed_window_q;
    const uint32_t batch = runtimeShape_.batch;
    const uint32_t epoch = runtimeShape_.rounds - 1;
    const auto offer = DynamicOffer(fixedWindowScratch_, batch, blockId_);
    const auto grant = DynamicGrant(fixedWindowScratch_, batch, blockId_);
    const auto close = DynamicClose(fixedWindowScratch_, batch, group);
    for (uint32_t token = 1;; ++token) {
        StoreMailbox(offer, token);
        uint32_t command;
        for (;;) {
            // Read the grant after acquiring closure. The final grant
            // must run even when this lane observes closure first.
            const bool closed = LoadMailbox(close) != 0;
            command = LoadMailbox(grant);
            if (GrantToken(command) == token) break;
            if (closed) return;
        }
        RunFixedWindowHelper(GrantJob(command), epoch);
    }
}

__aicore__ inline void HelpFixedWindowQ() {
    if (!fixedWindowScratch_) return;
    if (fixedWindowMode_ == fixed_window_q::LastDynamic) {
        const auto task = fixed_window_q::DynamicHelper(runtimeShape_, blockId_);
        if (!task.query) return;
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
        const uint32_t group = task.row / fixed_window_q::kDynamicRows;
        if (fixed_window_q::DynamicDispatcher(runtimeShape_, blockId_, task)) {
            RunDynamicWindowDispatcher(group);
        } else {
            RunDynamicWindowWorker(group);
        }
        return;
    }
    const auto task = fixed_window_q::LastHelper(runtimeShape_, blockId_, fixedWindowMode_);
    if (!task.query) return;
    // Native BS16 reuses the snapshot for Q1 and Q3 on the early Q1 helper.
    const bool twoQueries = fixedWindowMode_ == fixed_window_q::LastPair ||
        (fixedWindowMode_ == fixed_window_q::LastQ3Remap && runtimeShape_.batch == 16 && task.query == 1);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    RunFixedWindowHelper(task, runtimeShape_.rounds - 1, twoQueries ? 3U : 0U);
}

__aicore__ inline void JoinFixedWindowQueries(uint32_t row, uint32_t epoch, uint32_t half, bool empty) {
#if KVIP_STAGE_TRACE
    const auto stageBase = KVIP_TRACE_WORKSPACE(streamingWorkspace_);
#endif
    KVIP_TRACE_BEGIN(snapshotScope, stageBase, Cold, WindowQSnapshot, epoch, row);
    const auto scratch = FixedWindowScratch(epoch);
    auto snapshot = fixed_window_q::Frontier(scratch, row);
    for (uint32_t q = 0; q < 4; ++q) snapshot->frontier[q] = incrementalMetadata_.GetValue(q * 16 + 4);
    windowCoveredEmpty_ = empty;
    snapshot->coveredEmpty = empty;
    kvaf_device::CleanCacheLines(fixed_window_q::Line(scratch, row, 0), fixed_window_q::kLineBytes);
    fixed_window_q::Publish(scratch, row, 0, 1);
    KVIP_TRACE_END(snapshotScope);
    RunFixedWindowQuery(scratch, row, 0, half, epoch, true);
    const bool pair = fixedWindowMode_ == fixed_window_q::LastPair;
    if (pair) {
        const uint32_t calls = incrementalCalls_;
        const uint32_t scanned = incrementalScanned_;
        const uint32_t candidates = incrementalCandidates_;
        RunFixedWindowQuery(scratch, row, 1, half, epoch, true);
        PublishFixedWindowQuery(scratch, row, 1);
        incrementalCalls_ += calls;
        incrementalScanned_ += scanned;
        incrementalCandidates_ += candidates;
    }
    KVIP_TRACE_BEGIN(joinScope, stageBase, Cold, WindowQJoin, epoch, row);
    for (uint32_t q = pair ? 2 : 1; q < 4; ++q) {
        fixed_window_q::Wait(scratch, row, q);
        auto done = fixed_window_q::Signal(scratch, row, q);
        incrementalCalls_ += done->calls;
        incrementalScanned_ += done->scanned;
        incrementalCandidates_ += done->candidates;
    }
}
#endif

__aicore__ inline void RecordWindowAdvance(__gm__ rotating::Context* ctx, uint32_t epoch,
                                            uint32_t lane, uint64_t begin) {
    auto event=reinterpret_cast<__gm__ rotating::Event*>(ctx->events)+epoch*runtimeShape_.serviceLanes+lane;
    auto stamp=reinterpret_cast<__gm__ uint64_t*>(event->pad);
    stamp[2]=begin;stamp[3]=GetSystemCycle();stamp[4]=uint64_t(incrementalCalls_) | (uint64_t(incrementalScanned_)<<16) | (uint64_t(incrementalCandidates_)<<40);
    kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(event),128);
}

#if KVIP_WINDOW_Q1
__aicore__ inline void RunWindowQ1(uint32_t row, uint32_t query, uint32_t half, uint32_t epoch) {
    auto ctx = reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    auto snapshot = fixed_window_q1::Frontier(windowQ1_, row);
    kvaf_device::CleanCacheLines(fixed_window_q1::Line(windowQ1_, row, 0), fixed_window_q1::kLineBytes);
    const uint64_t ready = snapshot->frontier[query];
    const uint32_t cap = rotating::SequenceWindowEnd(runtimeShape_.history, runtimeShape_.resident, half, epoch);
    const uint32_t end0 = Min(uint32_t(ready), cap), end1 = Min(uint32_t(ready >> 32), cap);
    incrementalCalls_ = 0;
    incrementalScanned_ = 0;
    incrementalCandidates_ = 0;
    if (end0 < runtimeShape_.resident) return;

    // Score, IDs, candidates and metadata are disjoint across the four Qs.
    // Take one Q's canonical header instead of writing back the full row.
    GlobalTensor<uint64_t> metadata;
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rotating::TopKHeader(ctx)));
    const uint32_t offset = (row * fixed_window_q1::kQueryCount + query) * 16;
    DataCopy(incrementalMetadata_, metadata[offset], 16);
    SetFlag<HardEvent::MTE2_S>(EVENT_ID5); WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
    incrementalMetadata_.SetValue(4, ready);
    incrementalMetadataActive_ = true;
    incrementalMetadataIndex_ = 0;
    incrementalHasNext_ = false;
    exportWindowCold_ = true;
    windowCoveredEmpty_ = snapshot->coveredEmpty != 0;
    rankReady_ = ready;
    rankHalf_ = half;
    rankedEpoch_ = epoch;
    rankTrace_ = streamingWorkspace_ &&
        (reinterpret_cast<__gm__ pipeline_ab::Args*>(streamingWorkspace_)->prefetchCount & 0x80000000U);
    AdvanceIncremental(row * fixed_window_q1::kQueryCount + query, end0, end1, half);
    DrainWindowCopies();
    SetFlag<HardEvent::S_MTE3>(EVENT_ID5); WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
    DataCopy(metadata[offset], incrementalMetadata_, 16);
    SetFlag<HardEvent::MTE3_S>(EVENT_ID5); WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
    incrementalMetadataActive_ = false;
    exportWindowCold_ = false;
}

__aicore__ inline void AdvanceParallelLastWindow(uint32_t lane, uint32_t half, uint32_t epoch,
                                                uint32_t requests0, uint32_t requests1) {
    for (uint32_t row = lane, local = 0; row < runtimeShape_.batch; row += runtimeShape_.serviceLanes, ++local) {
        auto snapshot = fixed_window_q1::Frontier(windowQ1_, row);
        for (uint32_t q = 0; q < fixed_window_q1::kQueryCount; ++q) {
            snapshot->frontier[q] = incrementalMetadata_.GetValue((local * fixed_window_q1::kQueryCount + q) * 16 + 4);
        }
        snapshot->coveredEmpty = (local == 0 ? requests0 : requests1) == 0;
        kvaf_device::CleanCacheLines(fixed_window_q1::Line(windowQ1_, row, 0), fixed_window_q1::kLineBytes);
        fixed_window_q1::Publish(windowQ1_, row, 0, 1);
    }
    uint32_t calls = 0, scanned = 0, candidates = 0;
    for (uint32_t row = lane; row < runtimeShape_.batch; row += runtimeShape_.serviceLanes) {
        RunWindowQ1(row, 0, half, epoch);
        calls += incrementalCalls_;
        scanned += incrementalScanned_;
        candidates += incrementalCandidates_;
        for (uint32_t q = 1; q < fixed_window_q1::kQueryCount; ++q) {
            fixed_window_q1::Wait(windowQ1_, row, q);
            auto done = fixed_window_q1::Signal(windowQ1_, row, q);
            calls += done->calls;
            scanned += done->scanned;
            candidates += done->candidates;
        }
    }
    incrementalCalls_ = calls;
    incrementalScanned_ = scanned;
    incrementalCandidates_ = candidates;
}
#endif
__aicore__ inline bool AdvanceWindow(uint32_t epoch,uint32_t half) {
#if KVIP_STAGE_TRACE
    const auto stageBase = KVIP_TRACE_WORKSPACE(streamingWorkspace_);
#endif
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    uint32_t lane=rotating::ServiceLane(runtimeShape_.batch,runtimeShape_.splitQ,
        runtimeShape_.serviceAics,blockId_/2,blockId_%2);
    // The predecessor wait is part of the optional window service and can
    // delay the producer. Capture it separately from incremental computation.
    bool trace=streamingWorkspace_ && (reinterpret_cast<__gm__ pipeline_ab::Args*>(streamingWorkspace_)->prefetchCount & 0x80000000U);
    if(trace) {
        auto event=reinterpret_cast<__gm__ rotating::Event*>(ctx->events)+epoch*runtimeShape_.serviceLanes+lane;
        event->waitBegin=GetSystemCycle();
    }
    // Same predecessor dependency as original FastService, moved before the
    // added calculation so private per-lane state cannot have two writers.
    if(epoch) {
        KVIP_TRACE_BEGIN(waitScope, stageBase, Cold, ServicePredecessor, epoch, lane);
        auto previous=reinterpret_cast<__gm__ volatile rotating::Event*>(ctx->events)+(epoch-1)*runtimeShape_.serviceLanes+lane;
        do {kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ rotating::Event*>(previous)),64);}while(!previous->complete);
    }
    KVIP_TRACE_BEGIN(windowScope, stageBase, Cold, LiWindow, epoch, lane);
    uint64_t begin=trace?GetSystemCycle():0;
    exportWindowCold_=true;rankedEpoch_=epoch;rankTrace_=trace;
    incrementalCalls_=0;incrementalScanned_=0;incrementalCandidates_=0;
    KVIP_TRACE_BEGIN(readyScope, stageBase, Cold, WindowReadyLoad, epoch, lane);
    incrementalMetadataActive_=(runtimeShape_.batch+runtimeShape_.serviceLanes-1)/runtimeShape_.serviceLanes<=2;
    if(incrementalMetadataActive_) {
    GlobalTensor<uint32_t> progressSource;progressSource.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->progress));
    for(uint32_t b=lane,i=0;b<runtimeShape_.batch;b+=runtimeShape_.serviceLanes,i+=128)
        DataCopy(incrementalOld_[i],progressSource[b*128],128);
    // Stage the first 64 bytes of each row after progress. At most two rows
    // use words [256, 288), disjoint from progress words [0, 256).
    GlobalTensor<uint32_t> rowsSource;rowsSource.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ctx->rows));
    for(uint32_t b=lane,i=0;b<runtimeShape_.batch;b+=runtimeShape_.serviceLanes,++i)
        DataCopy(incrementalOld_[256+i*16],rowsSource[b*256],16);
    }
    GlobalTensor<uint64_t> metadata;
    metadata.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t*>(rotating::TopKHeader(ctx)));
    if(incrementalMetadataActive_) {
        for(uint32_t b=lane,i=0;b<runtimeShape_.batch;b+=runtimeShape_.serviceLanes,i+=64)
            DataCopy(incrementalMetadata_[i],metadata[b*64],64);
        SetFlag<HardEvent::MTE2_S>(EVENT_ID5);WaitFlag<HardEvent::MTE2_S>(EVENT_ID5);
    }
    KVIP_TRACE_END(readyScope);
    uint32_t ownedQueries=lane<runtimeShape_.batch?((runtimeShape_.batch-1-lane)/runtimeShape_.serviceLanes+1)*4:0;
    uint32_t requests0=0,requests1=0;
    if(incrementalMetadataActive_) {
        if(ownedQueries>0)requests0=incrementalOld_.GetValue(256+9);
        if(ownedQueries>4)requests1=incrementalOld_.GetValue(256+16+9);
        for(uint32_t i=0;i<ownedQueries;++i)
            incrementalMetadata_.SetValue(i*16+4,uint64_t(incrementalOld_.GetValue(i*32))|(uint64_t(incrementalOld_.GetValue(i*32+16))<<32));
    }
#if KVIP_URMA_WINDOW_LI && !KVIP_LARGE_BATCH_LI
    if (ownedQueries == SIM_Q && UseFixedWindowQ(epoch)) {
        JoinFixedWindowQueries(lane, epoch, half, requests0 == 0);
        // The owner's TopK overwrites its private progress lookup table.
        // Restore the table only when this producer has another Score window.
        if (epoch + 1 < runtimeShape_.rounds) {
            KVIP_TRACE_BEGIN(restoreScope, stageBase, Cold, ColdProgressPrepare, epoch, lane);
            PrepareRotationProgress();
        }
        if (trace) RecordWindowAdvance(ctx, epoch, lane, begin);
        return true;
    }
#endif
#if KVIP_WINDOW_Q1
    if (windowQ1_ && half && epoch + 1 == runtimeShape_.rounds && lane < runtimeShape_.batch) {
        AdvanceParallelLastWindow(lane, half, epoch, requests0, requests1);
    } else
#endif
    {
    uint32_t cap=half?rotating::SequenceWindowEnd(runtimeShape_.history,runtimeShape_.resident,half,epoch):
        rotating::Trigger(runtimeShape_.history,runtimeShape_.resident,runtimeShape_.rounds,epoch)*128;
    for(uint32_t b=lane;b<runtimeShape_.batch;b+=runtimeShape_.serviceLanes) for(uint32_t q=0;q<4;++q) {
        // Init clears covered; the posting path records every admission in
        // requests. The predecessor fence makes the row and bitmap visible.
        windowCoveredEmpty_=incrementalMetadataActive_ && (((b-lane)/runtimeShape_.serviceLanes)==0 ? requests0==0 : requests1==0);
        uint32_t progressIndex=(((b-lane)/runtimeShape_.serviceLanes)*4+q)*16+4;
        uint64_t ready;
        if(incrementalMetadataActive_)ready=incrementalMetadata_.GetValue(progressIndex);
        else {
            auto progress=reinterpret_cast<__gm__ volatile uint32_t*>(ctx->progress)+(b*4+q)*32;
            kvaf_device::CleanCacheLines(reinterpret_cast<__gm__ uint8_t*>(const_cast<__gm__ uint32_t*>(progress)),128);
            ready=uint64_t(progress[0])|(uint64_t(progress[16])<<32);
        }
        uint32_t end0=Min(uint32_t(ready),cap),end1=half?Min(uint32_t(ready>>32),cap):0;
        rankReady_=ready;rankHalf_=half;
        if(end0<runtimeShape_.resident)continue;
        incrementalMetadataIndex_=((b-lane)/runtimeShape_.serviceLanes)*4+q;
        uint32_t nextB=q==3?b+runtimeShape_.serviceLanes:b,nextQ=(q+1)%4;
        incrementalHasNext_=incrementalPipeline_ && incrementalMetadataActive_ && nextB<runtimeShape_.batch;
        if(incrementalHasNext_) {
            incrementalNextQuery_=nextB*4+nextQ;incrementalNextIndex_=incrementalMetadataIndex_+1;
            uint64_t nextReady=incrementalMetadata_.GetValue(progressIndex+16);
            incrementalNextEnd0_=Min(uint32_t(nextReady),cap);
            incrementalNextEnd1_=half?Min(uint32_t(nextReady>>32),cap):0;
        }
        KVIP_TRACE_BEGIN(queryScope, stageBase, Cold, WindowQueryTopK, epoch, b * 4 + q);
        AdvanceIncremental(b*4+q,end0,end1,half);
    }
    KVIP_TRACE_BEGIN(stateScope, stageBase, Cold, WindowStateFlush, epoch, lane);
    DrainWindowCopies();
    if(incrementalMetadataActive_) {
        SetFlag<HardEvent::S_MTE3>(EVENT_ID5);WaitFlag<HardEvent::S_MTE3>(EVENT_ID5);
        for(uint32_t b=lane,i=0;b<runtimeShape_.batch;b+=runtimeShape_.serviceLanes,i+=64)
            DataCopy(metadata[b*64],incrementalMetadata_[i],64);
        SetFlag<HardEvent::MTE3_S>(EVENT_ID5);WaitFlag<HardEvent::MTE3_S>(EVENT_ID5);
        incrementalMetadataActive_=false;
    }
    KVIP_TRACE_END(stateScope);
    }
    exportWindowCold_=false;
    // The producer's progress lookup table shares the TopK score buffer.
    // Rebuild it before LI resumes; otherwise score bytes become fake progress.
    PrepareRotationProgress();
    if (trace) RecordWindowAdvance(ctx, epoch, lane, begin);
    return true;
}
__aicore__ inline void FinalIncremental(uint32_t query,uint32_t valid,bool sequenceSplit) {
    auto ctx=reinterpret_cast<__gm__ rotating::Context*>(rotationContext_);
    if(runtimeShape_.rounds) {
        uint32_t lane=(query/4)%runtimeShape_.serviceLanes;
        // Only the final consumer must join outstanding state; never spin in
        // an optional intermediate window.
        while(!PreviousServiceReady(runtimeShape_.rounds,lane)) {}
    }
    uint32_t scanEnd=runtimeShape_.history;
#if KVIP_URMA_WINDOW_LI
    if(sequenceSplit)scanEnd=rotating::ActiveScanHistory(runtimeShape_,
        reinterpret_cast<__gm__ const uint32_t*>(ctx->queryEnds),query/4);
#endif
    uint32_t half=rotating::UseSequenceSplit(runtimeShape_)?rotating::SequenceHalfWindow(runtimeShape_,scanEnd):0;
    uint32_t alignedValid=(valid+127U)&~127U;
    incrementalFinalValid_=valid;
    AdvanceIncremental(query,alignedValid,half?alignedValid:0,half);
    incrementalFinalValid_=0;
    constexpr uint32_t prefixBytes=4*2048*6+1024;
    GlobalTensor<uint32_t> ids;
    ids.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(WindowTopkPrefix()+(query/4)*prefixBytes+4*2048*2)+(query%4)*2048);
    PipeBarrier<PIPE_ALL>();DataCopy(indicesOutLocal_,ids,2048);
    SetFlag<HardEvent::MTE2_V>(EVENT_ID5);WaitFlag<HardEvent::MTE2_V>(EVENT_ID5);
    auto initial=streamingTopkOnly_?streamingOutput_:topkSharedTmpLocal_;
    kvip_prefetch_rank::RestorePublicIds(reinterpret_cast<__ubuf__ uint32_t*>(indicesOutLocal_.GetPhyAddr()),
        reinterpret_cast<__ubuf__ uint32_t*>(initial.GetPhyAddr()),runtimeShape_.resident);
    PipeBarrier<PIPE_V>();taggedLocations_=true;

}
