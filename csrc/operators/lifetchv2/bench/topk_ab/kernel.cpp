#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include <cstdint>
struct QLITilingData {
    uint32_t bSize,tSize,gSize,s1Size,s2Size,sparseCount,usedCoreNum,blockSize;
    uint32_t maxBlockNumPerBatch,sparseMode,keyStride0,keyDequantScaleStride0;
};
#include "quant_lightning_indexer_common.h"
#include "score_topk.h"
#endif
extern "C" __global__ __aicore__ void v2_topk_ab(GM_ADDR score,GM_ADDR ids,GM_ADDR trace,uint32_t width) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    using namespace AscendC;
    auto lane=GetBlockIdx();
    if(lane>=width)return;
    constexpr unsigned history=131072, count=2048;
    TPipe pipe;
    lifetchv2::ScoreTopK topk;
    topk.Init(pipe);
    TBuf<TPosition::VECCALC> selectedBuffer;
    pipe.InitBuffer(selectedBuffer,4*count*4);
    auto selected=selectedBuffer.Get<uint32_t>();
    GlobalTensor<uint16_t> scores;
    scores.SetGlobalBuffer(reinterpret_cast<__gm__ uint16_t*>(score));
    GlobalTensor<uint32_t> out;
    out.SetGlobalBuffer(reinterpret_cast<__gm__ uint32_t*>(ids));
    uint64_t clocks[3]{};
    auto begin=GetSystemCycle();
    for(unsigned q=0;q<4;++q) {
        auto found=topk.Select(scores[(lane*4+q)*history],history,clocks);
        DataCopy(selected[q*count],found,count);
        PipeBarrier<PIPE_V>();
    }
    auto outputBegin=GetSystemCycle();
    SetFlag<HardEvent::V_MTE3>(EVENT_ID0);
    WaitFlag<HardEvent::V_MTE3>(EVENT_ID0);
    DataCopy(out[lane*4*count],selected,4*count);
    PipeBarrier<PIPE_ALL>();
    auto end=GetSystemCycle();
    auto result=reinterpret_cast<__gm__ uint64_t*>(trace)+lane*16;
    result[0]=end-begin; result[1]=clocks[0]; result[2]=clocks[1];
    result[3]=clocks[2]; result[5]=end-outputBegin;
    GlobalTensor<uint64_t> records;
    records.SetGlobalBuffer(result);
    DataCacheCleanAndInvalid<uint64_t,CacheLine::SINGLE_CACHE_LINE,DcciDst::CACHELINE_OUT>(records[0]);
    pipe.Destroy();
#endif
}
