#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
struct QLITilingData {
    uint32_t bSize,tSize,gSize,s1Size,s2Size,sparseCount,usedCoreNum,blockSize,maxBlockNumPerBatch,sparseMode;
    uint32_t keyStride0,keyDequantScaleStride0;
};
#include "arch35/quant_lightning_indexer_kernel_arch35.h"
using NativeType = QLICommon::QLIType<fp8_e4m3fn_t,fp8_e4m3fn_t,int32_t,true,
    QLICommon::LI_LAYOUT::BSND,QLICommon::LI_LAYOUT::PA_BSND,bfloat16_t,float,float,uint16_t>;
#endif
extern "C" __global__ __aicore__ void native_li_profile(GM_ADDR args, uint32_t profile, uint32_t batch) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    auto b = reinterpret_cast<__gm__ uint64_t *>(args);
    AscendC::TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<NativeType> op;
    QLITilingData layout{batch,batch*4,32,4,131072,2048,32,128,1024,0,16384,128};
#define P(i) reinterpret_cast<GM_ADDR>(b[i])
    if (profile == 1) op.profileOutput = P(9);
    op.Init(P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7),P(8),P(10),&layout,&pipe);
    op.Process();
    pipe.Destroy();
#undef P
#endif
}

extern "C" __global__ __aicore__ void native_li_score(GM_ADDR args, uint32_t batch) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_MIX_AIC_1_2);
    auto b = reinterpret_cast<__gm__ uint64_t *>(args);
    AscendC::TPipe pipe;
    QLIKernel::QuantLightningIndexerKernel<NativeType, true> op;
    QLITilingData layout{batch,batch*4,32,4,131072,2048,32,128,1024,0,16384,128};
#define P(i) reinterpret_cast<GM_ADDR>(b[i])
    op.Init(P(0),P(1),P(2),P(3),P(4),P(5),P(6),P(7),P(8),P(10),&layout,&pipe);
    op.Process();
    pipe.Destroy();
#undef P
#endif
}
