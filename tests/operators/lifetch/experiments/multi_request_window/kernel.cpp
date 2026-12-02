#include "kernel_operator.h"
#if defined(__CCE_AICORE__)
#include "context.h"
struct QLITilingData {
    uint32_t bSize, tSize, gSize, s1Size, s2Size, sparseCount, usedCoreNum, blockSize, maxBlockNumPerBatch,
        sparseMode;
    uint32_t keyStride0 = 16384, keyDequantScaleStride0 = 128, resident, splitQ, aicCount;
};
#include "indexer_vector.h"
using namespace AscendC;
using namespace QLICommon;
#endif

extern "C" __global__ __aicore__ void lifetch_single_aiv_window(GM_ADDR context) {
#if defined(__CCE_AICORE__)
    KERNEL_TASK_TYPE_DEFAULT(KERNEL_TYPE_AIV_ONLY);
    if ASCEND_IS_AIV {
        TPipe pipe;
        using Type = QLIType<fp8_e4m3fn_t, fp8_e4m3fn_t, int32_t, true, LI_LAYOUT::BSND, LI_LAYOUT::PA_BSND,
                             bfloat16_t, float, float, uint16_t>;
        QLIKernel::QLIVector<Type> op;
        op.SetRotationContext(context);
        const auto &shape = op.runtimeShape_;
        op.ConfigureWindowRows(shape.batch, shape.serviceLanes);
        ConstInfo info{};
        info.gSize = 32;
        info.qHeadNum = 32;
        info.kHeadNum = 1;
        info.headDim = 128;
        const bool legacy = shape.splitQ != 0;
        info.s1BaseSize = legacy ? 2 : 4;
        info.mBaseSize = info.gSize * info.s1BaseSize;
        info.s2BaseSize = 128;
        info.sparseCount = 2048;
        info.kSeqSize = legacy ? 131328 : shape.history;
        info.kCacheBlockSize = 128;
        info.maxBlockNumPerBatch = info.kSeqSize / 128;
        QLITilingData tiling{};
        op.InitParams(info, &tiling, false);
        op.InitBuffers(&pipe, false);
        op.AllocEventID();
        op.RotateFetch(1, legacy ? rotating::SequenceHalfWindow(shape) : 0);
        PipeBarrier<PIPE_ALL>();
        op.FreeEventID();
        pipe.Destroy();
    }
#endif
}
