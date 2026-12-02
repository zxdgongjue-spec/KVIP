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

extern "C" __global__ __aicore__ void lifetch_single_aiv_window(GM_ADDR context, GM_ADDR stamps) {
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
        info.mBaseSize = 128;
        info.s1BaseSize = 4;
        info.s2BaseSize = 128;
        info.sparseCount = 2048;
        info.kSeqSize = shape.history;
        info.kCacheBlockSize = 128;
        info.maxBlockNumPerBatch = shape.history / 128;
        QLITilingData tiling{};
        op.InitParams(info, &tiling, false);
        op.InitBuffers(&pipe, false);
        op.AllocEventID();
        PipeBarrier<PIPE_ALL>();
        const uint64_t start = GetSystemCycle();
        op.RotateFetch(1, 0);
        PipeBarrier<PIPE_ALL>();
        const uint64_t end = GetSystemCycle();
        GlobalTensor<uint64_t> timer;
        timer.SetGlobalBuffer(reinterpret_cast<__gm__ uint64_t *>(stamps));
        timer.SetValue(0, start);
        timer.SetValue(1, end);
        DataCacheCleanAndInvalid<uint64_t, CacheLine::SINGLE_CACHE_LINE, DcciDst::CACHELINE_OUT>(timer);
        op.FreeEventID();
        pipe.Destroy();
    }
#endif
}
