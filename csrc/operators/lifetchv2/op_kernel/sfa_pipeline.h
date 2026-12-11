#pragma once

// The KVIP launcher builds this device-only tiling view locally. It is not
// the generated CANN host tiling ABI.
struct KvQuantSparseFlashAttentionTilingDataMla {
    struct {
        uint32_t batchSize, seqSize, qSeqSize, sparseBlockCount;
        uint32_t nNumOfQInOneGroup, sparseMode, outputLayout, dSizeVInput;
        uint32_t blockSize, maxBlockNumPerBatch;
        uint32_t isActualLenDimsNull, isActualLenDimsKVNull, returnSoftmaxLse;
        uint32_t keyStride0;
        float scaleValue;
    } baseParams;
    struct {
        uint32_t usedCoreNum;
    } singleCoreParams;
};

#include "kv_quant_sparse_flash_attention_kernel_mla_arch35.h"
#ifdef KVIP_GLM53_FUSED
#define GLM53_HYBRID_NO_LAUNCHER
#include "glm53_hybrid_sparse_mla_kernel.h"
#endif

namespace lifetchv2 {

__aicore__ inline void RunC8Attention(const __gm__ ScoreBindings* score,
    const __gm__ FetchBindings* fetch, const RoundSchedule& schedule) {
    using namespace AscendC;
    const auto binding = reinterpret_cast<const __gm__ SfaBindings*>(score->sfaBindings);
    constexpr uint32_t kC8BlockTokens = 128;
    const uint32_t cores = schedule.FirstFetchVector() / kVectorsPerCube;
    KvQuantSparseFlashAttentionTilingDataMla tiling{};
    auto& base = tiling.baseParams;
    base.batchSize = schedule.batch;
    base.seqSize = score->outputStride;
    base.qSeqSize = kSfaQueries;
    base.sparseBlockCount = kLifetchTopK;
    base.nNumOfQInOneGroup = binding->attentionHeads;
    base.sparseMode = 3;
    base.outputLayout = static_cast<uint32_t>(QSFA_LAYOUT::TND);
    // Upstream dSizeVInput is the packed KV row width, not the 512-value
    // output dimension. Vec0 uses it for both addressing and copy length.
    base.dSizeVInput = score->tokenBytes;
    base.blockSize = kC8BlockTokens;
    base.maxBlockNumPerBatch = score->outputStride / kC8BlockTokens;
    base.keyStride0 = kC8BlockTokens * score->tokenBytes;
    base.scaleValue = binding->scale;
    tiling.singleCoreParams.usedCoreNum = cores;

    TPipe pipe;
#define KVIP_C8_SFA_TYPES bfloat16_t, fp8_e4m3fn_t, float, bfloat16_t, false, true, \
    QSFA_LAYOUT::TND, QSFA_LAYOUT::PA_BSND, QSFATemplateMode::CFA_TEMPLATE_MODE, false, false
#if defined(__DAV_C310_CUBE__)
    using Cube = BaseApi::QSFAMatmulService<KVIP_C8_SFA_TYPES>;
    using Vector = BaseApi::QSFAVectorServiceDummy<KVIP_C8_SFA_TYPES>;
#else
    using Cube = BaseApi::QSFAMatmulServiceDummy<KVIP_C8_SFA_TYPES>;
    using Vector = BaseApi::QSFAVectorService<KVIP_C8_SFA_TYPES>;
#endif
#undef KVIP_C8_SFA_TYPES
    BaseApi::KvQuantSparseFlashAttentionMla<Cube, Vector> kernel;
    const SfaHandoff handoff{reinterpret_cast<__gm__ uint32_t*>(score->sfaDependencies),
        reinterpret_cast<__gm__ uint64_t*>(binding->trace), schedule.batch, schedule.fetchAivs, cores, schedule.scoreCores};
    kernel.SetStreaming(handoff);
    if ASCEND_IS_AIV {
        handoff.Stamp(handoff.AssignedQuery(GetBlockIdx() / kVectorsPerCube, 0), 3);
    }
    auto kv = reinterpret_cast<GM_ADDR>(fetch->output);
    kernel.Init(reinterpret_cast<GM_ADDR>(binding->query), kv, kv,
        reinterpret_cast<GM_ADDR>(score->outputSlots), nullptr, nullptr,
        nullptr, reinterpret_cast<GM_ADDR>(binding->queryEnds),
        reinterpret_cast<GM_ADDR>(score->keyLengths), reinterpret_cast<GM_ADDR>(binding->output),
        nullptr, &tiling, &pipe);
    kernel.Process();
    pipe.Destroy();
}

#ifdef KVIP_GLM53_FUSED
__aicore__ inline void RunGlm53Attention(const __gm__ ScoreBindings* score,
    const __gm__ FetchBindings* fetch, const RoundSchedule& schedule) {
    using namespace glm53::hybrid::sparse_fwd;
    const auto binding = reinterpret_cast<const __gm__ SfaBindings*>(score->sfaBindings);
    const uint32_t cores = schedule.FirstFetchVector() / kVectorsPerCube;
    const SfaHandoff handoff{reinterpret_cast<__gm__ uint32_t*>(score->sfaDependencies),
        reinterpret_cast<__gm__ uint64_t*>(binding->trace), schedule.batch, schedule.fetchAivs,
        cores, schedule.scoreCores};
    if ASCEND_IS_AIV {
        handoff.Stamp(handoff.AssignedQuery(GetBlockIdx() / kVectorsPerCube, 0), 3);
    }
    HybridParams params{};
    params.q = reinterpret_cast<__gm__ bfloat16_t*>(binding->query);
    params.stride_q_s_q = H_Q * D_QK;
    params.stride_q_h_q = D_QK;
    params.kv = reinterpret_cast<GM_ADDR>(fetch->output);
    constexpr uint32_t pageBlockSize = 128;
    params.stride_kv_block = pageBlockSize * PACKED_BYTES;
    params.page_block_size = pageBlockSize;
    params.s_kv_max = score->outputStride;
    params.kv_pool_tokens = schedule.batch * score->outputStride;
    params.indices = reinterpret_cast<__gm__ int32_t*>(score->outputSlots);
    params.stride_indices_s_q = kLifetchTopK;
    params.topk = kLifetchTopK;
    params.block_table = reinterpret_cast<__gm__ int32_t*>(binding->pageTable);
    params.phys_indices = reinterpret_cast<__gm__ int32_t*>(binding->physicalIndices);
    params.q_cu_lens = reinterpret_cast<__gm__ int32_t*>(binding->queryEnds);
    params.out = reinterpret_cast<__gm__ bfloat16_t*>(binding->output);
    params.sm_scale = binding->scale;
    params.rescale_threshold_div_sm_scale = RESCALE_THRESHOLD_F / binding->scale;
    params.total_q = schedule.batch * kSfaQueries;
    params.batch = schedule.batch;
    params.num_topk_blocks_max = kLifetchTopK / B_TOPK;
    hybrid_kernel_devfunc<true>(params, AuxParams{7}, handoff);
}
#endif

}  // namespace lifetchv2
