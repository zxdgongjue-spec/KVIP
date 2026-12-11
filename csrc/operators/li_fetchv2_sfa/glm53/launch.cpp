// SPDX-License-Identifier: Apache-2.0
#include <cstdint>

extern "C" uint32_t aclrtlaunch_glm53_hybrid_sparse_mla(
    uint32_t blocks, void* stream, void* query, void* key, void* indices,
    void* pages, void* topkLength, void* visible, void* queryEnds, void* output,
    void* sink, void* softmaxMax, void* softmaxSum, void* workspace, void* tiling);

extern "C" uint32_t glm53_serial_sfa_launch(
    uint32_t blocks, void* stream, void* query, void* key, void* indices,
    void* pages, void* topkLength, void* visible, void* queryEnds, void* output,
    void* sink, void* workspace, void* tiling) {
    return aclrtlaunch_glm53_hybrid_sparse_mla(blocks, stream, query, key, indices,
        pages, topkLength, visible, queryEnds, output, sink, nullptr, nullptr, workspace, tiling);
}
