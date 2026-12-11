// SPDX-License-Identifier: Apache-2.0
// Narrow C ABI for the two official QuantLightningIndexerV2 ACLNN entry points.
#include <acl/acl.h>
#include <aclnn/acl_meta.h>
#include <dlfcn.h>

#include <array>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>

namespace {
using Tensor = const aclTensor*;
using Metadata = aclnnStatus (*)(Tensor, Tensor, Tensor, Tensor, Tensor, int64_t, int64_t, int64_t,
    int64_t, int64_t, int64_t, int64_t, int64_t, char*, char*, int64_t, int64_t, Tensor,
    uint64_t*, aclOpExecutor**);
using Index = aclnnStatus (*)(Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor,
    Tensor, Tensor, Tensor, Tensor, int64_t, int64_t, int64_t, char*, char*, int64_t, int64_t,
    int64_t, Tensor, Tensor, uint64_t*, aclOpExecutor**);
using Launch = aclnnStatus (*)(void*, uint64_t, aclOpExecutor*, const aclrtStream);
}  // namespace

// Older SDKs may expose the operators through a separate vendor OpAPI. When
// the SDK ships its own operator headers, also verify our ABI at compile time.
#if __has_include(<aclnnop/aclnn_quant_lightning_indexer_v2.h>)
#include <aclnnop/aclnn_quant_lightning_indexer_v2.h>
static_assert(std::is_same_v<Index, decltype(&aclnnQuantLightningIndexerV2GetWorkspaceSize)>);
static_assert(std::is_same_v<Launch, decltype(&aclnnQuantLightningIndexerV2)>);
#endif
#if __has_include(<aclnnop/aclnn_quant_lightning_indexer_v2_metadata.h>)
#include <aclnnop/aclnn_quant_lightning_indexer_v2_metadata.h>
static_assert(std::is_same_v<Metadata, decltype(&aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize)>);
#endif

extern "C" {
struct LiTensor { void* data; int64_t dims[4]; int32_t rank; int32_t kind; };
}

namespace {
thread_local std::string error;
Metadata prepare_metadata = nullptr;
Index prepare_index = nullptr;
Launch submit_metadata = nullptr, submit_index = nullptr;
char layout_q[] = "BSND", layout_k[] = "PA_BBND";
constexpr int64_t kHeads = 32, kKeyHeads = 1, kDim = 128, kTopK = 2048, kFp8 = 1;
struct Call {
    std::array<aclTensor*, 11> tensors{};
    aclOpExecutor* executor = nullptr;
    Launch submit = nullptr;
    ~Call() {
        if (executor && aclSetAclOpExecutorRepeatable(executor) == 0) (void)aclDestroyAclOpExecutor(executor);
        for (auto* tensor : tensors) if (tensor) (void)aclDestroyTensor(tensor);
    }
};
int fail(const char* stage, int code) {
    const char* recent = aclGetRecentErrMsg();
    error = std::string(stage) + " rc=" + std::to_string(code) + (recent ? std::string(" ") + recent : "");
    return code ? code : -1;
}
}  // namespace

extern "C" const char* cacheos_li2_error() { return error.c_str(); }

extern "C" int cacheos_li2_load(const char* provider) {
    void* h = dlopen(provider, RTLD_NOW | RTLD_LOCAL);
    if (!h) { const char* msg = dlerror(); error = msg ? msg : "dlopen failed"; return -1; }
    prepare_metadata = reinterpret_cast<Metadata>(dlsym(h, "aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize"));
    submit_metadata = reinterpret_cast<Launch>(dlsym(h, "aclnnQuantLightningIndexerV2Metadata"));
    prepare_index = reinterpret_cast<Index>(dlsym(h, "aclnnQuantLightningIndexerV2GetWorkspaceSize"));
    submit_index = reinterpret_cast<Launch>(dlsym(h, "aclnnQuantLightningIndexerV2"));
    if (!prepare_metadata || !submit_metadata || !prepare_index || !submit_index) {
        error = std::string("missing required public LI v2 index/metadata symbols in ") + provider;
        return -1;
    }
    return 0;
}

extern "C" const char* cacheos_li2_symbol_file(int metadata) {
    Dl_info info{};
    void* symbol = reinterpret_cast<void*>(metadata ? submit_metadata : submit_index);
    return symbol && dladdr(symbol, &info) ? info.dli_fname : nullptr;
}

extern "C" int cacheos_li2_prepare(int metadata, const LiTensor* desc, size_t count, int64_t batch,
        int64_t history, int64_t mask, uint64_t* size, Call** result) {
    if (!submit_index || !submit_metadata || !desc || !size || !result ||
        count != (metadata ? 4U : 11U) || batch < 1 || history < kTopK || (mask != 0 && mask != 3))
        return fail("invalid LI v2 input geometry", -1);
    std::unique_ptr<Call> call(new Call);
    const aclDataType kinds[] = {ACL_FLOAT8_E4M3FN, ACL_FLOAT, ACL_INT32, ACL_BF16};
    for (size_t i = 0; i < count; ++i) {
        const LiTensor& d = desc[i];
        if (d.rank < 1 || d.rank > 4 || d.kind < 0 || d.kind >= 4)
            return fail("invalid LI v2 descriptor", -1);
        int64_t strides[4] = {}, stride = 1;
        for (int j = d.rank - 1; j >= 0; --j) { strides[j] = stride; stride *= d.dims[j]; }
        call->tensors[i] = aclCreateTensor(d.dims, d.rank, kinds[d.kind], strides, 0, ACL_FORMAT_ND,
                                           d.dims, d.rank, d.data);
        if (!call->tensors[i]) return fail("aclCreateTensor", -1);
    }
    auto& t = call->tensors;
    aclnnStatus rc;
    if (metadata) {
        rc = prepare_metadata(nullptr, nullptr, t[0], t[1], t[2], kHeads, kKeyHeads, kDim,
            kTopK, kFp8, batch, 4, history, layout_q, layout_k, mask, 1, t[3], size, &call->executor);
        call->submit = submit_metadata;
    } else {
        rc = prepare_index(t[0], t[1], t[2], t[3], t[4], nullptr, nullptr, t[5], t[6],
            nullptr, t[7], nullptr, t[8], kTopK, kFp8, 4, layout_q, layout_k,
            mask, 1, 0, t[9], t[10], size, &call->executor);
        call->submit = submit_index;
    }
    if (rc) return fail(metadata ? "aclnnQuantLightningIndexerV2MetadataGetWorkspaceSize" :
                                   "aclnnQuantLightningIndexerV2GetWorkspaceSize", rc);
    *result = call.release();
    return 0;
}

extern "C" int cacheos_li2_launch(Call* raw, void* workspace, uint64_t size, aclrtStream stream) {
    if (!raw) return fail("missing prepared LI v2", -1);
    std::unique_ptr<Call> call(raw);
    auto* executor = call->executor;
    call->executor = nullptr;  // Ownership passes to the non-repeatable ACLNN submit.
    const int rc = call->submit(workspace, size, executor, stream);
    return rc ? fail("LI v2 submit", rc) : 0;
}
extern "C" void cacheos_li2_discard(Call* call) { delete call; }
