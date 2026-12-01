// SPDX-License-Identifier: Apache-2.0
#include <cstdint>
extern "C" uint32_t aclrtlaunch_v9_pure_prepare(uint32_t, void*, void*);
extern "C" uint32_t aclrtlaunch_v9_pure_issue(uint32_t, void*, void*);

extern "C" uint32_t kvip_pure_get(void* stream, void* binding) {
    uint32_t status = aclrtlaunch_v9_pure_prepare(64, stream, binding);
    if (status) return status;
    return aclrtlaunch_v9_pure_issue(KVIP_PURE_P8 ? 8 : 64, stream, binding);
}
