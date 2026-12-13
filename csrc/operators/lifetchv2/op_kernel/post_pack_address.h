// SPDX-License-Identifier: Apache-2.0
#pragma once

namespace post_pack {
// Each Q owns a private 2048-token vector. The TopK merge buffer is no
// longer needed after deduplication. Reuse its first 32 KiB for address
// pairs and the unused start of the Post buffer for public slot numbers.
constexpr uint32_t limit = lifetchv2::kFetchRequestsPerRow / 4;
constexpr uint32_t tokenOffset = 2 * limit;

__simt_callee__ inline bool Resolve(const __gm__ kvaf::ccu::CcuResolveArgs* a,
    const __gm__ lifetchv2::GatherBindings* g, __gm__ uint64_t* addresses,
    uint32_t owner, uint64_t base, uint32_t step, uint32_t token, uint32_t physical,
    __ubuf__ uint64_t* pair, __ubuf__ uint32_t* output) {
    constexpr uint64_t bytes = 656, page = bytes * 128;
    const uint64_t group = uint64_t(owner) * g->layerGroups + g->ownerGroup;
    if (!g->qcap || g->ownerGroup >= g->layerGroups ||
        group >= (uint64_t(INT32_MAX) + 1) / g->qcap || token / 128 >= g->qcap ||
        !a->address_table || !a->valid_table || !a->output_base || !step ||
        a->remote_region_length < page || a->registered_remote_bytes < a->remote_region_length ||
        a->remote_region_base > UINT64_MAX - a->remote_region_length ||
        a->registered_remote_base > UINT64_MAX - a->registered_remote_bytes ||
        a->output_bytes < bytes || a->output_base > UINT64_MAX - a->output_bytes ||
        base > INT32_MAX) return false;
    const uint32_t index = uint32_t(group * g->qcap) + token / 128;
    const uint64_t dst = base + uint64_t(physical) * step;
    if (index >= a->table_capacity || index >= a->available_table_entries ||
        dst >= a->output_rows || dst > INT32_MAX || dst * bytes > a->output_bytes - bytes ||
        !asc_ldcg(reinterpret_cast<__gm__ uint8_t*>(a->valid_table) + index)) return false;
    const uint64_t addr = asc_ldcg(addresses + token);
    const uint64_t block = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(a->address_table) + index);
    const uint64_t relative = block - a->remote_region_base;
    if (!addr || addr > UINT64_MAX - bytes || !block || block < a->remote_region_base ||
        relative > a->remote_region_length - page) return false;
    pair[0] = a->registered_remote_base + relative + (token % 128) * bytes;
    pair[1] = a->output_base + dst * bytes;
    *output = uint32_t(dst);
    return true;
}
}  // namespace post_pack
