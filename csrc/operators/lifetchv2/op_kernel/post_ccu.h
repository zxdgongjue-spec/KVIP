// SPDX-License-Identifier: Apache-2.0
#pragma once

// One Post group owns one worker. Rows need no global prefix to calculate
// their CCU addresses. The public three-column gather remains independently
// checked and supplies the ordered per-row commit records.
namespace post_ccu {
using kvaf::ccu::CcuResolveArgs;
constexpr uint32_t kWorkers = 4;
constexpr uint32_t kWave = 64;
constexpr uint32_t kStride = 136;  // 64 address pairs + continuation, padded to 64 B
constexpr uint32_t kPrologue = 8 + kStride;
constexpr uint32_t kStage2 = kWorkers * kPrologue;
constexpr uint32_t kRowBase = kStage2 + 8;
constexpr uint32_t kSub = (lifetchv2::kFetchRequestsPerRow / kWave - 1) * kStride;
constexpr uint32_t kRem = kSub + 104;  // Three 33-word subwaves, rounded to a cache line.
constexpr uint32_t kRowWords = kRem + 40;  // 15 pairs and 4 flags, similarly rounded.
static_assert(kRowWords == 17416 && kPrologue == 144);

// The remainder is a set of independent groups of 1, 2, 4 and 8 reads.
// Inactive groups have no input entries but still occupy their full slots.
__simt_callee__ inline uint32_t PairWord(uint32_t worker, uint32_t count, uint32_t i) {
    const uint32_t rowBase = kRowBase + worker * kRowWords;
    const uint32_t wave = i / kWave;
    if (wave < count / kWave) {
        const uint32_t base = wave ? rowBase + (wave - 1) * kStride : worker * kPrologue + 8;
        return base + 2 * (i % kWave);
    }
    if (i / 16 < count / 16) return rowBase + kSub + 33 * ((i % kWave) / 16) + 2 * (i % 16);
    const uint32_t rem = count % 16;
    const uint32_t j = i % 16;
    const uint32_t bit = j < (rem & 1) ? 1 : j < (rem & 3) ? 2 : j < (rem & 7) ? 4 : 8;
    return rowBase + kRem + 2 * (bit - 1 + j - (rem & (bit - 1)));
}

// Q2 converts the dense token/slot list while other lanes complete their
// existing work. No polling, additional AIV launch or per-worker barrier.
__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void WritePairs(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* tokens, __gm__ uint32_t* slots,
    uint32_t worker, uint32_t count, uint32_t pageBase, uint32_t sourcePages,
    uint32_t slotBase, uint32_t step, __gm__ int32_t* pages, __ubuf__ uint32_t* error) {
    constexpr uint32_t bytes = 656, pageBytes = 128 * bytes;
    constexpr uint32_t invalid = uint32_t(lifetchv2::LiduStatus::InvalidTransportAddress);
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    auto desc = reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base);
    auto addresses = reinterpret_cast<__gm__ uint64_t*>(a->address_table);
    auto valid = reinterpret_cast<__gm__ uint8_t*>(a->valid_table);
    for (uint32_t i = tid; i < count; i += 256) {
        const uint32_t token = asc_ldcg(tokens + i);
        const uint32_t page = token / 128;
        const uint64_t index = uint64_t(pageBase) + page;
        if (page >= sourcePages || index >= a->table_capacity || index >= a->available_table_entries ||
            !asc_ldcg(valid + index)) {
            asc_atomic_or(error, invalid);
            continue;
        }
        const uint64_t block = asc_ldcg(addresses + index);
        const uint64_t dst = V2OutputSlot(pages, asc_ldcg(slots + i), slotBase, step);
        const uint64_t relative = block - a->remote_region_base;
        const uint64_t read = relative + (token % 128) * bytes;
        if (!block || block < a->remote_region_base || relative > a->remote_region_length - pageBytes ||
            read > a->registered_remote_bytes - bytes || dst >= a->output_rows ||
            dst > INT32_MAX || dst * bytes > a->output_bytes - bytes) {
            asc_atomic_or(error, invalid);
            continue;
        }
        const uint32_t word = PairWord(worker, count, i);
        asc_stwt(desc + word, a->output_base + dst * bytes);
        asc_stwt(desc + word + 1, a->registered_remote_base + read);
    }
    const uint32_t rowBase = kRowBase + worker * kRowWords;
    if (tid < count / kWave) {
        const uint32_t base = tid ? rowBase + (tid - 1) * kStride : worker * kPrologue + 8;
        asc_stwt(desc + base + 128, uint64_t(tid + 1 < count / kWave));
    }
    if (tid < (count % kWave) / 16)
        asc_stwt(desc + rowBase + kSub + tid * 33 + 32, uint64_t(tid + 1 < (count % kWave) / 16));
    if (tid < 4 && (count % 16))
        asc_stwt(desc + rowBase + kRem + 30 + tid, uint64_t((count >> tid) & 1));
    asc_threadfence();
}

__simt_callee__ inline void Release(__gm__ uint64_t* ready, __gm__ uint64_t* gate) {
    asc_threadfence();
    asc_stwt(ready, uint64_t{1});
    asc_threadfence();
    asc_stwt(gate, uint64_t{1});
    asc_threadfence();
}

// The last Q1 arrives only after every group's Validated barrier, gather
// publication and fence. Any row error poisons all four headers, including
// on replay after a populated list. Unused workers also get fresh zeroes.
__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void Publish(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* state, uint32_t rows,
    __gm__ uint64_t* ready, uint64_t start) {
    using namespace lifetchv2;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const uint32_t worker = tid / 8, field = tid % 8;
    uint32_t total = 0, active = 0, count = 0;
    bool ok = true;
    for (uint32_t r = 0; r < rows; ++r) {
        auto entry = state + r * kStateWords + kGatherPrefixLine * kPostWords;
        const uint32_t n = asc_ldcg(entry + ExportCount);
        ok = ok && asc_ldcg(entry + ExportState) == ExportReady &&
            asc_ldcg(entry + ExportFirst) == total && n <= kFetchRequestsPerRow;
        total += n;
        active += n != 0;
        if (r == worker) count = n;
    }
    const uint64_t base = a->desc_hbm_base;
    auto desc = reinterpret_cast<__gm__ uint64_t*>(base);
    const uint64_t row = base + 8 * (kRowBase + worker * kRowWords);
    const uint64_t stage2 = base + 8 * kStage2;
    uint64_t value = 0;
    if (ok && count) {
        const bool sub = (count % kWave) >= 16, rem = (count % 16) != 0;
        switch (field) {
            case 0: value = count >= 2 * kWave ? row : 0; break;
            case 1: value = count >= kWave; break;
            case 2: value = sub ? row + 8 * kSub : 0; break;
            case 3: value = sub; break;
            case 4: value = rem ? row + 8 * kRem : 0; break;
            case 5: value = rem; break;
            case 6: value = count; break;
            default: value = stage2;
        }
    }
    asc_stwt(desc + worker * kPrologue + field, value);
    if (!tid) {
        auto status = reinterpret_cast<__gm__ uint64_t*>(a->status_hbm);
        const uint64_t sequence = asc_ldcg(status + 1) + 1;
        asc_stwt(desc + kStage2, uint64_t(ok ? 1 : 2));
        asc_stwt(status, uint64_t(kvaf::ccu::kCcuResolveStatusMagic));
        asc_stwt(status + 1, sequence);
        asc_stwt(status + 2, uint64_t(ok ? kvaf::ccu::kCcuResolveOk : kvaf::ccu::kCcuResolveInternalError));
        asc_stwt(status + 3, uint64_t(ok ? UINT64_MAX : 0));
        asc_stwt(status + 4, uint64_t(ok ? total : 0));
        asc_stwt(status + 5, uint64_t(ok ? active : 0));
        asc_stwt(status + 6, start);
        asc_stwt(status + 7, uint64_t{0});
        asc_stwt(status + 8, uint64_t{0});
        if (start) asc_stwt(ready + 1, start);
    }
    asc_threadfence();
    asc_syncthreads();
    if (!tid && !start) Release(ready, reinterpret_cast<__gm__ uint64_t*>(base + a->desc_hbm_bytes));
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void StampAndRelease(
    const __gm__ CcuResolveArgs* a, __gm__ uint64_t* ready, uint64_t finish) {
    if (AscendC::Simt::GetThreadIdx()) return;
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(a->status_hbm) + 7, finish);
    Release(ready, reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base + a->desc_hbm_bytes));
}
}  // namespace post_ccu

__aicore__ inline uint32_t WritePostCcuRow(const __gm__ kvaf::ccu::CcuResolveArgs* a,
    const __gm__ lifetchv2::GatherBindings* g, __gm__ uint32_t* tokens, __gm__ uint32_t* slots,
    uint32_t row, uint32_t rows, uint32_t owner, uint32_t slotBase, uint32_t step, __gm__ int32_t* pages,
    uint32_t count, AscendC::LocalTensor<uint32_t> scratch) {
    using namespace AscendC;
    using namespace post_ccu;
    constexpr uint32_t invalid = uint32_t(lifetchv2::LiduStatus::InvalidTransportAddress);
    // All per-lease destinations are validated before graph replay. Reject
    // stale or incompatible bindings before reading tables or writing payloads.
    const uint64_t group = uint64_t(owner) * g->layerGroups + g->ownerGroup;
    if (rows > kWorkers || row >= rows || count > lifetchv2::kFetchRequestsPerRow ||
        a->resolver_blocks || a->worker_count != kWorkers || a->wave_reads != kWave ||
        a->token_bytes != 656 || a->tokens_per_block != 128 || a->pipeline_stage ||
        !a->address_table || !a->valid_table || !a->output_base || a->output_bytes < 656 ||
        a->output_base > UINT64_MAX - a->output_bytes || a->remote_region_length < 128 * 656 ||
        a->remote_region_base > UINT64_MAX - a->remote_region_length ||
        a->registered_remote_bytes < a->remote_region_length ||
        a->registered_remote_base > UINT64_MAX - a->registered_remote_bytes ||
        a->indices != g->indices || a->offsets != g->offsets || a->output_indices != g->outputIndices ||
        a->miss_count != g->count || a->request_capacity != g->capacity ||
        g->capacity != rows * lifetchv2::kFetchRequestsPerRow || !g->qcap ||
        group >= (uint64_t(INT32_MAX) + 1) / g->qcap ||
        a->desc_hbm_bytes < 8 * (kRowBase + rows * kRowWords)) return invalid;
    if (!count) return 0;
    // Caller just checked that its local validation status (word 8) is zero.
    auto error = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr()) + 8;
    Simt::VF_CALL<WritePairs>(Simt::Dim3{256,1,1}, a, tokens, slots, row, count,
        uint32_t(group * g->qcap), g->qcap, slotBase, step, pages, error);
    PipeBarrier<PIPE_ALL>();
    return scratch.GetValue(8);
}

__aicore__ inline void FinishPostCcu(const __gm__ kvaf::ccu::CcuResolveArgs* a, __gm__ uint32_t* state,
    uint32_t rows, __gm__ uint64_t* ready, bool trace, AscendC::LocalTensor<uint32_t> scratch) {
    using namespace AscendC;
    auto last = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
    Simt::VF_CALL<SignalExportRound>(Simt::Dim3{32,1,1}, state + kGatherControlLine * kPostWords + 2,
        rows, ready, last);
    PipeBarrier<PIPE_ALL>();
    if (!scratch.GetValue(0)) return;
    const uint64_t start = trace ? GetSystemCycle() : 0;
    Simt::VF_CALL<post_ccu::Publish>(Simt::Dim3{32,1,1}, a, state, rows, ready, start);
    PipeBarrier<PIPE_ALL>();
    if (trace) {
        Simt::VF_CALL<post_ccu::StampAndRelease>(Simt::Dim3{32,1,1}, a, ready, uint64_t(GetSystemCycle()));
        PipeBarrier<PIPE_ALL>();
    }
}
