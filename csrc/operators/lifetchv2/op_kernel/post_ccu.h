// SPDX-License-Identifier: Apache-2.0
#pragma once

// The row control assigns one worker per Post group. The striped variant
// distributes whole 64-read waves from the same ordered gather across workers.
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

// Leave Q1 free to commit and publish, even for lists shorter than three.
__aicore__ inline void InstallSlice(uint32_t q, uint32_t unique, uint32_t& begin, uint32_t& count) {
    const uint32_t rank = q > 1 ? q - 1 : q;
    begin = unique * rank / 3;
    count = q == 1 ? 0 : unique * (rank + 1) / 3 - begin;
}

__simt_callee__ inline bool CarryMode(uint32_t workers, uint32_t rows, uint32_t order, bool carry) {
    if (workers == 7) return carry == (lifetch_stripe::CarryWidth(order) != 0);
    return !carry || (workers == 6 && rows == 4);
}

__simt_callee__ inline uint32_t Issued(uint32_t combined, uint64_t nextCarry, uint32_t width) {
    // Never discard a partial wave on the last lease. Invalid alignments
    // fail the mode check and cannot cause a division by zero.
    return nextCarry && width ? combined / width * width : combined;
}

// Full stripes in the two fast seven-worker orders have a closed form.
// Avoid translating through a wave-major index, then dividing by the
// runtime worker count again to recover the worker, local slot and length.
__simt_callee__ inline void WriteFullStripe1(const lifetch_stripe::Layout& layout,
    __gm__ uint64_t* desc, uint32_t issued, uint32_t j, uint64_t remote, uint64_t dst) {
    const uint32_t w = j % 7, local = j / 7;
    const uint32_t k = local / kWave, lane = local % kWave;
    const uint32_t word = layout.FullBase(w, k) + 2 * lane;
    asc_stwt(desc + word, dst);
    asc_stwt(desc + word + 1, remote);
    if (!lane) {
        // The next stripe might be short but still contain a whole wave
        // for this worker. A subwave or binary tail does not continue it.
        const uint32_t end = (k + 1) * lifetch_stripe::sevenWidth + (w + 1) * kWave;
        asc_stwt(desc + word + 128, uint64_t(end <= issued));
    }
}

// The gather columns retain their original row order. Only the private CCU
// list is shifted. A partial final stripe belongs to the next lease, where
// its actual wave and tail placement will depend on that lease's row counts.
__simt_callee__ inline void WriteStripePair(const lifetch_stripe::Layout& layout,
    __gm__ uint64_t* desc, uint64_t nextCarry, uint32_t issued, uint32_t j,
    uint64_t remote, uint64_t dst, uint32_t order, uint32_t cursor) {
    if (j >= issued) {
        auto out = reinterpret_cast<__gm__ uint64_t*>(nextCarry) + 8 + 2 * (j - issued);
        asc_stwt(out, remote);
        asc_stwt(out + 1, dst);
        return;
    }
    uint32_t w, local;
    if (order == lifetch_stripe::rotate128) {
        const auto pos = lifetch_stripe::RotatedPair(j, issued, cursor, !nextCarry);
        w = pos.worker;
        local = pos.local;
        // Every intermediate worker receives a multiple of two W64s.
        // Only the first lane of a wave needs to know the worker count.
        if (nextCarry) {
            const uint32_t lane = local % kWave;
            const uint32_t word = layout.FullBase(w, local / kWave) + 2 * lane;
            asc_stwt(desc + word, dst);
            asc_stwt(desc + word + 1, remote);
            if (!lane) {
                const uint32_t n = lifetch_stripe::WorkerCount(layout, issued, w, order, cursor, false);
                asc_stwt(desc + word + 128, uint64_t(local + kWave < n));
            }
            return;
        }
    } else {
        const uint32_t position = lifetch_stripe::PairIndex(j, issued, order);
        w = layout.Worker(position);
        local = layout.Local(position);
    }
    const uint32_t n = lifetch_stripe::WorkerCount(layout, issued, w, order, cursor, !nextCarry);
    const uint32_t word = layout.Pair(w, n, local);
    asc_stwt(desc + word, dst);
    asc_stwt(desc + word + 1, remote);
    // A wave can span Qs, rows and lists. Only its first entry owns the
    // continuation bit. Each remainder also has exactly one writer.
    if (local % 64 == 0 && local / 64 < n / 64) {
        asc_stwt(desc + word + 128, uint64_t(local / 64 + 1 < n / 64));
    } else if (local / 64 == n / 64 && local % 16 == 0) {
        if (local / 16 < n / 16) {
            asc_stwt(desc + word + 32, uint64_t(local / 16 + 1 < n / 16));
        } else {
            for (uint32_t bit = 0; bit < 4; ++bit)
                asc_stwt(desc + layout.Body(w) + layout.rem + 30 + bit, uint64_t((n >> bit) & 1));
        }
    }
}

struct StripeInput {
    uint32_t index, offset, slot;
    uint64_t block;
};

// The first two rows can write their pairs as soon as eight mapping
// flags are visible. Preserve stripe-1 on complete 448s on either side.
// Only the stripe crossing the split uses linear W64 slots, independent
// of the final length. Each half still owns its original gather indices.
__simt_callee__ inline void WriteLocalPair(const lifetch_stripe::Layout& layout,
    __gm__ uint64_t* desc, uint32_t split, uint32_t issued, uint32_t j, uint64_t remote, uint64_t dst) {
    constexpr uint32_t width = lifetch_stripe::sevenWidth;
    const uint32_t base = j / width * width;
    if (j < split) {
        const bool full = base + width <= split;
        const uint32_t w = full ? j % 7 : j / kWave % 7;
        const uint32_t lane = full ? j / 7 % kWave : j % kWave;
        const uint32_t word = layout.FullBase(w, j / width) + 2 * lane;
        asc_stwt(desc + word, dst);
        asc_stwt(desc + word + 1, remote);
    } else if (base >= split && base + width <= issued) {
        WriteFullStripe1(layout, desc, issued, j, remote, dst);
    } else {
        WriteStripePair(layout, desc, 0, issued, j, remote, dst,
            base < split ? 0 : lifetch_stripe::stagedLocal, 0);
    }
}

// The second half knows the true length. Its first Q owns continuation
// words for waves starting in the first half, including a split W64.
// These words are disjoint from the pairs and from all later wave heads.
__simt_callee__ inline void LocalContinuation(const lifetch_stripe::Layout& layout,
    __gm__ uint64_t* desc, uint32_t split, uint32_t issued, uint32_t tid) {
    static_assert(2 * lifetchv2::kFetchRequestsPerRow == 256 * kWave);
    if (tid * kWave >= split || (tid + 1) * kWave > issued) return;
    const uint32_t word = layout.FullBase(tid % 7, tid / 7);
    asc_stwt(desc + word + 128, uint64_t((tid + 8) * kWave <= issued));
}

// If rows 2 and 3 together could not complete the split wave, its
// first-half prefix is still in a raw W64 slot. The winning VF moves
// those <=63 pairs after all writers have voted, before opening the
// gate. The destination subwave/tail regions never alias full slots.
__simt_callee__ inline void FinishLocalTail(__gm__ uint64_t* desc,
    uint32_t split, uint32_t issued, uint32_t tid) {
    const uint32_t wave = issued / kWave, j = wave * kWave + tid;
    if (j >= split) return;
    const auto layout = lifetch_stripe::Make(7, 4 * lifetchv2::kFetchRequestsPerRow);
    const uint32_t word = layout.FullBase(wave % 7, wave / 7) + 2 * tid;
    WriteStripePair(layout, desc, 0, issued, j, asc_ldcg(desc + word + 1), asc_ldcg(desc + word), 0, 0);
}

__simt_callee__ inline void EmitLocalSlots(uint32_t tid, __ubuf__ uint32_t* ids,
    uint32_t valid, __gm__ uint32_t* mapping) {
    constexpr uint32_t miss = 1U << 31;
    for (uint32_t i = tid - 256; i < lifetchv2::kFetchRequestsPerRow / 4; i += 256) {
        uint32_t entry = i < valid ? ids[i] : UINT32_MAX;
        if (entry != UINT32_MAX && (entry & miss)) entry = asc_ldcg(mapping + (entry & ~miss));
        ids[i] = entry;
    }
}

// A seven-worker header occupies a separate 64 B line before wave zero.
// These stores are private until the last descriptor writer fences and
// publishes the prefetch token. Neither the SDK nor a second row writes it.
__simt_callee__ inline void StageHeader(const __gm__ CcuResolveArgs* a,
    uint32_t issued, uint32_t cursor, bool finalGroup, uint32_t tid, uint32_t order) {
    const auto layout = lifetch_stripe::Make(7, 4 * lifetchv2::kFetchRequestsPerRow);
    const uint32_t worker = tid / 8, field = tid % 8;
    const uint32_t n = lifetch_stripe::WorkerCount(layout, issued, worker, order, cursor, finalGroup);
    const uint64_t base = a->desc_hbm_base, row = base + 8 * layout.Body(worker);
    const bool sub = (n % kWave) >= 16, rem = n % 16 != 0;
    uint64_t value = 0;
    if (n) {
        switch (field) {
            case 0: value = n >= 2 * kWave ? row : 0; break;
            case 1: value = n >= kWave; break;
            case 2: value = sub ? row + 8 * layout.sub : 0; break;
            case 3: value = sub; break;
            case 4: value = rem ? row + 8 * layout.rem : 0; break;
            case 5: value = rem; break;
            case 6: value = n; break;
            default: value = base + 8 * 7 * kPrologue;
        }
    }
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(base) + worker * kPrologue + field, value);
}

__simt_callee__ inline StripeInput ReadStripeInput(const __gm__ CcuResolveArgs* a, uint32_t pageBase,
    uint32_t pages, __gm__ uint32_t* tokens, __gm__ uint32_t* slots, uint32_t i) {
    const uint32_t token = asc_ldcg(tokens + i);
    const uint32_t index = pageBase + token / 128;
    if (token / 128 >= pages || index >= a->table_capacity || index >= a->available_table_entries ||
        !asc_ldcg(reinterpret_cast<__gm__ uint8_t*>(a->valid_table) + index))
        return {0, 0, 0, 0};
    const uint64_t block = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(a->address_table) + index);
    return {index, token % 128 * 656U, asc_ldcg(slots + i), block};
}

// PackUniqueLocal sets its four mapping flags only after reserving the
// row cursor and draining the GM stores. Each of the at most four rows
// has its own live group of four AIVs. In paired mode the second score
// round runs independently on the 24 remaining cubes and its rows have
// different Post groups. No wait depends on recycling a busy Post group.
// The cursor survives until replay reset. Read it once per row, independently
// of whether any later validation will succeed, including for zero misses.
template<bool emit, bool packed = false>
__simt_callee__ inline void StripeBody(
    const __gm__ CcuResolveArgs* a, const __gm__ lifetchv2::GatherBindings* g,
    __gm__ uint32_t* state, __gm__ uint32_t* tokens, __gm__ uint32_t* slots,
    uint32_t row, uint32_t rows, uint32_t owner, uint32_t slotBase, uint32_t step,
    __gm__ int32_t* pages, uint32_t unique, uint32_t q, __ubuf__ uint32_t* scratch,
    uint64_t prevCarry, uint64_t nextCarry, __ubuf__ uint32_t* ids, uint32_t valid,
    __gm__ uint32_t* mapping, __gm__ uint64_t* addresses, uint64_t maxOffset,
    __ubuf__ uint64_t* pairs = nullptr, __ubuf__ uint32_t* local = nullptr) {
    using namespace lifetchv2;
    constexpr uint32_t invalid = uint32_t(LiduStatus::InvalidTransportAddress);
    constexpr uint32_t bytes = 656, pageBytes = 128 * bytes;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const uint32_t workers = a->worker_count;
    const uint32_t order = lifetch_stripe::OrderBlock(a->sequence, workers, rows);
    const uint64_t group = uint64_t(owner) * g->layerGroups + g->ownerGroup;
    const uint32_t capacity = rows * kFetchRequestsPerRow;
    if (rows > 4 || row >= rows || q >= 4 || unique > kFetchRequestsPerRow ||
        (workers != 4 && workers != 6 && workers != 7) ||
        !CarryMode(workers, rows, order, prevCarry || nextCarry) ||
        order == UINT32_MAX || a->ready_word ||
        a->wave_reads != 64 || a->resolver_blocks || a->pipeline_stage ||
        a->pipeline_prime_waves != 1 || a->request_capacity != capacity || g->capacity != capacity ||
        a->token_bytes != bytes || a->tokens_per_block != 128 || !a->address_table || !a->valid_table ||
        !a->output_base || a->output_bytes < bytes || a->output_base > UINT64_MAX - a->output_bytes ||
        a->remote_region_length < pageBytes || a->remote_region_base > UINT64_MAX - a->remote_region_length ||
        a->registered_remote_bytes < a->remote_region_length ||
        a->registered_remote_base > UINT64_MAX - a->registered_remote_bytes ||
        !g->qcap || group >= (uint64_t(INT32_MAX) + 1) / g->qcap ||
        a->indices != g->indices || a->offsets != g->offsets || a->output_indices != g->outputIndices ||
        a->miss_count != g->count) {
        if (!tid) scratch[8] = invalid;
        return;
    }
    const auto layout = lifetch_stripe::Make(workers, capacity);
    if (a->desc_hbm_bytes < 8 * layout.Body(workers)) {
        if (!tid) scratch[8] = invalid;
        return;
    }
    // This row has already joined its own four mapping flags. While warp 0
    // waits for the other rows, the seven free warps can resolve up to 224
    // row-local inputs. No cross-row index or descriptor write before the
    // prefix barrier. Warp 0 handles positions 224..255 after the join.
    const bool fast = (order & lifetch_stripe::fastPost) != 0;
    const bool localList = order == lifetch_stripe::stagedLocal;
    const bool earlySlots = localList || order == lifetch_stripe::staged448;
    const uint32_t pageBase = uint32_t(group * g->qcap);
    // A valid UB buffer may start at offset zero. Specialize by mode.
    const uint32_t begin = packed ? tid : unique * q / 4 + (fast ? ((tid + 224) & 255) : tid);
    const uint32_t end = packed ? scratch[0] : unique * (q + 1) / 4;
    if (packed && (!lifetch_stripe::StagedOrder(order) || end > kFetchRequestsPerRow / 4 ||
                  scratch[1] > unique || end > unique - scratch[1])) {
        if (!tid) scratch[8] = invalid;
        return;
    }
    StripeInput early{};
    bool badAddress = false;
    if (tid < 32) {
        const uint32_t visibleRows = localList && row < 2 ? 2U : rows;
        uint32_t done;
        do {
            done = asc_ballot(tid >= visibleRows * 4 || asc_ldcg(state + (tid / 4) * kStateWords +
                kMappingFlags + tid % 4) != 0);
        } while (done != UINT32_MAX);
        const uint32_t n = tid < visibleRows ? asc_ldcg(state + tid * kStateWords + kCursorLine * kPostWords) : 0;
        uint32_t first = 0, total = 0, split = 0;
        const uint32_t bad = asc_ballot(n > kFetchRequestsPerRow || (tid == row && n != unique));
        for (uint32_t r = 0; r < visibleRows; ++r) {
            const uint32_t count = asc_shfl(n, r);
            if (r < row) first += count;
            total += count;
            if (r == 1) split = total;
        }
        if (!tid) {
            // All 16 mapping flags are visible on paths with carry. This
            // includes the previous lease's elected lane, which published
            // the carry count before advancing past Posted.
            const uint64_t incoming = prevCarry ? asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(prevCarry)) : 0;
            const uint64_t cursor = prevCarry && order == lifetch_stripe::rotate128 ?
                asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(prevCarry) + 1) : 0;
            const uint32_t width = workers == 7 ? lifetch_stripe::CarryWidth(order) : kExportStripeReads;
            const uint32_t issued = Issued(total + uint32_t(incoming), nextCarry, width);
            scratch[8] = bad || (prevCarry && incoming >= width) || cursor >= 7 || issued > capacity ? invalid : 0U;
            scratch[9] = first;
            scratch[10] = total;
            scratch[11] = uint32_t(incoming);
            scratch[12] = issued;
            scratch[14] = uint32_t(cursor);
            if (localList) scratch[15] = split;
            // Keep the vote immutable after the barrier. Slower warps must
            // not race a faster warp's address error in the atomic result.
            scratch[13] = scratch[8];
        }
    } else if (!packed && tid < 256 && fast && begin < end) {
        early = ReadStripeInput(a, pageBase, g->qcap, tokens, slots, begin);
    }
    if constexpr (emit) {
        // ValidateExportPages and the row's mapping join have completed.
        // Hide the dependent DDR lookup under the cross-row prefix vote.
        // Keep the result private until warp 0 has initialized scratch[8].
        if (!packed && tid >= 256) {
            for (uint32_t i = unique * q / 4 + (tid - 256); i < end; i += 256) {
                const uint64_t addr = asc_ldcg(addresses + asc_ldcg(tokens + i));
                if (!addr || addr > maxOffset) badAddress = true;
            }
        }
        // PackUniqueLocal already joined all four mappings of this row.
        // The slots remain private until validation succeeds, so they can
        // run concurrently with the other rows' prefix vote.
        if (earlySlots && tid >= 256) EmitLocalSlots(tid, ids, valid, mapping);
    }
    asc_syncthreads();
    if (scratch[13]) return;
    const uint32_t issued = scratch[12], cursor = scratch[14];
    const uint32_t split = localList ? scratch[15] : 0;
    if (lifetch_stripe::StagedOrder(order) && row == (localList ? 2U : 0U) && !q && tid < 56)
        StageHeader(a, issued, cursor, !nextCarry, tid, order);
    if (localList && row == 2 && !q && tid < 256)
        LocalContinuation(layout, reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base), split, issued, tid);
    if constexpr (emit) {
        // The upper eight warps share the prefix barrier, but own no pairs.
        // This is the linear export specialization of EmitV2Slots<false>.
        if (tid >= 256) {
            if (badAddress) asc_atomic_or(scratch + 8, invalid);
            if (!earlySlots) EmitLocalSlots(tid, ids, valid, mapping);
            asc_threadfence();
            return;
        }
    }
    const uint32_t first = scratch[9], incoming = scratch[11];
    const uint32_t fastEnd = fast && order != lifetch_stripe::rotate128 ?
        issued / lifetch_stripe::sevenWidth * lifetch_stripe::sevenWidth : 0;
    auto desc = reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base);
    if (incoming) {
        // At most 56 entries per Q, including an empty local round that
        // forwards the whole prefix. Never read or write another Q's slots.
        const uint32_t lane = 4 * row + q;
        const uint32_t j = incoming * lane / 16 + tid;
        if (j < incoming * (lane + 1) / 16) {
            auto pair = reinterpret_cast<__gm__ uint64_t*>(prevCarry) + 8 + 2 * j;
            const uint64_t remote = asc_ldcg(pair), dst = asc_ldcg(pair + 1);
            if (remote < a->registered_remote_base || dst < a->output_base ||
                remote - a->registered_remote_base > a->remote_region_length - bytes ||
                dst - a->output_base > a->output_bytes - bytes) {
                asc_atomic_or(scratch + 8, invalid);
            } else if (j < fastEnd) {
                WriteFullStripe1(layout, desc, issued, j, remote, dst);
            } else {
                WriteStripePair(layout, desc, nextCarry, issued, j, remote, dst, order, cursor);
            }
        }
    }
    for (uint32_t i = begin; i < end; i += 256) {
        if constexpr (packed) {
            // Pack assigned contiguous ordinals before materializing the
            // public list. Keep them even when this Q owns an uneven slice.
            const uint32_t token = local[kFetchRequestsPerRow / 2 + i];
            const uint32_t j = first + scratch[1] + i;
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->indices) + j, pageBase + token / 128);
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->offsets) + j, (token % 128) * bytes);
            asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->output_indices) + j, local[i]);
            if (localList)
                WriteLocalPair(layout, desc, split, issued, j, pairs[2 * i], pairs[2 * i + 1]);
            else if (incoming + j < fastEnd)
                WriteFullStripe1(layout, desc, issued, incoming + j, pairs[2 * i], pairs[2 * i + 1]);
            else
                WriteStripePair(layout, desc, nextCarry, issued, incoming + j,
                                pairs[2 * i], pairs[2 * i + 1], order, cursor);
            continue;
        }
        const StripeInput input = fast && tid >= 32 && i == begin ?
            early : ReadStripeInput(a, pageBase, g->qcap, tokens, slots, i);
        if (!input.block) {
            asc_atomic_or(scratch + 8, invalid);
            continue;
        }
        const uint64_t dst = V2OutputSlot(pages, input.slot, slotBase, step);
        const uint64_t relative = input.block - a->remote_region_base;
        const uint32_t index = input.index, offset = input.offset;
        if (input.block < a->remote_region_base || relative > a->remote_region_length - pageBytes ||
            relative + offset > a->registered_remote_bytes - bytes || dst >= a->output_rows ||
            dst > INT32_MAX || dst * bytes > a->output_bytes - bytes) {
            asc_atomic_or(scratch + 8, invalid);
            continue;
        }
        // Generate both representations from the same validated token and slot.
        const uint32_t j = first + i;
        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->indices) + j, index);
        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->offsets) + j, offset);
        asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->output_indices) + j, uint32_t(dst));
        const uint64_t remote = a->registered_remote_base + relative + offset;
        const uint64_t target = a->output_base + dst * bytes;
        const uint32_t combined = incoming + j;
        if (localList) {
            WriteLocalPair(layout, desc, split, issued, j, remote, target);
        } else if (combined < fastEnd) {
            WriteFullStripe1(layout, desc, issued, combined, remote, target);
        } else {
            WriteStripePair(layout, desc, nextCarry, issued, combined, remote, target, order, cursor);
        }
    }
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(256) inline void GatherAndStripe(
    const __gm__ CcuResolveArgs* a, const __gm__ lifetchv2::GatherBindings* g,
    __gm__ uint32_t* state, __gm__ uint32_t* tokens, __gm__ uint32_t* slots,
    uint32_t row, uint32_t rows, uint32_t owner, uint32_t slotBase, uint32_t step,
    __gm__ int32_t* pages, uint32_t unique, uint32_t q, __ubuf__ uint32_t* scratch,
    uint64_t prevCarry = 0, uint64_t nextCarry = 0) {
    StripeBody<false>(a, g, state, tokens, slots, row, rows, owner, slotBase, step, pages, unique, q,
        scratch, prevCarry, nextCarry, nullptr, 0, nullptr, nullptr, 0);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void EmitAndStripe(
    const __gm__ CcuResolveArgs* a, const __gm__ lifetchv2::GatherBindings* g,
    __gm__ uint32_t* state, __gm__ uint32_t* tokens, __gm__ uint32_t* slots,
    uint32_t row, uint32_t rows, uint32_t owner, uint32_t slotBase, uint32_t step,
    __gm__ int32_t* pages, uint32_t unique, uint32_t q, __ubuf__ uint32_t* scratch,
    uint64_t prevCarry, uint64_t nextCarry, __ubuf__ uint32_t* ids, uint32_t valid,
    __gm__ uint32_t* mapping, __gm__ uint64_t* addresses, uint64_t maxOffset) {
    StripeBody<true>(a, g, state, tokens, slots, row, rows, owner, slotBase, step, pages, unique, q,
        scratch, prevCarry, nextCarry, ids, valid, mapping, addresses, maxOffset);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(512) inline void EmitPacked(
    const __gm__ CcuResolveArgs* a, const __gm__ lifetchv2::GatherBindings* g,
    __gm__ uint32_t* state, uint32_t row, uint32_t owner, uint32_t unique, uint32_t q,
    __ubuf__ uint32_t* scratch, uint64_t prevCarry, uint64_t nextCarry,
    __ubuf__ uint32_t* ids, uint32_t valid, __gm__ uint32_t* mapping,
    __ubuf__ uint64_t* pairs, __ubuf__ uint32_t* local) {
    StripeBody<true, true>(a, g, state, nullptr, nullptr, row, 4, owner, 0, 1, nullptr, unique, q,
        scratch, prevCarry, nextCarry, ids, valid, mapping, nullptr, 0, pairs, local);
}

// The existing Validated join has collected all four Q statuses and fenced
// their writes. Q1 commits the row exactly once, even on a failed validation.
__simt_callee__ inline void CommitRow(
    __gm__ uint32_t* state, uint32_t row, uint32_t rows, uint32_t first,
    uint32_t count, uint32_t error, __ubuf__ uint32_t* last, uint64_t start) {
    using namespace lifetchv2;
    if (AscendC::Simt::GetThreadIdx()) return;
    auto entry = state + row * kStateWords + kGatherPrefixLine * kPostWords;
    asc_stcg(entry + ExportFirst, error ? 0U : first);
    asc_stcg(entry + ExportCount, error ? 0U : count);
    // In a traced merged call, each Q1 enters *after* its four lanes have
    // validated. The final atomic winner need not have the latest timestamp.
    if (start) {
        asc_stcg(entry + 4, uint32_t(start));
        asc_stcg(entry + 5, uint32_t(start >> 32));
    }
    asc_threadfence();
    asc_stcg(entry + ExportState, uint32_t(error ? ExportFailed : ExportReady));
    asc_threadfence();
    *last = rows == 1 || asc_atomic_add(state + kGatherControlLine * kPostWords + 2, 1U) + 1 == rows;
    asc_threadfence();
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void CommitStripe(
    __gm__ uint32_t* state, uint32_t row, uint32_t rows, uint32_t first,
    uint32_t count, uint32_t error, __ubuf__ uint32_t* last) {
    CommitRow(state, row, rows, first, count, error, last, 0);
}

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
// publication and fence. Any row error poisons all worker headers, including
// on replay after a populated list. Unused workers also get fresh zeroes.
__simt_callee__ inline void PublishRows(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* state, uint32_t rows,
    __gm__ uint64_t* ready, uint64_t start, bool fastPublish,
    uint64_t prevCarry, uint64_t nextCarry, bool merged) {
    using namespace lifetchv2;
    const uint32_t tid = AscendC::Simt::GetThreadIdx();
    const uint32_t worker = tid / 8, field = tid % 8;
    uint32_t total = 0, active = 0, count = 0;
    bool ok = true;
    if (fastPublish) {
        // CommitStripe already fenced every row before electing the final Q1.
        // Both warps read the same immutable prefixes. All lanes participate
        // in the shuffles and ballot, including the unused header lanes.
        const uint32_t lane = tid % 32;
        uint32_t n = 0, first = 0, phase = 0, expected = 0;
        if (lane < rows) {
            auto entry = state + lane * kStateWords + kGatherPrefixLine * kPostWords;
            n = asc_ldcg(entry + ExportCount);
            first = asc_ldcg(entry + ExportFirst);
            phase = asc_ldcg(entry + ExportState);
        }
        for (uint32_t r = 0; r < rows; ++r) {
            if (lane == r) expected = total;
            total += asc_shfl(n, r);
        }
        ok = asc_ballot(lane >= rows ||
            (phase == ExportReady && first == expected && n <= kFetchRequestsPerRow)) == UINT32_MAX;
    } else {
        for (uint32_t r = 0; r < rows; ++r) {
            auto entry = state + r * kStateWords + kGatherPrefixLine * kPostWords;
            const uint32_t n = asc_ldcg(entry + ExportCount);
            ok = ok && asc_ldcg(entry + ExportState) == ExportReady &&
                asc_ldcg(entry + ExportFirst) == total && n <= kFetchRequestsPerRow;
            total += n;
            active += n != 0;
            if (r == worker) count = n;
        }
    }
    const bool stripe = a->pipeline_prime_waves == 1;
    const uint32_t configured = a->worker_count;
    const uint32_t order = lifetch_stripe::OrderBlock(a->sequence, configured, rows);
    ok = ok && (!order || (order != UINT32_MAX && stripe && fastPublish)) &&
        bool(order & lifetch_stripe::fastPost) == merged;
    const uint32_t workers = stripe && (configured == 6 || configured == 7) ? configured : kWorkers;
    const auto layout = lifetch_stripe::Make(workers, stripe ? rows * kFetchRequestsPerRow :
                                                        kWorkers * kFetchRequestsPerRow);
    const uint32_t gathered = total;
    uint32_t cursor = 0;
    ok = ok && CarryMode(workers, rows, order, prevCarry || nextCarry);
    if (prevCarry || nextCarry) {
        const uint64_t incoming = ok && prevCarry ? asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(prevCarry)) : 0;
        if (ok && prevCarry && order == lifetch_stripe::rotate128) {
            const uint64_t startWorker = asc_ldcg(reinterpret_cast<__gm__ uint64_t*>(prevCarry) + 1);
            ok = startWorker < 7;
            if (ok) cursor = uint32_t(startWorker);
        }
        const uint32_t combined = gathered + uint32_t(incoming);
        const uint32_t width = workers == 7 ? lifetch_stripe::CarryWidth(order) : kExportStripeReads;
        total = Issued(combined, nextCarry, width);
        ok = ok && fastPublish && stripe && rows == 4 &&
             incoming < width && total <= a->request_capacity;
        if (!tid && nextCarry) {
            // CommitStripe has joined and fenced every writer. Publish even
            // zero and poison so no replay can inherit a previous count.
            if (order == lifetch_stripe::rotate128) {
                asc_stwt(reinterpret_cast<__gm__ uint64_t*>(nextCarry) + 1,
                    ok ? uint64_t(lifetch_stripe::NextCursor(cursor, total)) : uint64_t(UINT64_MAX));
            }
            asc_stwt(reinterpret_cast<__gm__ uint64_t*>(nextCarry),
                     ok ? uint64_t(combined - total) : uint64_t(UINT64_MAX));
        }
    }
    if (stripe) {
        active = lifetch_stripe::ActiveWorkers(total, workers, order, cursor, !nextCarry);
        count = worker < workers ?
            lifetch_stripe::WorkerCount(layout, total, worker, order, cursor, !nextCarry) : 0U;
        // The trusted rowCountPointers reset already wrote zero. On a binding
        // mismatch the lease's count address may belong to another round.
        if (!tid && ok) asc_stcg(reinterpret_cast<__gm__ uint32_t*>(a->miss_count), gathered);
    }
    const uint64_t base = a->desc_hbm_base;
    auto desc = reinterpret_cast<__gm__ uint64_t*>(base);
    const uint64_t row = base + 8 * layout.Body(worker);
    const uint64_t stage2 = base + 8 * workers * kPrologue;
    uint64_t value = 0;
    if (ok && count) {
        const bool sub = (count % kWave) >= 16, rem = (count % 16) != 0;
        switch (field) {
            case 0: value = count >= 2 * kWave ? row : 0; break;
            case 1: value = count >= kWave; break;
            case 2: value = sub ? row + 8 * layout.sub : 0; break;
            case 3: value = sub; break;
            case 4: value = rem ? row + 8 * layout.rem : 0; break;
            case 5: value = rem; break;
            case 6: value = count; break;
            default: value = stage2;
        }
    }
    if (worker < workers) asc_stwt(desc + worker * kPrologue + field, value);
    if (!tid) {
        if (merged && start) {
            // Bound finalization by the last validated Q1 entry. Reading
            // these stamps after the join also covers reordered arrivals.
            for (uint32_t r = 0; r < rows; ++r) {
                auto entry = state + r * kStateWords + kGatherPrefixLine * kPostWords;
                const uint64_t tick = asc_ldcg(entry + 4) | (uint64_t(asc_ldcg(entry + 5)) << 32);
                if (tick > start) start = tick;
            }
        }
        auto status = reinterpret_cast<__gm__ uint64_t*>(a->status_hbm);
        const uint64_t sequence = asc_ldcg(status + 1) + 1;
        asc_stwt(desc + workers * kPrologue, uint64_t(ok ? 1 : 2));
        // CCU polls only the first word. The host verifies the order in the
        // adjacent padding without touching the profiling timestamps.
        if (workers == 7) asc_stwt(desc + workers * kPrologue + 1, uint64_t(ok ? order : 0));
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

__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void Publish(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* state, uint32_t rows,
    __gm__ uint64_t* ready, uint64_t start, bool fastPublish,
    uint64_t prevCarry = 0, uint64_t nextCarry = 0) {
    PublishRows(a, state, rows, ready, start, fastPublish, prevCarry, nextCarry, false);
}

// A single 64-lane VF covers both the row commit and the final publication.
// The atomic election and all GM fences are identical to the split path.
// Both warps must see the same UB result before entering the publisher.
__simt_vf__ __aicore__ LAUNCH_BOUND(64) inline void CommitAndPublish(
    const __gm__ CcuResolveArgs* a, __gm__ uint32_t* state, __gm__ uint64_t* ready,
    uint32_t row, uint32_t first, uint32_t count, uint32_t error,
    __ubuf__ uint32_t* last, uint64_t start, uint64_t prevCarry = 0, uint64_t nextCarry = 0) {
    CommitRow(state, row, 4, first, count, error, last, start);
    asc_syncthreads();
    if (*last) PublishRows(a, state, 4, ready, start, true, prevCarry, nextCarry, true);
}

__simt_vf__ __aicore__ LAUNCH_BOUND(32) inline void StampAndRelease(
    const __gm__ CcuResolveArgs* a, __gm__ uint64_t* ready, uint64_t finish) {
    if (AscendC::Simt::GetThreadIdx()) return;
    asc_stwt(reinterpret_cast<__gm__ uint64_t*>(a->status_hbm) + 7, finish);
    Release(ready, reinterpret_cast<__gm__ uint64_t*>(a->desc_hbm_base + a->desc_hbm_bytes));
}
#include "post_fast_commit.h"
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
    uint32_t rows, __gm__ uint64_t* ready, bool trace, AscendC::LocalTensor<uint32_t> scratch,
    bool stripe, uint32_t row, uint32_t first, uint32_t count, uint32_t error, bool fastPublish = false,
    uint64_t prevCarry = 0, uint64_t nextCarry = 0) {
    using namespace AscendC;
    auto last = reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr());
    constexpr uint64_t fast = lifetch_stripe::orderTag | lifetch_stripe::fastPost | 1;
    if (stripe && fastPublish && rows == 4 && a->worker_count == 7 &&
        (a->sequence == fast || lifetch_stripe::FullPostTag(a->sequence))) {
        Simt::VF_CALL<post_ccu::CommitAndPublish>(Simt::Dim3{64,1,1}, a, state, ready,
            row, first, count, error, last, trace ? uint64_t(GetSystemCycle()) : uint64_t{0},
            prevCarry, nextCarry);
        PipeBarrier<PIPE_ALL>();
        if (!trace || !scratch.GetValue(0)) return;
    } else {
        if (stripe) {
            Simt::VF_CALL<post_ccu::CommitStripe>(Simt::Dim3{32,1,1}, state, row, rows, first, count, error, last);
        } else {
            Simt::VF_CALL<SignalExportRound>(Simt::Dim3{32,1,1}, state + kGatherControlLine * kPostWords + 2,
                rows, ready, last);
        }
        PipeBarrier<PIPE_ALL>();
        if (!scratch.GetValue(0)) return;
        const uint64_t start = trace ? GetSystemCycle() : 0;
        Simt::VF_CALL<post_ccu::Publish>(Simt::Dim3{64,1,1}, a, state, rows, ready, start, fastPublish,
                                         prevCarry, nextCarry);
        PipeBarrier<PIPE_ALL>();
    }
    if (trace) {
        Simt::VF_CALL<post_ccu::StampAndRelease>(Simt::Dim3{32,1,1}, a, ready, uint64_t(GetSystemCycle()));
        PipeBarrier<PIPE_ALL>();
    }
}
