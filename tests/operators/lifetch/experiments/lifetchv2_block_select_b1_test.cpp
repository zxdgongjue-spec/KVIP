// SPDX-License-Identifier: Apache-2.0
// Compile the actual B1 loops with a scalar model of the intrinsics they use.
// This checks indexing and stable compaction, not A5 codegen, AR or timing.
#include <algorithm>
#include <array>
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>

#define __aicore__
#define __simd_vf__
#define __ubuf__
namespace AscendC {
enum class SpecialPurposeReg { AR };
enum class HardEvent { V_S };
enum class CMPMODE { EQ, GE, LT };
constexpr int EVENT_ID0 = 0;
template <HardEvent> void SetFlag(int) {}
template <HardEvent> void WaitFlag(int) {}
int64_t bytes, overrideBytes = -1;
template <SpecialPurposeReg> int64_t GetSpr() { return overrideBytes == -1 ? bytes : overrideBytes; }
namespace Reg {
enum class MaskPattern { ALL };
enum class LoadDist { DIST_BRC_B16, DIST_NORM };
enum class GatherMaskMode { STORE_REG };
enum class PostLiteral { POST_MODE_UPDATE };
enum class MemType { VEC_STORE, VEC_LOAD };
template <MemType, MemType> void LocalMemBar() {}
template <SpecialPurposeReg> void ClearSpr() { bytes = 0; }
using MaskReg = std::array<bool, 128>;
struct Vector { std::array<uint16_t, 128> v{}; unsigned size = 0; };
template <typename> using RegTensor = Vector;
struct UnalignRegForStore {};
template <typename T> MaskReg UpdateMask(uint32_t &remaining) {
    MaskReg m{};
    auto n = std::min(remaining, 128u);
    std::fill_n(m.begin(), n, true);
    remaining -= n;
    return m;
}
template <typename T, MaskPattern> MaskReg CreateMask() {
    uint32_t n = 128;
    return UpdateMask<T>(n);
}
template <typename T, LoadDist dist> void LoadAlign(Vector &a, const T *p) {
    if constexpr (dist == LoadDist::DIST_BRC_B16) a.v.fill(uint16_t(*p));
    else std::copy_n(p, 128, a.v.begin());
}
void Duplicate(Vector &a, uint16_t x) { a.v.fill(x); }
void Arange(Vector &a, int start) { std::iota(a.v.begin(), a.v.end(), start); }
template <typename T, CMPMODE op>
void Compare(MaskReg &out, const Vector &a, const Vector &b, const MaskReg &valid) {
    for (unsigned i = 0; i < 128; ++i) {
        auto x = a.v[i], y = b.v[i];
        out[i] = valid[i] && (op == CMPMODE::EQ ? x == y : op == CMPMODE::GE ? x >= y : x < y);
    }
}
void Select(Vector &out, const Vector &a, const Vector &b, const MaskReg &m) {
    for (unsigned i = 0; i < 128; ++i) out.v[i] = m[i] ? a.v[i] : b.v[i];
}
void Add(Vector &out, const Vector &a, const Vector &b, const MaskReg &m) {
    for (unsigned i = 0; i < 128; ++i) if (m[i]) out.v[i] = a.v[i] + b.v[i];
}
void And(Vector &out, const Vector &a, const Vector &b, const MaskReg &m) {
    for (unsigned i = 0; i < 128; ++i) if (m[i]) out.v[i] = a.v[i] & b.v[i];
}
template <typename T, GatherMaskMode>
void Squeeze(Vector &out, const Vector &a, const MaskReg &m) {
    out.size = 0;
    for (unsigned i = 0; i < 128; ++i) if (m[i]) out.v[out.size++] = a.v[i];
}
template <typename T, PostLiteral>
void StoreUnAlign(T *out, const Vector &a, UnalignRegForStore &) {
    std::copy_n(a.v.begin(), a.size, out + bytes / 2);
    bytes += a.size * 2;
}
void StoreUnAlignPost(uint16_t *, UnalignRegForStore &) {}
} // namespace Reg
} // namespace AscendC
using namespace AscendC;
#include "vf_block_select_b1.h"

constexpr unsigned K = 2048, chunk = 16384;
using Scores = std::vector<uint16_t>;
unsigned fast, fallback;
std::vector<unsigned> check(Scores values, uint32_t cutoff) {
    // Independent reference: globally stable GT followed by globally stable EQ.
    std::vector<unsigned> expected;
    for (unsigned i = 0; i < values.size(); ++i) if (values[i] > cutoff) expected.push_back(i);
    for (unsigned i = 0; i < values.size(); ++i) if (values[i] == cutoff) expected.push_back(i);
    Scores tmp(values.size(), 0x5555);
    bool used = topkb16gather::TryBlockSelectB1(tmp.data(), values.data(), &cutoff, K, values.size());
    assert(used == (values.size() >= 8192 && values.size() <= 18432 && values.size() % 256 == 0 &&
                    expected.size() >= K && expected.size() <= 4096 && overrideBytes == -1));
    if (used) {
        ++fast;
        assert(bytes == int64_t(expected.size() * 2));
        auto out = tmp.begin() + topkb16gather::kB1Capacity;
        assert(std::equal(expected.begin(), expected.end(), out));
        return {out, out + K};
    }
    ++fallback;
    expected.resize(std::min<size_t>(K, expected.size()));
    return expected;
}

void replay(const Scores &input) {
    Scores history;
    std::vector<unsigned> ids;
    for (unsigned start = 0; start < input.size(); start += chunk) {
        auto n = std::min<size_t>(chunk, input.size() - start);
        Scores merged(history);
        merged.insert(merged.end(), input.begin() + start, input.begin() + start + n);
        merged.resize((merged.size() + 255) / 256 * 256, 0);
        auto sorted = merged;
        std::nth_element(sorted.begin(), sorted.begin() + K - 1, sorted.end(), std::greater<uint16_t>());
        auto positions = check(merged, sorted[K - 1]);
        std::vector<unsigned> next;
        history.clear();
        for (auto i : positions) {
            unsigned id = i < ids.size() ? ids[i] : start + i - ids.size();
            assert(id < start + n && input[id] == merged[i]);
            history.push_back(merged[i]);
            next.push_back(id);
        }
        ids = next;
        std::sort(next.begin(), next.end());
        assert(std::adjacent_find(next.begin(), next.end()) == next.end());
    }
    auto sorted = input;
    std::partial_sort(sorted.begin(), sorted.begin() + K, sorted.end(), std::greater<uint16_t>());
    std::sort(history.begin(), history.end(), std::greater<uint16_t>());
    assert(std::equal(history.begin(), history.end(), sorted.begin()));
}

int main() {
    std::mt19937 gen(44);
    for (unsigned m : {0, 2047, 2048, 2049, 2175, 2176, 2177, 4095, 4096, 4097, 18432}) {
        for (unsigned gt : {0, 1, 127, 128, 129, 2047}) {
            Scores v(18432, 1);
            auto late = std::min(gt, m);
            std::fill_n(v.begin(), m - late, 2);
            std::fill_n(v.rbegin(), late, 3);
            check(v, 2);
        }
    }
    check(Scores(18432, 65535), 0);
    check(Scores(18432, 0), 0);
    Scores v(8192, 0);
    std::fill_n(v.rbegin(), K, 65535);
    check(v, 65535);
    check(v, 1);
    for (auto bad : {-2, 0, 4095, 4097, 8194}) {
        overrideBytes = bad;
        check(v, 65535);
    }
    overrideBytes = -1;
    for (unsigned n : {2049, 7936, 8191, 8192, 8193, 16383, 16384, 16385, 32767, 65536, 131071, 131072, 1048576}) {
        for (unsigned levels : {1, 2, 4, 17, 256, 65536}) {
            Scores values(n);
            for (auto &x : values) x = gen() % levels;
            replay(values);
        }
    }
    for (unsigned t = 0; t < 1024; ++t) {
        Scores a((32 + gen() % 41) * 256, 0);
        unsigned m = 2048 + gen() % 2049;
        std::fill_n(a.begin(), m, 1);
        std::fill_n(a.begin(), gen() % K, 2);
        std::shuffle(a.begin(), a.end(), gen);
        check(a, 1);
    }
    std::printf("B1_HOST_PASS fast=%u fallback=%u\n", fast, fallback);
}
