// SPDX-License-Identifier: Apache-2.0
// CPU-only exact-index oracle for the LIFetchV2 TopK Cutoff Prefilter.
//
// The model intentionally mirrors the current AscendC contract:
//   * unsigned uint16 score keys;
//   * K=2048, Chunk=16384, 256-element alignment;
//   * stable GT pass followed by stable EQ pass;
//   * each later block selects from History[K] + Current[aligned block];
//   * short sequences (length <= K) return [0..length) without selection.
//
// This is an algorithmic contract test, not an AscendC implementation or a
// device-performance measurement.

#include <algorithm>
#include <array>
#include <cstdint>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr uint32_t kTopK = 2048;
constexpr uint32_t kChunk = 16384;
constexpr uint32_t kAlignment = 256;
constexpr uint32_t kInvalid = std::numeric_limits<uint32_t>::max();

struct Item {
    uint16_t score = 0;
    uint32_t token = kInvalid;
};

struct SelectEntry {
    uint16_t score = 0;
    // Index in the selector input. For later blocks: [0,K) is History,
    // [K,K+M) is the compacted candidate list; padding is kInvalid.
    uint32_t selectorIndex = kInvalid;
};

struct ChunkStats {
    uint32_t chunk = 0;
    uint32_t actual = 0;
    uint32_t aligned = 0;
    uint32_t candidateCount = 0;
    uint32_t candidateAligned = 0;
    bool skipped = false;
    bool fallback = false;
};

struct RunResult {
    std::vector<uint32_t> ids;
    std::vector<std::vector<uint32_t>> historyAfterChunk;
    std::vector<ChunkStats> chunks;
    uint64_t fullSelectorElements = 0;
    uint64_t prefilterSelectorElements = 0;
    uint64_t candidates = 0;
    uint64_t skippedChunks = 0;
    uint64_t compactedChunks = 0;
    uint64_t fallbackChunks = 0;
};

void check(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

uint32_t alignUp(uint32_t value, uint32_t alignment) {
    return value == 0 ? 0 : ((value + alignment - 1) / alignment) * alignment;
}

uint16_t cutoffOf(const std::vector<Item>& history) {
    check(history.size() == kTopK, "cutoff requested without a full history");
    uint16_t cutoff = std::numeric_limits<uint16_t>::max();
    for (const auto& item : history) cutoff = std::min(cutoff, item.score);
    return cutoff;
}

// Mirrors FindIdxGTOutputVFImpl followed by FindIdxEQOutputVFImpl.
// The threshold is the Kth-largest unsigned score. Both passes preserve the
// original input order; the output is not globally sorted by score.
std::vector<SelectEntry> stableGtEqTopK(std::vector<SelectEntry> input) {
    check(input.size() >= kTopK, "selector input shorter than K");

    std::vector<uint16_t> orderedScores;
    orderedScores.reserve(input.size());
    for (const auto& item : input) orderedScores.push_back(item.score);

    std::nth_element(orderedScores.begin(), orderedScores.begin() + (kTopK - 1),
                     orderedScores.end(), std::greater<uint16_t>());
    const uint16_t kth = orderedScores[kTopK - 1];

    std::vector<SelectEntry> output;
    output.reserve(kTopK);
    for (const auto& item : input) {
        if (item.score > kth) {
            output.push_back(item);
            if (output.size() == kTopK) return output;
        }
    }
    for (const auto& item : input) {
        if (item.score == kth) {
            output.push_back(item);
            if (output.size() == kTopK) return output;
        }
    }

    check(output.size() == kTopK, "GT/EQ selector failed to produce K entries");
    return output;
}

std::vector<Item> makeHistory(const std::vector<SelectEntry>& selected,
                              const std::vector<Item>* oldHistory,
                              const std::vector<uint32_t>* candidateOffsets,
                              uint32_t chunkStart,
                              uint32_t currentActual,
                              bool firstChunk) {
    std::vector<Item> history;
    history.reserve(kTopK);

    for (const auto& entry : selected) {
        uint32_t token = kInvalid;
        if (firstChunk) {
            token = entry.selectorIndex;
        } else if (entry.selectorIndex < kTopK) {
            check(oldHistory != nullptr, "missing old history during remap");
            token = (*oldHistory)[entry.selectorIndex].token;
        } else {
            const uint32_t compactIndex = entry.selectorIndex - kTopK;
            check(candidateOffsets != nullptr, "missing candidate offset map");
            check(compactIndex < candidateOffsets->size(),
                  "selector returned a compact index outside the offset map");
            const uint32_t offset = (*candidateOffsets)[compactIndex];
            check(offset < currentActual, "offset map points into tail padding");
            token = chunkStart + offset;
        }
        check(token != kInvalid, "selector selected synthetic zero padding");
        history.push_back({entry.score, token});
    }

    check(history.size() == kTopK, "remap did not produce K history entries");
    return history;
}

std::vector<uint32_t> idsOf(const std::vector<Item>& history) {
    std::vector<uint32_t> ids;
    ids.reserve(history.size());
    for (const auto& item : history) ids.push_back(item.token);
    return ids;
}

std::vector<SelectEntry> makeOriginalSelectorInput(
    const std::vector<Item>& history,
    const std::vector<uint16_t>& scores,
    uint32_t chunkStart,
    uint32_t actual,
    uint32_t aligned,
    bool firstChunk) {
    std::vector<SelectEntry> input;
    input.reserve((firstChunk ? 0 : kTopK) + aligned);

    if (!firstChunk) {
        for (uint32_t i = 0; i < kTopK; ++i) {
            input.push_back({history[i].score, i});
        }
    }
    for (uint32_t i = 0; i < actual; ++i) {
        const uint32_t selectorIndex = firstChunk ? i : kTopK + i;
        input.push_back({scores[chunkStart + i], selectorIndex});
    }
    for (uint32_t i = actual; i < aligned; ++i) {
        const uint32_t selectorIndex = firstChunk ? kInvalid : kInvalid;
        input.push_back({0, selectorIndex});
    }
    return input;
}

RunResult runOriginal(const std::vector<uint16_t>& scores) {
    RunResult result;
    const uint32_t length = static_cast<uint32_t>(scores.size());

    if (length <= kTopK) {
        result.ids.resize(kTopK, kInvalid);
        for (uint32_t i = 0; i < length; ++i) result.ids[i] = i;
        return result;
    }

    std::vector<Item> history;
    const uint32_t chunks = (length + kChunk - 1) / kChunk;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t start = chunk * kChunk;
        const uint32_t actual = std::min(kChunk, length - start);
        const uint32_t aligned = alignUp(actual, kAlignment);
        const bool first = chunk == 0;

        ChunkStats stats;
        stats.chunk = chunk;
        stats.actual = actual;
        stats.aligned = aligned;

        if (!first) {
            const uint16_t cutoff = cutoffOf(history);
            uint16_t maxScore = 0;
            for (uint32_t i = 0; i < actual; ++i) {
                maxScore = std::max(maxScore, scores[start + i]);
            }
            // Match the existing fast skip exactly: strict less-than.
            if (maxScore < cutoff) {
                stats.skipped = true;
                result.skippedChunks++;
                result.chunks.push_back(stats);
                result.historyAfterChunk.push_back(idsOf(history));
                continue;
            }
        }

        auto input = makeOriginalSelectorInput(history, scores, start,
                                               actual, aligned, first);
        result.fullSelectorElements += input.size();
        auto selected = stableGtEqTopK(std::move(input));

        if (first) {
            history = makeHistory(selected, nullptr, nullptr, start,
                                  actual, true);
        } else {
            std::vector<uint32_t> identityOffsets(actual);
            std::iota(identityOffsets.begin(), identityOffsets.end(), 0U);
            history = makeHistory(selected, &history, &identityOffsets,
                                  start, actual, false);
        }

        result.chunks.push_back(stats);
        result.historyAfterChunk.push_back(idsOf(history));
    }

    result.ids = idsOf(history);
    return result;
}

RunResult runPrefilter(const std::vector<uint16_t>& scores,
                       uint32_t fallbackCandidateLimit = kInvalid) {
    RunResult result;
    const uint32_t length = static_cast<uint32_t>(scores.size());

    if (length <= kTopK) {
        result.ids.resize(kTopK, kInvalid);
        for (uint32_t i = 0; i < length; ++i) result.ids[i] = i;
        return result;
    }

    std::vector<Item> history;
    const uint32_t chunks = (length + kChunk - 1) / kChunk;
    for (uint32_t chunk = 0; chunk < chunks; ++chunk) {
        const uint32_t start = chunk * kChunk;
        const uint32_t actual = std::min(kChunk, length - start);
        const uint32_t aligned = alignUp(actual, kAlignment);
        const bool first = chunk == 0;

        ChunkStats stats;
        stats.chunk = chunk;
        stats.actual = actual;
        stats.aligned = aligned;

        if (first) {
            auto input = makeOriginalSelectorInput(history, scores, start,
                                                   actual, aligned, true);
            result.fullSelectorElements += input.size();
            result.prefilterSelectorElements += input.size();
            auto selected = stableGtEqTopK(std::move(input));
            history = makeHistory(selected, nullptr, nullptr, start,
                                  actual, true);
        } else {
            const uint16_t cutoff = cutoffOf(history);
            std::vector<uint32_t> candidateOffsets;
            candidateOffsets.reserve(actual);
            for (uint32_t i = 0; i < actual; ++i) {
                if (scores[start + i] > cutoff) candidateOffsets.push_back(i);
            }
            stats.candidateCount = static_cast<uint32_t>(candidateOffsets.size());
            result.candidates += candidateOffsets.size();

            if (candidateOffsets.empty()) {
                // Strict > is intentional. Current <= cutoff cannot displace
                // the K retained history entries; equal values are ordered
                // after history by the original GT/EQ scan contract.
                stats.skipped = true;
                result.skippedChunks++;
            } else if (candidateOffsets.size() > fallbackCandidateLimit) {
                // Keep the original full-block selector as the safe fallback.
                stats.fallback = true;
                stats.candidateAligned = aligned;
                result.fallbackChunks++;
                auto input = makeOriginalSelectorInput(history, scores, start,
                                                       actual, aligned, false);
                result.fullSelectorElements += input.size();
                result.prefilterSelectorElements += input.size();
                std::vector<uint32_t> identityOffsets(actual);
                std::iota(identityOffsets.begin(), identityOffsets.end(), 0U);
                auto selected = stableGtEqTopK(std::move(input));
                history = makeHistory(selected, &history, &identityOffsets,
                                      start, actual, false);
            } else {
                stats.candidateAligned = alignUp(stats.candidateCount, kAlignment);
                result.compactedChunks++;

                std::vector<SelectEntry> input;
                input.reserve(kTopK + stats.candidateAligned);
                for (uint32_t i = 0; i < kTopK; ++i) {
                    input.push_back({history[i].score, i});
                }
                for (uint32_t compactIndex = 0;
                     compactIndex < candidateOffsets.size(); ++compactIndex) {
                    const uint32_t offset = candidateOffsets[compactIndex];
                    input.push_back({scores[start + offset],
                                     kTopK + compactIndex});
                }
                for (uint32_t i = stats.candidateCount;
                     i < stats.candidateAligned; ++i) {
                    input.push_back({0, kInvalid});
                }

                result.prefilterSelectorElements += input.size();
                auto selected = stableGtEqTopK(std::move(input));
                history = makeHistory(selected, &history, &candidateOffsets,
                                      start, actual, false);
            }
        }

        result.chunks.push_back(stats);
        result.historyAfterChunk.push_back(idsOf(history));
    }

    result.ids = idsOf(history);
    return result;
}

enum class Pattern {
    FullRange,
    TwoValues,
    SixteenValues,
    ByteValues,
    ConstantZero,
    ConstantMax,
    Ascending,
    Descending,
    ClusteredCutoff,
};

const char* patternName(Pattern pattern) {
    switch (pattern) {
        case Pattern::FullRange: return "full16";
        case Pattern::TwoValues: return "two-values";
        case Pattern::SixteenValues: return "sixteen-values";
        case Pattern::ByteValues: return "byte-values";
        case Pattern::ConstantZero: return "constant-zero";
        case Pattern::ConstantMax: return "constant-max";
        case Pattern::Ascending: return "ascending";
        case Pattern::Descending: return "descending";
        case Pattern::ClusteredCutoff: return "clustered-cutoff";
    }
    return "unknown";
}

std::vector<uint16_t> generateScores(uint32_t length, Pattern pattern,
                                    uint32_t seed) {
    std::vector<uint16_t> scores(length);
    std::mt19937 rng(seed);
    std::uniform_int_distribution<uint32_t> full(0, 65535);
    std::uniform_int_distribution<uint32_t> two(0, 1);
    std::uniform_int_distribution<uint32_t> sixteen(0, 15);
    std::uniform_int_distribution<uint32_t> byte(0, 255);

    for (uint32_t i = 0; i < length; ++i) {
        switch (pattern) {
            case Pattern::FullRange:
                scores[i] = static_cast<uint16_t>(full(rng));
                break;
            case Pattern::TwoValues:
                scores[i] = static_cast<uint16_t>(two(rng) ? 65535 : 0);
                break;
            case Pattern::SixteenValues:
                scores[i] = static_cast<uint16_t>(sixteen(rng));
                break;
            case Pattern::ByteValues:
                scores[i] = static_cast<uint16_t>(byte(rng));
                break;
            case Pattern::ConstantZero:
                scores[i] = 0;
                break;
            case Pattern::ConstantMax:
                scores[i] = 65535;
                break;
            case Pattern::Ascending:
                scores[i] = static_cast<uint16_t>(i & 0xffffU);
                break;
            case Pattern::Descending:
                scores[i] = static_cast<uint16_t>(65535U - (i & 0xffffU));
                break;
            case Pattern::ClusteredCutoff: {
                const uint32_t selector = rng() % 100;
                if (selector < 82) scores[i] = 32000;
                else if (selector < 94) scores[i] = 32001;
                else if (selector < 99) scores[i] = 31999;
                else scores[i] = 65535;
                break;
            }
        }
    }
    return scores;
}

void compareRuns(const std::vector<uint16_t>& scores,
                 const std::string& label,
                 uint32_t fallbackLimit = kInvalid) {
    const auto baseline = runOriginal(scores);
    const auto filtered = runPrefilter(scores, fallbackLimit);
    check(baseline.ids == filtered.ids, label + ": final token IDs differ");
    check(baseline.historyAfterChunk == filtered.historyAfterChunk,
          label + ": intermediate history IDs differ");
    check(baseline.chunks.size() == filtered.chunks.size(),
          label + ": chunk count differs");

    for (size_t i = 0; i < filtered.chunks.size(); ++i) {
        const auto& c = filtered.chunks[i];
        check(c.candidateCount <= c.actual,
              label + ": candidate count exceeds actual block size");
        check(c.candidateAligned >= c.candidateCount,
              label + ": aligned candidate count is too small");
        if (c.skipped) check(c.candidateCount == 0,
                             label + ": non-empty candidate block was skipped");
        if (c.fallback) check(c.candidateCount != 0,
                              label + ": fallback used without candidates");
    }
}

void testBoundaryLengths() {
    const std::array<uint32_t, 18> lengths = {
        0, 1, 127, 128, 2047, 2048, 2049, 2176, 2303,
        16383, 16384, 16385, 16512, 32767, 32768, 32769,
        131072, 131073
    };
    uint32_t cases = 0;
    for (uint32_t length : lengths) {
        for (Pattern pattern : {Pattern::FullRange, Pattern::ConstantZero,
                                 Pattern::ConstantMax, Pattern::SixteenValues}) {
            auto scores = generateScores(length, pattern,
                                         0xC0FFEEU + length + cases);
            compareRuns(scores, std::string("boundary/") +
                        std::to_string(length) + "/" + patternName(pattern));
            ++cases;
        }
    }
    std::cout << "PASS boundary_lengths cases=" << cases << '\n';
}

void testTieAndOrdering() {
    const std::array<Pattern, 6> patterns = {
        Pattern::TwoValues, Pattern::SixteenValues, Pattern::ByteValues,
        Pattern::ConstantZero, Pattern::ConstantMax, Pattern::ClusteredCutoff
    };
    uint32_t cases = 0;
    for (Pattern pattern : patterns) {
        for (uint32_t length : {16385U, 32769U, 65537U, 131071U, 262145U}) {
            auto scores = generateScores(length, pattern,
                                         0xA11CEU + length + cases);
            compareRuns(scores, std::string("tie/") + patternName(pattern) +
                        "/" + std::to_string(length));
            ++cases;
        }
    }
    std::cout << "PASS tie_ordering cases=" << cases << '\n';
}

void testRandomVariableLengths() {
    std::mt19937 rng(0x5EED2026U);
    uint64_t cases = 0;
    for (uint32_t i = 0; i < 160; ++i) {
        const uint32_t length = 2049 + (rng() % (262144 - 2048));
        const Pattern pattern = static_cast<Pattern>(rng() % 9);
        auto scores = generateScores(length, pattern, rng());
        compareRuns(scores, std::string("random/") + std::to_string(i) +
                    "/" + std::to_string(length) + "/" + patternName(pattern));
        ++cases;
    }
    std::cout << "PASS random_variable_lengths cases=" << cases << '\n';
}

void testExactCutoffBoundary() {
    const uint32_t length = 3 * kChunk + 37;
    std::vector<uint16_t> scores(length, 0);

    // Seed a history with 1000 values above the cutoff and exactly 1048 at
    // the cutoff. The next block contains both strict-greater candidates and
    // many values exactly equal to the old cutoff. Those equal values must
    // remain behind the retained history under the GT -> EQ ordering.
    for (uint32_t i = 0; i < 1000; ++i) scores[i] = 50000;
    for (uint32_t i = 1000; i < kTopK; ++i) scores[i] = 40000;

    const uint32_t second = kChunk;
    for (uint32_t i = 0; i < 100; ++i) scores[second + i] = 60000;
    for (uint32_t i = 100; i < 600; ++i) scores[second + i] = 40000;
    for (uint32_t i = 600; i < kChunk; ++i) scores[second + i] = 39999;

    const uint32_t third = 2 * kChunk;
    for (uint32_t i = 0; i < 1500; ++i) scores[third + i] = 45000;
    for (uint32_t i = 1500; i < 2500; ++i) scores[third + i] = 40000;
    for (uint32_t i = 2500; i < kChunk; ++i) scores[third + i] = 39999;

    const uint32_t tail = 3 * kChunk;
    for (uint32_t i = 0; i < 37; ++i) scores[tail + i] = 40000;

    compareRuns(scores, "exact_cutoff_boundary");
    const auto filtered = runPrefilter(scores);
    check(filtered.chunks.size() == 4, "exact cutoff case chunk count changed");
    check(filtered.chunks[1].candidateCount == 100,
          "strict-greater candidate count at the first tie boundary changed");
    std::cout << "PASS exact_cutoff_boundary chunks=4 second_block_candidates=100\n";
}

void testLongVariableLengths() {
    const std::array<uint32_t, 3> lengths = {262145, 524289, 1048576};
    const std::array<Pattern, 5> patterns = {
        Pattern::FullRange, Pattern::SixteenValues, Pattern::ConstantZero,
        Pattern::Ascending, Pattern::Descending
    };
    uint32_t cases = 0;
    for (uint32_t length : lengths) {
        for (Pattern pattern : patterns) {
            auto scores = generateScores(length, pattern,
                                         0x10A6U + length + cases);
            compareRuns(scores, std::string("long/") +
                        std::to_string(length) + "/" + patternName(pattern));
            ++cases;
        }
    }
    std::cout << "PASS long_variable_lengths cases=" << cases << '\n';
}

void testMixedQueryLengths() {
    // One batch with four independent Q lengths, including partial tail blocks.
    const std::array<uint32_t, 4> lengths = {2176, 16385, 65537, 131073};
    const std::array<Pattern, 4> patterns = {
        Pattern::FullRange, Pattern::ConstantMax,
        Pattern::ClusteredCutoff, Pattern::SixteenValues
    };
    for (uint32_t q = 0; q < lengths.size(); ++q) {
        auto scores = generateScores(lengths[q], patterns[q], 0xBADC0DEU + q);
        compareRuns(scores, std::string("mixed-query/Q") + std::to_string(q + 1));
    }
    std::cout << "PASS mixed_query_lengths Q1=2176 Q2=16385 Q3=65537 Q4=131073\n";
}

void testFallbackEquivalence() {
    auto scores = generateScores(131073, Pattern::FullRange, 0xFA11BACCU);
    for (uint32_t limit : {0U, 1U, 256U, 2048U, 8192U, kInvalid}) {
        compareRuns(scores, std::string("fallback/") + std::to_string(limit), limit);
    }
    std::cout << "PASS fallback_equivalence limits=6\n";
}

void reportRepresentativeReduction() {
    const std::array<std::pair<Pattern, uint32_t>, 5> cases = {{
        {Pattern::FullRange, 131072},
        {Pattern::SixteenValues, 131072},
        {Pattern::ConstantZero, 131072},
        {Pattern::Descending, 131072},
        {Pattern::Ascending, 131072},
    }};

    std::cout << "\nCANDIDATE_VOLUME_MODEL (elements, not cycles)\n";
    std::cout << "pattern, length, chunks, candidates, skipped, compacted, fallback, "
                 "full_selector_elements, prefilter_selector_elements, reduction_pct\n";
    for (const auto& entry : cases) {
        auto scores = generateScores(entry.second, entry.first, 0x13579BDFU);
        const auto base = runOriginal(scores);
        const auto filtered = runPrefilter(scores);
        check(base.ids == filtered.ids, "volume model changed final IDs");
        const double reduction = base.fullSelectorElements == 0 ? 0.0 :
            100.0 * (1.0 - static_cast<double>(filtered.prefilterSelectorElements) /
                             static_cast<double>(base.fullSelectorElements));
        std::cout << patternName(entry.first) << ',' << entry.second << ','
                  << filtered.chunks.size() << ',' << filtered.candidates << ','
                  << filtered.skippedChunks << ',' << filtered.compactedChunks << ','
                  << filtered.fallbackChunks << ',' << base.fullSelectorElements << ','
                  << filtered.prefilterSelectorElements << ','
                  << std::fixed << std::setprecision(2) << reduction << '\n';
    }
}

} // namespace

int main() {
    try {
        testBoundaryLengths();
        testTieAndOrdering();
        testRandomVariableLengths();
        testExactCutoffBoundary();
        testLongVariableLengths();
        testMixedQueryLengths();
        testFallbackEquivalence();
        reportRepresentativeReduction();
        std::cout << "\nLIFETCHV2_CUTOFF_PREFILTER_ORACLE_PASS "
                     "boundary=72 tie=30 random=160 exact_cutoff=1 long=15 mixed_q=4 fallback=6\n";
        std::cout << "NOTE: CPU exact-index model only; no NPU latency claim.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "LIFETCHV2_CUTOFF_PREFILTER_ORACLE_FAIL: "
                  << e.what() << '\n';
        return 1;
    }
}
