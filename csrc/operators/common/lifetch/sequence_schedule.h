#pragma once
#if defined(__CCE_AICORE__)
#define LIFETCH_SCHEDULE_DEVICE __aicore__
#else
#define LIFETCH_SCHEDULE_DEVICE
#endif
LIFETCH_SCHEDULE_DEVICE inline uint32_t SequenceSegments(const RuntimeShape& s) {
#ifdef LIFETCH_HOT_FIRST_WINDOWS
    return s.rounds > 1 ? s.rounds - 1 : 0;
#else
    return s.rounds > 1 ? s.rounds - 1 : 1;
#endif
}
// Each shard owns half of the resident range and half of every cold window.
// Align halves to two tiles so neither shard loads its sibling's Key page.
LIFETCH_SCHEDULE_DEVICE inline bool UseSequenceSplit(const RuntimeShape& s) {
    const uint32_t segments = SequenceSegments(s);
    if (!segments || s.history <= s.resident) return false;
    uint32_t halfPages=(s.history-s.resident)/256;
    uint32_t blocks=(halfPages+1)/2;
    uint32_t halfBlocks=(blocks+segments-1)/segments;
    // Both shards must have a final tile to drain their persistent pipelines.
    return halfBlocks*(2*segments-1)<halfPages && s.splitQ && s.indexHeads == 32 && s.resident % 512 == 0 &&
        s.history > s.resident && (s.history - s.resident) % 256 == 0 &&
        (s.history - s.resident) >= 512 * segments;
}

LIFETCH_SCHEDULE_DEVICE inline uint32_t SequenceHalfWindow(const RuntimeShape& s) {
    // Keep all shard starts tile-aligned; the last shard is clipped to history.
    const uint32_t blocks = (s.history - s.resident + 511) / 512;
    const uint32_t segments = SequenceSegments(s);
    return segments ? ((blocks + segments - 1) / segments) * 256 : 0;
}

LIFETCH_SCHEDULE_DEVICE inline uint32_t SequenceWindowEnd(uint32_t history,uint32_t resident,uint32_t half,uint32_t epoch) {
    uint32_t end=resident+2*half*epoch;
    return end<history?end:history;
}

// A single scorer keeps the same Hot-first triggers as the monolithic LI.
LIFETCH_SCHEDULE_DEVICE inline uint32_t SingleShardColdEnd(const RuntimeShape& s, uint32_t epoch) {
    const uint32_t history = s.history / 128;
    const uint32_t resident = s.resident / 128;
    if (s.rounds <= 1 || epoch >= s.rounds - 1) return history;
    return resident + (history - resident) * epoch / (s.rounds - 1);
}

// Cut the concatenated, length-sorted rows at cumulative targets. Align
// inside a row so a cut never introduces padding or splits a scoring tile.
LIFETCH_SCHEDULE_DEVICE inline uint32_t ScoreBoundary(uint32_t total, uint32_t cores, uint32_t cut,
    uint32_t rowStart, uint32_t rowTiles) {
    constexpr uint32_t alignment = 16;  // 2K tokens / 128 tokens per tile.
    const uint32_t target = total * cut / cores;
    if (target <= rowStart) return 0;
    if (target >= rowStart + rowTiles) return rowTiles;
    const uint32_t snapped = (target - rowStart + alignment / 2) / alignment * alignment;
    return snapped < rowTiles ? snapped : rowTiles;
}

struct SequenceSlice { uint32_t shard, end; };

// Hot predicates belong to the shared prefix; cold halves alternate in S2.
LIFETCH_SCHEDULE_DEVICE inline SequenceSlice SequenceSliceAt(uint32_t token, uint32_t resident, uint32_t half) {
    if (token < resident) return {0, resident};
    uint32_t index = (token - resident) / half;
    return {index % 2, resident + (index + 1) * half};
}
#undef LIFETCH_SCHEDULE_DEVICE
