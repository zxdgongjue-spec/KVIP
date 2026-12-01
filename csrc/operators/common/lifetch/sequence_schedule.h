#pragma once
#if defined(__CCE_AICORE__)
#define LIFETCH_SCHEDULE_DEVICE __aicore__
#else
#define LIFETCH_SCHEDULE_DEVICE
#endif
LIFETCH_SCHEDULE_DEVICE inline bool HotFirstSequenceWindows(const RuntimeShape& s) {
#ifdef LIFETCH_HOT_FIRST_WINDOWS
    return true;
#else
    return s.batch == 16 && s.rounds > 1;
#endif
}
LIFETCH_SCHEDULE_DEVICE inline uint32_t SequenceSegments(const RuntimeShape& s) {
    if (HotFirstSequenceWindows(s)) return s.rounds > 1 ? s.rounds - 1 : 0;
    return s.rounds + 1;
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

struct SequenceSlice { uint32_t shard, end; };

// Hot predicates belong to the shared prefix; cold halves alternate in S2.
LIFETCH_SCHEDULE_DEVICE inline SequenceSlice SequenceSliceAt(uint32_t token, uint32_t resident, uint32_t half) {
    if (token < resident) return {0, resident};
    uint32_t index = (token - resident) / half;
    return {index % 2, resident + (index + 1) * half};
}
#ifndef LIFETCH_HOT_FIRST_WINDOWS
// Split the spare scan evenly before the first post and after the last post.
// All values are token counts. A pair of halves starts on a 512-token boundary.
struct ColdWindowSchedule {
    uint32_t firstHalf, middleHalf, middleTokens, tailHalf;

    LIFETCH_SCHEDULE_DEVICE uint32_t Offset(uint32_t span) const {
        return span ? 2 * firstHalf + (span - 1) * 2 * middleHalf : 0;
    }
    LIFETCH_SCHEDULE_DEVICE uint32_t Half(uint32_t span, uint32_t rounds) const {
        return !span ? firstHalf : (span == rounds ? tailHalf : middleHalf);
    }
    LIFETCH_SCHEDULE_DEVICE SequenceSlice SliceAt(uint32_t token, uint32_t resident) const {
        if (firstHalf == middleHalf && firstHalf == tailHalf)
            return SequenceSliceAt(token, resident, firstHalf);
        if (token < resident) return {0, resident};
        const uint32_t middle = resident + 2 * firstHalf;
        const uint32_t tail = middle + middleTokens;
        if (token < middle) return SequenceSliceAt(token, resident, firstHalf);
        if (token < tail) return SequenceSliceAt(token, middle, middleHalf);
        return SequenceSliceAt(token, tail, tailHalf);
    }
};

LIFETCH_SCHEDULE_DEVICE inline ColdWindowSchedule ColdWindows(const RuntimeShape& s, uint32_t groups) {
    const uint32_t cold = s.history - s.resident;
    if (!s.rounds) {
        const uint32_t half = ((cold + 511) / 512) * 256;
        return {half, half, 0, half};
    }

    const uint32_t gap = groups * s.coldWindowTokens;
    const uint32_t gaps = s.rounds - 1;
    // Explicit legacy window counts can exceed the spacing capacity.
    if (HotFirstSequenceWindows(s) || gap * gaps + 1024 > cold) {
        const uint32_t half = SequenceHalfWindow(s);
        return {half, half, 2 * half * gaps, half};
    }
    const uint32_t spare = cold - gap * gaps;
    const uint32_t first = (spare / 1024) * 512;
    const uint32_t tail = spare - first;
    return {first / 2, gap / 2, gap * gaps, ((tail + 511) / 512) * 256};
}

LIFETCH_SCHEDULE_DEVICE inline uint32_t ColdScoreGroups(const RuntimeShape& s) {
    const uint32_t fixedGroups = fixed_score_reassign::ColdGroups(s);
    return fixedGroups ? fixedGroups / s.batch : 2;
}

LIFETCH_SCHEDULE_DEVICE inline uint32_t ColdWindowEnd(const RuntimeShape& s, uint32_t epoch) {
    if (HotFirstSequenceWindows(s))
        return SequenceWindowEnd(s.history, s.resident, SequenceHalfWindow(s), epoch);
    return s.resident + ColdWindows(s, ColdScoreGroups(s)).Offset(epoch + 1);
}
#endif
#undef LIFETCH_SCHEDULE_DEVICE
