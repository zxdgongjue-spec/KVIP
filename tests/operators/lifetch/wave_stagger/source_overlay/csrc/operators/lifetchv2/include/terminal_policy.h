#pragma once

#include <stdint.h>

#if defined(__CCE_AICORE__)
#define LIFETCH_V2_TERMINAL_DEVICE __aicore__
#else
#define LIFETCH_V2_TERMINAL_DEVICE
#endif

namespace lifetchv2 {

constexpr uint32_t kTerminalEarlyCq = 1;
constexpr uint32_t kTerminalPacketShift = 16;
constexpr uint32_t kTerminalSenderCount = 4;

LIFETCH_V2_TERMINAL_DEVICE inline bool ValidTerminalTrial(uint32_t mode) {
    const uint32_t cap = mode >> kTerminalPacketShift;
    return mode && (mode & 0xffffU) == (mode & kTerminalEarlyCq) &&
        (cap == 0 || cap == 1024 || cap == 2048);
}

struct TerminalPacket {
    uint32_t begin;
    uint32_t count;
    uint32_t sender;
};

// The dense list remains row-wide. All senders traverse this same partition,
// using their private SQ only for packets assigned to their lane.
struct TerminalPacketIterator {
    uint32_t total;
    uint32_t cap;
    uint32_t offset = 0;
    uint32_t packets = 0;

    LIFETCH_V2_TERMINAL_DEVICE bool HasNext() const {
        return offset < total;
    }

    LIFETCH_V2_TERMINAL_DEVICE TerminalPacket Next() {
        uint32_t count = cap;
        while (count > total - offset) count >>= 1;
        const TerminalPacket packet{offset, count, packets % kTerminalSenderCount};
        offset += count;
        ++packets;
        return packet;
    }
};

LIFETCH_V2_TERMINAL_DEVICE inline uint64_t TerminalTraceWord(
    uint32_t aiv, uint32_t sent, uint32_t largestPacket, uint32_t packets) {
    return (uint64_t{packets} << 48) | (uint64_t{largestPacket} << 32) |
        (uint64_t{sent} << 16) | (uint64_t{aiv} + 1);
}

}  // namespace lifetchv2

#undef LIFETCH_V2_TERMINAL_DEVICE
