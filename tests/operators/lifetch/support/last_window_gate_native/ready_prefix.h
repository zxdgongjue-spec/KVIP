// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <stdint.h>

#ifndef READY_PREFIX_INLINE
#define READY_PREFIX_INLINE inline
#endif
namespace ready_prefix {
enum Status : uint32_t { Ok = 1, Invalid = 2, ErrorCqe = 3 };
struct Prefix {
    uint32_t status, ready, probes, words[4];
};

// A stale slot may contain an old error. Interpret status only after its
// generation matches. Stop at the first hole; never jump or poll it twice.
template<class Access>
READY_PREFIX_INLINE Prefix Scan(Access& cq, uint64_t cursor, uint32_t pending, uint32_t depth) {
    Prefix p{Ok, 0, 0, {}};
    if (pending > 4 || depth < 2 || pending >= depth || cursor > UINT64_MAX - pending) {
        p.status = Invalid;
        return p;
    }
    for (uint32_t i=0; i<pending; ++i) {
        const uint64_t seq = cursor+i;
        const uint32_t word = cq.Read(uint32_t(seq % depth));
        p.words[p.probes++] = word;
        if (((word >> 2) & 1U) == ((seq / depth) & 1U)) break;
        if (word >> 16) {
            p.status = ErrorCqe;
            break;
        }
        ++p.ready;
    }
    return p;
}
}
