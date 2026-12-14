// SPDX-License-Identifier: Apache-2.0
#include "post_fifo_plan.h"
#include "score_bindings.h"
#include <algorithm>
#include <cassert>

int main() {
    // Include all hits, non-divisible slices and the maximum Q4 x TopK row.
    for (uint32_t n = 0; n <= lifetchv2::kFetchRequestsPerRow; ++n) {
        assert(post_fifo::Direct(false, n, n));
        assert(post_fifo::Direct(false, n, n + 1));
        assert(!post_fifo::Direct(true, n, n + 1));
        if (n) assert(!post_fifo::Direct(false, n, n - 1));
        uint32_t next = 0, least = UINT32_MAX, most = 0;
        for (uint32_t q = 0; q < 4; ++q) {
            // Start from the original address-check slice used before the vote.
            uint32_t first = n * q / 4;
            uint32_t count = n * (q + 1) / 4 - first;
            post_fifo::InstallSlice(q, n, first, count);
            assert(first == next && count <= n - first);
            if (!q) assert(count == 0);
            else {
                least = std::min(least, count);
                most = std::max(most, count);
            }
            next += count;
        }
        assert(next == n && most - least <= 1);
    }
}
