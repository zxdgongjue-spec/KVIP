#include <stdint.h>

// Model the global namespace declarations already loaded by score.cpp before
// it enters its anonymous implementation namespace.
namespace lifetchv2 {
struct ScoreBindings {};
struct ScoreTopK {};
}

// post_group.h is included from inside score.cpp's anonymous namespace.
// Keep this include placement to catch accidental namespace shadowing.
namespace {
#include "urma/queue_ledger.h"

void CheckGlobalLifetchV2NamespaceRemainsVisible() {
    lifetchv2::ScoreBindings bindings{};
    lifetchv2::ScoreTopK topk{};
    lifetchv2_queue_detail::QueueLedgerCursor cursor{};
    static_assert(lifetchv2_queue_detail::kQueueRequestWindow == 2);
    cursor.Init(0);
    (void)bindings;
    (void)topk;
    (void)cursor;
}
}  // namespace

int main() {
    CheckGlobalLifetchV2NamespaceRemainsVisible();
    return 0;
}
