#include <stddef.h>
#include <stdint.h>

#include "prefetch_contract.h"
#include "score_bindings.h"
#include "urma_abi.h"

static_assert(sizeof(lifetchv2::ScoreBindings) == 224,
              "Legacy ScoreBindings ABI must remain 224 bytes");
static_assert(offsetof(lifetchv2::ScoreBindings, tokenBytes) == 208,
              "Legacy ScoreBindings scalar tail moved");
static_assert(sizeof(lifetchv2::UrmaQueueState) == 64,
              "KVAF queue-state ABI changed");
static_assert(offsetof(lifetchv2::UrmaQueueState, sq_producer_index) == 8,
              "SQ producer index offset changed");
static_assert(offsetof(lifetchv2::UrmaQueueState, cq_consumer_index) == 16,
              "CQ consumer index offset changed");
static_assert(offsetof(lifetchv2::UrmaQueueState, poisoned) == 40,
              "Queue poison offset changed");
static_assert(sizeof(lifetchv2::UrmaEntity) == 192,
              "KVAF entity ABI changed");
static_assert(offsetof(lifetchv2::UrmaEntity, sq_va) == 56,
              "SQ VA offset changed");
static_assert(offsetof(lifetchv2::UrmaEntity, cq_va) == 104,
              "CQ VA offset changed");

int main() {
    return 0;
}
