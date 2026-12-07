#pragma once

#include <stddef.h>
#include <stdint.h>

namespace lifetchv2 {

// Device-side subset of the KVAF Direct URMA graph lease ABI.
// Keep offsets in sync with access_operator/algorithms/get/direct/urma_aiv.
constexpr uint32_t kQueueMagic = 0x4b564151U;  // KVAF "KVAQ"

struct UrmaQueueState {
  uint32_t magic;
  uint32_t initialized;
  uint64_t sq_producer_index;
  uint64_t cq_consumer_index;
  uint64_t completed_batch_count;
  uint64_t last_error;
  uint64_t poisoned;  // incomplete/failed submission; requires transport rebuild
  uint64_t reserved[2];
};

// Device view of one Direct-HCCP transport plus one acquired local HBM
// buffer.  The Host-DDR/Jetty fields are transport-scoped; each successful
// LocalBufferAcquire creates its own device-resident entity table with the
// local HBM address/token fields below filled for that caller-owned buffer.
struct UrmaEntity {
  uint32_t magic;
  uint32_t version;
  uint64_t remote_host_ddr_address;
  uint64_t remote_host_ddr_size;
  uint32_t remote_token_id;
  uint32_t remote_token_value;
  uint64_t local_hbm_address;
  uint64_t local_hbm_size;
  uint32_t local_token_id;
  uint32_t local_token_value;
  uint64_t sq_va;
  uint64_t sq_db_va;
  uint32_t jetty_id;
  uint32_t sq_depth;
  uint32_t tp_id;
  uint32_t wqe_size;
  uint8_t remote_eid[16];
  uint64_t cq_va;
  uint64_t cq_db_va;
  uint32_t jfc_id;
  uint32_t cq_depth;
  uint32_t cqe_size;
  uint32_t reserved0;
  uint64_t registered_base;  // URMA binding base; tables retain remote_host_ddr_address as
                             // canonical base
  uint64_t reserved[6];
};

static_assert(sizeof(UrmaQueueState) == 64);
static_assert(offsetof(UrmaQueueState, poisoned) == 40);
static_assert(sizeof(UrmaEntity) == 192);
static_assert(offsetof(UrmaEntity, sq_va) == 56);
static_assert(offsetof(UrmaEntity, cq_va) == 104);
static_assert(offsetof(UrmaEntity, registered_base) == 136);

}  // namespace lifetchv2
