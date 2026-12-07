#!/usr/bin/env python3
"""Source contract for the single-pass Prefetch address/slot validation experiment."""

from pathlib import Path
import sys


def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def main() -> int:
    root = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else Path(__file__).resolve().parents[4]
    runtime_path = root / "csrc/operators/lifetchv2/op_kernel/prefetch_runtime.h"
    post_path = root / "csrc/operators/lifetchv2/op_kernel/post_group.h"
    contract_path = root / "csrc/operators/lifetchv2/include/prefetch_contract.h"
    bench_path = root / "tests/operators/lifetch/support/v2_bench.py"

    runtime = runtime_path.read_text()
    post = post_path.read_text()
    contract = contract_path.read_text()
    bench = bench_path.read_text()

    require("enum class PrefetchSlotReserveResult" in runtime,
            "typed reservation result is missing")
    reserve_start = runtime.index("enum class PrefetchSlotReserveResult")
    reserve_end = runtime.index("__aicore__ inline void MarkPrefetchGroupRecords", reserve_start)
    reserve = runtime[reserve_start:reserve_end]

    require("PrefetchLoadU64(addresses, token)" in reserve,
            "remote address validation is not in ReservePrefetchSlots")
    require("address < remoteBase || address - remoteBase > maxRemoteOffset" in reserve,
            "remote address range predicate changed")
    require("const bool slotRangeValid" in reserve,
            "slot range precondition is missing")
    require("uint64_t validationStartCycle" in reserve and
            "slotBase, stageBegin, trace);" in post,
            "fused validation timer does not share the R5 aggregate start")
    require("if (!slotRangeValid) continue;" in reserve,
            "invalid slot range must not dereference the LRU array")
    require("if (token >= history)" in reserve,
            "token bound must be checked before token-indexed reads")

    validation_end = reserve.index("if (!reservationValid) return PrefetchSlotReserveResult::InsufficientSlots;")
    first_pending_write = reserve.index("PrefetchStoreU32(pendingSlots, token, physical);")
    require(validation_end < first_pending_write,
            "reservation writes occur before all validation succeeds")
    require(reserve.index("return PrefetchSlotReserveResult::InvalidAddress;") < validation_end,
            "invalid address must retain error precedence")
    require("uint32_t addressValidationTicks" not in reserve,
            "old separate address-validation timing parameter remains")

    call_start = post.index("const auto reserveResult = ReservePrefetchSlots")
    call_end = post.index("stageBegin = trace ? GetSystemCycle() : 0;", call_start)
    call = post[call_start:call_end]
    require("addresses, remoteBase, maxRemoteOffset" in call,
            "address inputs are not passed to the fused validator")
    require("PrefetchSlotReserveResult::InvalidAddress" in call and
            "LiduStatus::InvalidTransportAddress" in call,
            "invalid-address status mapping is missing")
    require("LiduStatus::InsufficientSlots" in call,
            "slot-reservation failure mapping is missing")
    require("auto candidateIds" not in post,
            "separate candidate-address scan remains")

    require("static_assert(sizeof(PrefetchSlotRecord) == 64)" in contract,
            "PrefetchSlotRecord ABI size changed")
    require("static_assert(sizeof(PrefetchBindingsExt) == 128)" in contract,
            "PrefetchBindingsExt ABI size changed")
    require("address_slot_validation_ticks=reservation_trace[0]" in bench,
            "fused validation timing is not exported")
    require("address_validation_ticks=reservation_trace[0]" not in bench and
            "slot_validation_ticks=reservation_trace[1]" not in bench,
            "obsolete split timing fields remain")

    print("PREFETCH_RESERVE_FUSION_SOURCE_CONTRACT_PASS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
