# Static contract for C6B-2 NextGen Prefetch -> Generic Resolver completion.
from pathlib import Path
import re
import sys

def require(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)

root = Path(sys.argv[1]).resolve()
base = root / "csrc/operators/lightning_indexer_with_fetch"
abi = (base / "include/nextgen_prefetch_abi.h").read_text()
api = (base / "include/api.h").read_text()
host = (base / "op_host/nextgen_launch.cpp").read_text()
streaming = (base / "op_kernel/streaming.cpp").read_text()
service = (base / "op_kernel/nextgen_prefetch_service.cpp").read_text()
fetch_worker = (base / "op_kernel/staged_fetch_worker.h").read_text()

pipeline_at = host.index("kvip_nextgen_prefetch_pipeline_launch(")
pipeline_body = host[pipeline_at:]
bridge_at = streaming.index("PublishNextgenPrefetchCompletion")
bridge_end = streaming.index("__aicore__ inline void FinalizeStreaming", bridge_at)
bridge_body = streaming[bridge_at:bridge_end]

checks = {
    "ABI exposes a terminal Completed phase":
        "kPrefetchPhaseCompleted = 4" in abi,
    "ABI exposes the shared NoWork transport flag":
        "kPrefetchTransportFlagNoWork = 1U << 3" in abi,
    "ABI exposes descriptor/state/queue completion errors":
        all(x in abi for x in (
            "kPrefetchCompletionErrorDescriptor",
            "kPrefetchCompletionErrorState",
            "kPrefetchCompletionErrorQueue",
        )),
    "Public API exposes the production pipeline":
        "kvip_nextgen_prefetch_pipeline_launch(" in api,
    "Public API retains the low-level Service diagnostic launch":
        "kvip_nextgen_prefetch_service_launch(" in api,
    "Host pipeline enqueues Finalize/Candidate before Service before Resolver":
        pipeline_body.index("kvip_nextgen_finalize_and_build_prefetch_candidates(")
        < pipeline_body.index("kvip_nextgen_prefetch_service_launch(")
        < pipeline_body.index("aclrtlaunch_v9_streaming_resolve_update_nextgen("),
    "Resolver includes the shared Prefetch ABI":
        '#include "nextgen_prefetch_abi.h"' in streaming,
    "Resolver publishes NextGen completion after the unique CQ drain":
        streaming.index("CompletePrefetch(ctx,b,true")
        < streaming.index("PublishNextgenPrefetchCompletion(a,b,nextgen_prefetch_args)"),
    "NextGen Resolver entrypoint shares the common resolver body":
        "v9_streaming_resolve_update_nextgen(" in streaming
        and "RunStreamingResolveUpdate(arg, nextgen_prefetch_args);" in streaming
        and "RunStreamingResolveUpdate(arg, nullptr);" in streaming,
    "Completion bridge validates submitted WQE delta":
        "sq_end != state->transport.sq_head_end" in bridge_body
        and "state->submitted_wqes" in bridge_body,
    "Completion bridge validates exactly one submitted CQ batch":
        "cq_end - state->transport.cq_consumer_begin" in bridge_body
        and "state->submitted_batches" in bridge_body,
    "Completion bridge publishes completed batch count only after CQ drain":
        "state->completed_batches = state->submitted_batches;" in bridge_body
        and "state->phase = nextgen::kPrefetchPhaseCompleted;" in bridge_body,
    "Completion bridge has a no-work terminal path":
        "if (no_work)" in bridge_body
        and "state->phase = nextgen::kPrefetchPhaseCompleted;" in bridge_body,
    "Completion bridge propagates failed Service state":
        "phase == nextgen::kPrefetchPhaseFailed" in bridge_body
        and "row->error |= error" in bridge_body,
    "Completion bridge does not become a second CQ consumer":
        "DrainQueue(" not in bridge_body
        and "CompletePrefetch(" not in bridge_body
        and "auto result=DrainQueue(entity,queue,row->pending);" in fetch_worker,
    "Service leaves Row.pending mutation to BatchBuild":
        re.search(r"\brow->pending\s*=", service) is None
        and "rotating::SubmitBatchedJobs" in service,
}
for name, passed in checks.items():
    require(passed, name)
    print(f"PASS {name}")
print("NEXTGEN_PREFETCH_COMPLETION_CONTRACT_PASS")
