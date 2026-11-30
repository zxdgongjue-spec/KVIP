# SPDX-License-Identifier: Apache-2.0
"""Use the native four-window admission limit; audit naturally capped, ordered GETs."""
from pathlib import Path

import numpy as np

from four_rank_controlled import evidence

ORIGINAL_ROW_BUDGET = 1024
CAPPED_ROW_BUDGET = 384
ROW_BUDGETS = (ORIGINAL_ROW_BUDGET, CAPPED_ROW_BUDGET)


def set_row_budget(states, budget):
    """Update the live rotating context before replay. Do not resize the GET workspace."""
    if type(budget) is not int or budget not in ROW_BUDGETS:
        raise ValueError(f"Unsupported four-window row budget: {budget!r}")
    fields = []
    for state in states:
        f, torch = state.forward, state.torch
        ctx = f._context
        if (state.batch != 32 or state.rotating.runtime_shape.rounds != 4 or
                not state.large_window_launch.matrix_li or ctx.numel() * ctx.element_size() < 352 or
                f.bindings.numel() != 16 or int(f.bindings.view(torch.int64)[14].item()) != ctx.data_ptr() or
                int(f.workspace.view(torch.int64)[0].item()) != ctx.data_ptr()):
            raise ValueError("Window budget requires the bound BS32 four-window context")
        # rotating::Context starts with 15 pointers, then uint32_t prefetchLimit and windowLimit.
        limits = ctx.view(torch.int32)[30:32]
        if limits.cpu().tolist() not in ([v, 256] for v in ROW_BUDGETS):
            raise ValueError("Unexpected rotating::Context prefetchLimit/windowLimit")
        fields.append(limits)
    for limits in fields:
        limits[0] = budget


def _replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Four-window budget guard source mismatch: {old[:64]!r}")
    return text.replace(old, new, 1)


def install_budget_guard(tree, copied):
    """Amend the test-only ordered guard in the isolated copy, keeping the production kernel intact."""
    header = Path(tree) / 'csrc/operators/lightning_indexer_with_fetch/op_kernel/prefetch.h'
    text = header.read_text()
    text = _replace(text, 'last && limit && cfg[40]>limit', 'last && limit && cfg[40]>limit && ctx->prefetchLimit!=384')
    marker = 'template<bool captureIo, bool predecessorChecked=false>'
    text = _replace(text, marker, """// Rebuild just the physically issued IDs after validating against the full union.
__simt_vf__ __aicore__ LAUNCH_BOUND(256)
inline void CoverCappedGetList(__ubuf__ uint32_t* bits,__ubuf__ uint32_t* jobs,uint32_t words,uint32_t count) {
    const uint32_t tid=threadIdx.x;
    for(uint32_t i=tid;i<words;i+=256) bits[i]=0;
    asc_syncthreads();
    for(uint32_t i=tid;i<count;i+=256) asc_atomic_or(bits+jobs[i]/32,1U<<(jobs[i]%32));
    asc_syncthreads();
}

""" + marker)
    begin = text.index('                if (!sparseWindow) {\n                    GlobalTensor<int32_t> admitted;')
    end = text.index('                GlobalTensor<uint32_t> jobs;', begin)
    publish = text[begin:end]
    text = _replace(text, publish, '')
    text = _replace(text, '                bool useFrozen = false;', '''                bool useFrozen = false;
                const bool truncated = ctx->prefetchLimit==384 && count<candidateCount && !sparseWindow;
                const bool cappedAtRowEnd = truncated && requests+count==ctx->prefetchLimit;''')
    text = _replace(text, 'count == expectedCount && count == candidateCount && !sparseWindow',
                    'count == expectedCount && (count == candidateCount || cappedAtRowEnd) && !sparseWindow')
    text = _replace(text, 'status[0] = useFrozen ? 1U : 2U;',
                    'status[0] = useFrozen ? (truncated ? 3U : 1U) : 2U;')
    anchor = '                if (useFrozen) {\n                    DataCopy(jobs,input,((count+7)/8)*8);'
    text = _replace(text, anchor, '''                if (truncated) {
                    // input and ids both sit beyond bits[0..windowWords); "observed" has
                    // already received the natural choice. Publish exactly what will be sent.
                    auto jobsToCover = useFrozen ? input : ids;
                    SetFlag<HardEvent::S_V>(EVENT_ID0);WaitFlag<HardEvent::S_V>(EVENT_ID0);
                    Simt::VF_CALL<CoverCappedGetList>(Simt::Dim3{256,1,1},
                        reinterpret_cast<__ubuf__ uint32_t*>(scratch.GetPhyAddr()),
                        reinterpret_cast<__ubuf__ uint32_t*>(jobsToCover.GetPhyAddr()),windowWords,count);
                }
''' + publish + anchor)
    header.write_text(text)
    # Isolated build identity includes every file beside the cold kernel CMakeLists.txt.
    (Path(copied) / 'window_flow_budget_guard.py').write_bytes(Path(__file__).read_bytes())


def budget_evidence(records, actual, counts, observed, status, budget):
    """Receipt 3 attests full-union eligibility for a naturally truncated window."""
    counts = np.asarray(counts)
    status = np.asarray(status)
    if (budget not in ROW_BUDGETS or counts.shape != status.shape or counts.ndim != 2 or counts.shape[1] != 4
            or np.any(counts < 0) or np.any(counts > 256) or np.any(counts.sum(axis=1) > budget)):
        raise ValueError("Measured window GET counts exceed the row or window budget")
    clipped = status == 3
    used = np.cumsum(counts, axis=1)
    if np.any(clipped & ((budget != CAPPED_ROW_BUDGET) | (counts == 0) | (used != budget))):
        raise ValueError("Truncated GET prefix receipt before exhausting the reduced row budget")
    result = evidence(records, actual, counts, observed, np.where(clipped, 1, status))
    changed = 0
    for row, window in zip(*np.where(clipped), strict=True):
        source = np.sort(records[f'r{row}_w{window}'][:, 0])
        natural = np.sort(observed[row, window, :counts[row, window]])
        changed += int(not np.array_equal(source, natural))
    result["clipped_windows"] = int(clipped.sum())
    result["clipped_natural_subset_changes"] = changed
    result["window_membership_mismatches"] -= changed
    result["ordered_prefetch_match"] = not any(result[k] for k in (
        "guard_failures", "window_membership_mismatches", "ordered_prefetch_mismatches"))
    result["ordered_match"] = result["ordered_prefetch_match"] and not result["ordered_tail_mismatches"]
    return result
