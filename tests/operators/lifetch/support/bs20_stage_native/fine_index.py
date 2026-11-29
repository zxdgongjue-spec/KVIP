# SPDX-License-Identifier: Apache-2.0
"""Keep the row's native Index operations and dependencies while servicing private SQs."""

def instrument_index(index_function):
    declaration = "void Index(GM_ADDR binding,uint32_t b,uint32_t q,RowState& saved)"
    functional = "uint32_t indexError=0;"
    fence = "SetFlag<HardEvent::V_S>(EVENT_ID0);WaitFlag<HardEvent::V_S>(EVENT_ID0);"
    if index_function.count(declaration) != 1 or index_function.count(functional) != 1:
        raise ValueError("Unexpected Index stage signature or work boundary")
    begin, body = index_function.split(functional)
    # One initial update, one of the two alias-safe planners, then retirement
    # of the snapshot. Skip the optional diagnostic assignment-copy kernel.
    if body.count(fence) != 3:
        raise ValueError("Unexpected vector/Index completion dependencies in timed source")
    begin = begin.replace(declaration, "void IndexFine(GM_ADDR binding,uint32_t b,uint32_t q,"
                                         "RowState& saved,FineProgress& progress)")
    return begin + functional + body.replace(fence, "SetFlag<HardEvent::V_S>(EVENT_ID0);"
                                             "progress.Advance();WaitFlag<HardEvent::V_S>(EVENT_ID0);")


def change_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected one native two-worker Index anchor: {old}")
    return source.replace(old, new)


def two_worker_support(base, index_function):
    """Specialize the native swap and ordered-alias planner for one half of a four-AIV team."""
    helpers = (base / "helpers.h").read_text()
    swap = helpers[helpers.index("template<bool Restore=false>"):helpers.index("__simt_callee__ inline void SwapColdMetadata")]
    swap = change_once(swap, "void SwapColdIndexRows(", "void SwapOnTwoWorkers(")
    swap = change_once(swap, "(value&255U)==4U", "(value&255U)==2U")

    native = (base / "row_kernel.h").read_text()
    update = native[native.index("__simt_vf__ __aicore__ LAUNCH_BOUND(THREADS) inline void UpdateIndex("):
                    native.index("template<bool LargeBatch>\n__aicore__ inline void RunTerminalRow")]
    update = change_once(update, "void UpdateIndex(", "void UpdateOnTwoWorkers(")
    update = change_once(update, "SwapColdIndexRows<false>", "SwapOnTwoWorkers<false>")
    # A virtual worker retires the two original Q partitions it represents.
    update = change_once(update, "RetirePriorJournal(ctx,history,q,priorJournalCount,b);",
                         "RetirePriorJournal(ctx,history,q,priorJournalCount,b);\n"
                         " RetirePriorJournal(ctx,history,q+2,priorJournalCount,b);")
    update = change_once(update, "asc_stcg(progress+threadIdx.x,0U);",
                         "asc_stcg(progress+threadIdx.x,0U);asc_stcg(header+64+threadIdx.x,0U);"
                         "asc_stcg(progress+64+threadIdx.x,0U);")

    planner = (base / "overlap_update.h").read_text()
    planner = planner[planner.index("template<bool Large=false>"):]
    planner = change_once(planner, "void ApplyParallelIndex(", "void ApplyOnTwoWorkers(")
    planner = change_once(planner, "begin=moves*q/4,end=moves*(q+1)/4", "begin=moves*q/2,end=moves*(q+1)/2")
    if planner.count("==generation*4") != 2:
        raise ValueError("Missing a native alias snapshot barrier")
    planner = planner.replace("==generation*4", "==generation*2")
    planner = change_once(planner, "((moves+3)/4)", "((moves+1)/2)")

    idx = instrument_index(index_function)
    signature = "void IndexFine(GM_ADDR binding,uint32_t b,uint32_t q,RowState& saved,FineProgress& progress)"
    idx = change_once(idx, signature, "void IndexHalf(GM_ADDR binding,uint32_t b,uint32_t q,uint32_t physicalQ,"
                      "RowState& saved,FineProgress& progress)")
    idx = change_once(idx, "QueryTraceOffset(b,q)", "QueryTraceOffset(b,physicalQ)")
    idx = change_once(idx, "first=total*q/4,last=total*(q+1)/4", "first=total*q/2,last=total*(q+1)/2")
    # Two workers split at most 2 * total moves. Even with no shared source
    # and destination, each worker saves at most total rows in its private UB.
    idx = change_once(idx, "if(total>kSmallIndexChanges)", """
  constexpr uint32_t localCapacity =
      (kParallelIndexWords - 128U - 2U * kParallelSet) / (4U + kIndexRowWords);
  static_assert(localCapacity >= kSmallIndexChanges / 2, "paired Index UB capacity");
  if(total>localCapacity)""")
    if idx.count("VF_CALL<UpdateIndex>") != 2 or idx.count("VF_CALL<ApplyParallelIndex<") != 2:
        raise ValueError("Native Index update/alias planner unexpectedly changed")
    idx = idx.replace("VF_CALL<UpdateIndex>", "VF_CALL<UpdateOnTwoWorkers>")
    idx = idx.replace("VF_CALL<ApplyParallelIndex<", "VF_CALL<ApplyOnTwoWorkers<")
    return "\n".join((swap, update, planner, idx))
