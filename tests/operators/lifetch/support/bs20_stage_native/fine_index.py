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
