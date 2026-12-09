# SPDX-License-Identifier: Apache-2.0
"""Mark a synchronized diagnostic replay for external MSProf."""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected V2 harness source near {old!r}")
    return source.replace(old, new, 1)


def marked_replay(stream, submit, marker):
    import torch_npu

    stream.synchronize()
    mark = torch_npu.npu.mstx.range_start(marker, stream)
    if not mark:
        raise RuntimeError(f"Could not mark {marker}")
    try:
        submit(stream)
        stream.synchronize()
    finally:
        torch_npu.npu.mstx.range_end(mark)
