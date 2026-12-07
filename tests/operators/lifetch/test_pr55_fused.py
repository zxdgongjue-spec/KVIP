# SPDX-License-Identifier: Apache-2.0
import struct
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent / "support"))
from pr55_fused import check_state, destination_templates, stage_durations
from v2_bench import BINDING_WORDS, POST_TRACE_WORD, score_binding_words


def test_score_binding_has_mainline_layout_and_dense_defaults():
    def pointer(value):
        return SimpleNamespace(data_ptr=lambda: value)

    score = [pointer(i) for i in range(1, 12)]
    work = [pointer(i) for i in range(13, 24)]
    args = score, pointer(12), work, pointer(25), pointer(26), 24576, 24576, 8192
    dense = score_binding_words(*args)
    assert len(dense) == BINDING_WORDS == 32
    assert dense[:POST_TRACE_WORD] == list(range(1, 24))
    assert dense[POST_TRACE_WORD:] == [0, 25, 26, 656 | (24576 << 32), 24576 | (8192 << 32), 0, 0, 0, 1]
    service = score_binding_words(*args, pointer(29), pointer(30), pointer(31), 4)
    assert service == dense[:28] + [29, 30, 31, 4]


def test_packed_output_strides_cross_4gib_without_modifying_tokens_or_other_jettys():
    template = bytearray(range(128)) * 4
    base = 0x125400000000
    for lane in range(4):
        struct.pack_into("<Q", template, 128 * lane + 56, base + lane * 1024)
    size = 32 * 24576 * 656
    for call in range(10):
        shifted = destination_templates(template, call, size, 10 * size)
        for lane in range(4):
            begin = 128 * lane
            start = begin + 56
            assert struct.unpack_from("<Q", shifted, start)[0] == base + lane * 1024 + call * size
            assert shifted[begin:start] == template[begin:start]
            assert shifted[start + 8:begin + 128] == template[start + 8:begin + 128]
    with pytest.raises(ValueError, match="exceeds"):
        destination_templates(template, 10, size, 10 * size)


def test_overlap_charged_once_at_final_score_ready():
    trace = np.zeros((2, 4, 16), dtype=np.int64)
    for row, times in zip(trace, [(10, 50, 53, 83), (45, 65, 75, 110)]):
        row[:, 7], row[:, 8], row[:, 1], row[:, 6] = times
    report = stage_durations(trace, 2.)
    assert report["LI_mean_us"] == 27.5
    assert report["tail_mean_us"] == 22.5
    assert report["service_span_us"] == 28.5
    assert report["service_span_before_all_scores_ready_us"] == 6.
    assert report["diagnostic_span_us"] == 50.


def test_per_call_kv_and_index_do_not_allow_stale_destination():
    torch = pytest.importorskip("torch")
    ids = torch.tensor([[[1, 2], [1, 2], [1, 2], [1, 2]]])
    captured = SimpleNamespace(validate_topk=lambda x: np.testing.assert_array_equal(x, ids.numpy()))
    start_map = torch.tensor([[-1, 0, -1]], dtype=torch.int32)
    start_inverse = torch.tensor([[1, -1]], dtype=torch.int32)
    kv = torch.tensor([[[11, 22], [33, 44], [55, 66]]], dtype=torch.uint8)
    state = SimpleNamespace(status=torch.tensor([[0]]), misses=torch.tensor([[1]]), selected=ids,
                            slots=torch.stack([ids[0] - 1]), mapping=torch.tensor([[-1, 0, 1]]),
                            inverse=torch.tensor([[1, 2]]), output=kv[:, 1:].clone())
    assert check_state(state, torch, captured, kv, start_map, start_inverse) == [1]
    state.output[0, 1, 0] ^= 1
    with pytest.raises(AssertionError, match="incorrect KV bytes"):
        check_state(state, torch, captured, kv, start_map, start_inverse)
