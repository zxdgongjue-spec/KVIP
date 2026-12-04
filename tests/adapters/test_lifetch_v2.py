# SPDX-License-Identifier: Apache-2.0
"""Check V2 request-state routing without an NPU."""

import unittest

from kvip.adapters.vllm import lifetch_v2 as binding


class GraphRowOwnersTest(unittest.TestCase):
    def test_graph_padding_never_aliases_an_active_request(self):
        self.assertEqual(binding.graph_row_owners([4, 2], 4, 6), (4, 2, 1, 3))
        self.assertEqual(binding.graph_row_owners([], 4, 6), (1, 2, 3, 4))
        self.assertEqual(binding.graph_row_owners([2, 4], 4, 6), (2, 4, 1, 3))

    def test_invalid_owners(self):
        for owners in ([2, 2], [0], [6], [1, 2, 3, 4, 5]):
            with self.subTest(owners=owners), self.assertRaises(ValueError):
                binding.graph_row_owners(owners, 4, 6)


class StateBindingTest(unittest.TestCase):
    def test_service_passes_original_model_inputs_and_strides(self):
        from types import SimpleNamespace
        from unittest.mock import Mock

        import torch

        launch = Mock(return_value=0)
        bindings, owner_state, gather = (torch.empty(n, dtype=torch.int64) for n in (32, 8, 6))
        query = torch.empty((5, 32, 128), dtype=torch.float8_e4m3fn)
        weights = torch.empty((5, 160), dtype=torch.bfloat16)[:, 128:]
        scale = torch.empty((5, 32), dtype=torch.float32)
        pages = torch.empty((3, 8), dtype=torch.int32)[:, :4]
        sources = torch.tensor([2, 0, 1, 0], dtype=torch.int32)
        selector = SimpleNamespace(
            torch=torch, bindings=bindings, owner_state=owner_state, plan=SimpleNamespace(binding=gather),
            workspace=SimpleNamespace(launch=launch),
            inputs=SimpleNamespace(batch=2, index_heads=32, row_sources=sources),
            tail_bounds=torch.empty((2, 4), dtype=torch.int32)[:, 2:],
            keys=query, scales=scale,
            lease=SimpleNamespace(check_stream=lambda: SimpleNamespace(npu_stream=91)),
            history=4096, aics=32, lanes=8,
        )
        binding.V2Selector.select_decode(selector, query, weights, SimpleNamespace(block_table=pages), scale)
        launch.assert_called_once_with(91, bindings.data_ptr(), gather.data_ptr(), owner_state.data_ptr(),
                                       query.data_ptr(), weights.data_ptr(), scale.data_ptr(), pages.data_ptr(),
                                       sources.data_ptr(), 160, 8, 4, 2, 4, 4096, 32, 8)

    def test_follower_descriptor_binding_uses_distinct_columns(self):
        from types import SimpleNamespace

        import torch

        policy = SimpleNamespace(group_count=8, qcap=16, pool=SimpleNamespace(device="cpu"))
        plan = binding.FollowerPlan(torch, policy, 4, 2)
        self.assertEqual(plan.binding.tolist(), [
            plan.indices.data_ptr(), plan.offsets.data_ptr(), plan.destinations.data_ptr(),
            plan.count.data_ptr(), 16384 | (8 << 32), 4 | (16 << 32),
        ])
