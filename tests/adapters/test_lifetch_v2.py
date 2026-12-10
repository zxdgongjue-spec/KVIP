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
        from unittest.mock import Mock, patch

        import torch

        launch = Mock(return_value=0)
        bindings, owner_state, gather = (torch.empty(n, dtype=torch.int64) for n in (32, 8, 6))
        query = torch.empty((5, 32, 128), dtype=torch.float8_e4m3fn)
        weights = torch.empty((5, 160), dtype=torch.bfloat16)[:, 128:]
        scale = torch.empty((5, 32), dtype=torch.float32)
        pages = torch.empty((3, 8), dtype=torch.int32)[:, :4]
        sources = torch.tensor([2, 0, 1, 0], dtype=torch.int32)
        selector = SimpleNamespace(
            torch=torch, bindings=bindings, owner_state=owner_state, plan=SimpleNamespace(binding=gather, progress=torch.empty(5, dtype=torch.int32)),
            group=0, enqueue_owner_fetch=Mock(),
            workspace=SimpleNamespace(launch=launch, device="npu:0"),
            gather_bounds=bindings,
            inputs=SimpleNamespace(batch=2, index_heads=32, row_sources=sources),
            tail_bounds=torch.empty((2, 4), dtype=torch.int32)[:, 2:],
            keys=query, scales=scale,
            history=4096, aics=32, lanes=8,
        )
        with patch.object(torch, "npu", SimpleNamespace(current_stream=lambda _: SimpleNamespace(npu_stream=91)),
                          create=True):
            binding.V2Selector.select_decode(selector, query, weights, SimpleNamespace(block_table=pages), scale)
        selector.enqueue_owner_fetch.assert_called_once_with(0, selector.plan)
        assert selector.plan.progress[3:].tolist() == [0, 0]
        launch.assert_called_once_with(91, bindings.data_ptr(), gather.data_ptr(), owner_state.data_ptr(),
                                       query.data_ptr(), weights.data_ptr(), scale.data_ptr(), pages.data_ptr(),
                                       sources.data_ptr(), 160, 8, 4, 2, 4, 4096, 32, 8, bindings.data_ptr(), 0)

    def test_follower_descriptor_binding_uses_distinct_columns(self):
        from types import SimpleNamespace

        import torch

        policy = SimpleNamespace(group_count=8, qcap=16, pool=SimpleNamespace(device="cpu"))
        plan = binding.FollowerPlan(torch, policy, 4, 2)
        self.assertEqual(plan.binding.tolist(), [
            plan.indices.data_ptr(), plan.offsets.data_ptr(), plan.destinations.data_ptr(),
            plan.count.data_ptr(), 16384 | (8 << 32), 4 | (16 << 32),
        ])


    def test_paged_selector_binds_existing_graph_row_tables(self):
        from types import SimpleNamespace as NS

        import torch

        page_table = torch.tensor([[4, 0], [3, 1]], dtype=torch.int32)
        entries = torch.tensor([-1, 1], dtype=torch.int32)
        forward = torch.full((3, 256), -1, dtype=torch.int16)
        inverse = torch.full((3, 256), -1, dtype=torch.int32)
        addresses = torch.zeros((3, 2, 2), dtype=torch.int64)
        metadata = torch.zeros((2,), dtype=torch.int32)
        scratch = torch.zeros((8,), dtype=torch.int32)
        policy = NS(
            resident_threshold=32768, resident_tables=page_table, inputs={"entries": entries},
            fused_history=256,
            fused_index_caches=((torch.empty((2, 128, 1, 128), dtype=torch.float8_e4m3fn),
                                 torch.empty((2, 128, 1, 1), dtype=torch.float32)),),
            pool=NS(device="cpu", max_requests=3, names=("target",), views={"target": NS(token_to_slot=forward, slot_to_token=inverse)}),
            group_count=2, qcap=2, group_sizes=(1,), get_output_lanes=(0,),
            enqueue_v2_owner_fetch=None, plan_members={0: (0,)}, plan_rows={0: 0}, map_groups={0: 0},
            slot_capacity=256, history_capacity=128, fused_setup=NS(aics=16),
            abc_descriptors=torch.zeros((1, 2, 4), dtype=torch.int32),
            spare_slots=torch.zeros((1, 2, 128), dtype=torch.int32),
            fused_candidate_bitmap=torch.zeros((1, 2, 4), dtype=torch.int32),
            addresses=addresses, writer=NS(packed_members={0: (0, 1, 2, 3)}), fused_outputs=torch.zeros((1, 2, 8, 2048), dtype=torch.int32),
            fused_errors=torch.zeros((1, 2), dtype=torch.int32),
            destinations=torch.zeros((1, 8, 2048), dtype=torch.int32),
            hbm=NS(widths=(1,), offsets=(0,), strides=(1,)),
        )
        inputs = NS(batch=2, row_owners=metadata, model_output_rows=scratch,
                    query_lengths=metadata, key_lengths=metadata, query_ends=scratch)
        workspace = NS(lanes=8, device="cpu", scores=scratch, ready=scratch, pending=scratch,
                       tokens=scratch, destinations=scratch, status=scratch, misses=scratch, post_state=scratch)
        selector = binding.V2Selector(
            torch, policy, workspace, inputs, 0, NS(batch_get_token_bytes=656), scratch
        )
        state = selector.owner_state.tolist()
        self.assertEqual(state[1], addresses.stride(0) | (3 << 30) | (256 << 32))
        self.assertEqual(state[8:], [page_table.data_ptr(), entries.data_ptr(), page_table.stride(0), 2624])

    def test_paged_selector_schedules_offload_before_resident_in_original_output_order(self):
        from types import SimpleNamespace as NS

        import torch

        inputs = binding.QueryInputs(torch, 4, torch.device("cpu"), index_heads=32, model_layout=True, pin_memory=False)
        selector = NS(inputs=inputs, paged_target=True, owner_count=5)
        resident = NS(decode=True, resident=True, owner=3, begin=0, stop=2)
        prefill = NS(decode=False, begin=2, stop=9)
        offload = NS(decode=True, resident=False, owner=1, begin=9, stop=12)
        binding.V2Selector.prepare(selector, (resident, prefill, offload))
        self.assertEqual(inputs.row_owners.tolist(), [1, 3, 2, 4])
        self.assertEqual(inputs.query_lengths.tolist(), [3, 2, 0, 0])
        self.assertEqual(inputs.row_sources.tolist(), [9, 0, 0, 0, 2 | (2 << 16), 1 << 16, 0, 0])
        self.assertEqual(inputs.model_output_rows[:6].tolist(), [2, 3, 4, 5, 0, 1])
        inputs.bind_positions(torch.arange(12, dtype=torch.int64))
        self.assertEqual(inputs.key_lengths.tolist(), [12, 2, 0, 0])


    def test_fetch_workspace_binds_direct_resources(self):
        import torch

        output = torch.empty(8)
        workspace = binding.FetchWorkspace(torch, 2, 4, "cpu")
        for jettys in (1, 2):
            context = dict(worker_count=4, jettys_per_core=jettys, device_channel_entity=4096, device_queue_state=8192)
            for depth in range(1, 9):
                bound = workspace.bind(torch, context, output, 1280, pipeline_depth=depth)
                self.assertEqual(bound.tolist()[-5:], [
                    4096, 8192, output.data_ptr(), jettys | (1280 << 32), 4096 | (depth << 32)
                ])
            self.assertEqual(workspace.completion.shape, (4, 32))
            self.assertEqual(workspace.fifo.shape, (2, 32))
        with self.assertRaises(ValueError):
            workspace.bind(torch, dict(context, worker_count=3), output, 1280)
        with self.assertRaises(ValueError):
            workspace.bind(torch, context, output, 31, pipeline_depth=8)
        paced = workspace.bind(torch, context, output, 1280, pipeline_depth=4, submit_gap_ticks=1000)
        self.assertEqual(paced[-1].item(), 4096 | (4 << 32) | (1000 << 40))
        with self.assertRaises(ValueError):
            workspace.bind(torch, context, output, 1280, submit_gap_ticks=-1)
