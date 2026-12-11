# SPDX-License-Identifier: Apache-2.0
"""Service C8 attention for the synthetic LIFetchV2 comparison."""

import ctypes
import struct

from workloads import BLOCK, QUERIES, TOKEN_BYTES, TOPK


class C8Attention:
    def __init__(self, torch, torch_npu, config, device):
        batch, resident = config.batch, config.resident
        heads, head_dim = config.sfa_heads, 576
        generator = torch.Generator().manual_seed(config.seed)
        self.query = ((torch.rand((batch * QUERIES, heads, head_dim), generator=generator)
                       - 0.5) * 0.4).to(device=device, dtype=torch.bfloat16)
        self.block_table = torch.arange(batch * (resident // BLOCK), dtype=torch.int32,
                                        device=device).reshape(batch, -1)
        self.query_ends = torch.arange(1, batch + 1, dtype=torch.int32, device=device) * QUERIES
        self.visible_lengths = torch.full((batch,), config.history, dtype=torch.int32, device=device)
        self.scale = head_dim ** -0.5
        self.fp8 = torch.float8_e4m3fn
        self.run = torch_npu.npu_kv_quant_sparse_flash_attention

    def __call__(self, output, slots):
        kv = output.reshape(-1, BLOCK, 1, TOKEN_BYTES).view(self.fp8)
        result = self.run(
            query=self.query, key=kv, value=kv,
            sparse_indices=slots.reshape(-1, 1, TOPK),
            scale_value=self.scale, sparse_block_size=1,
            block_table=self.block_table, actual_seq_lengths_query=self.query_ends,
            actual_seq_lengths_kv=self.visible_lengths, layout_query="TND",
            layout_kv="PA_BSND", sparse_mode=3, attention_mode=2,
            quant_scale_repo_mode=1, tile_size=128, key_quant_mode=2,
            value_quant_mode=2, rope_head_dim=64,
        )
        return result[0] if isinstance(result, (tuple, list)) else result


def glm53_attention(torch, attention, library):
    """Launch the vendored PR 77 kernel on the current NPU stream."""
    launch = ctypes.CDLL(str(library.resolve())).glm53_serial_sfa_launch
    launch.argtypes = [ctypes.c_uint32] + [ctypes.c_void_p] * 12
    launch.restype = ctypes.c_uint32

    total_q, heads, dim = attention.query.shape
    device = attention.query.device
    batch, pages = attention.block_table.shape
    resident = pages * BLOCK
    visible_lengths = torch.full_like(attention.visible_lengths, resident)
    out = torch.empty((total_q, heads, 512), dtype=attention.query.dtype, device=device)
    sink = torch.zeros((heads,), dtype=torch.float32, device=device)
    # Match PR 77's host tiling and workspace contract for C8, page size 128
    # and disabled LSE. Keep all storage alive for graph replay.
    tiling_bytes = struct.pack(
        "<7I2f9I", heads * dim, dim, BLOCK * TOKEN_BYTES, BLOCK, resident,
        TOPK, TOPK, attention.scale, 6.0 / attention.scale,
        total_q, batch, (TOPK + 63) // 64, (1 << 32) // BLOCK, BLOCK.bit_length() - 1,
        1, 1, 1, 0,
    )
    tiling = torch.tensor(list(tiling_bytes), dtype=torch.uint8, device=device)
    workspace = torch.empty(16 * 1024 * 1024 + total_q * TOPK * 4,
                            dtype=torch.uint8, device=device)

    def call(output, slots):
        indices = slots.reshape(-1, TOPK)
        topk_length = (indices >= 0).sum(dim=-1, dtype=torch.int32)
        status = launch(
            min(total_q, 32), torch.npu.current_stream().npu_stream,
            attention.query.data_ptr(), output.data_ptr(), indices.data_ptr(),
            attention.block_table.data_ptr(), topk_length.data_ptr(), visible_lengths.data_ptr(),
            attention.query_ends.data_ptr(), out.data_ptr(), sink.data_ptr(),
            workspace.data_ptr(), tiling.data_ptr(),
        )
        if status:
            raise RuntimeError(f"GLM53 serial SFA launch failed: ACL status {status}")
        return out

    return call
