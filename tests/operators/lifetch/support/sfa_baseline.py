# SPDX-License-Identifier: Apache-2.0
"""Service C8 attention for the synthetic LIFetchV2 comparison."""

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


def glm53_attention(torch, attention):
    """Use the PR 77 extension with the same query and packed KV as native C8."""
    try:
        import vllm_ascend.vllm_ascend_C  # noqa: F401
        run = torch.ops._C_ascend.npu_glm53_hybrid_sparse_mla
    except (ImportError, AttributeError) as error:
        raise RuntimeError("--serial-sfa glm53 requires the vLLM-Ascend PR 77 NPU extension") from error

    resident = attention.block_table.shape[1] * BLOCK
    visible_lengths = torch.full_like(attention.visible_lengths, resident)

    def call(output, slots):
        indices = slots.reshape(-1, TOPK)
        result = run(
            query=attention.query,
            key=output.reshape(-1, BLOCK, 1, TOKEN_BYTES).view(attention.fp8),
            sparse_indices=indices,
            block_table=attention.block_table,
            scale_value=attention.scale,
            topk_length=(indices >= 0).sum(dim=-1, dtype=torch.int32),
            seqused_kv=visible_lengths,
            actual_seq_lengths_query=attention.query_ends,
            page_block_size=BLOCK,
            s_kv_max=resident,
            num_topk_blocks_max=(TOPK + 63) // 64,
            return_softmax_lse=False,
        )
        return result[0] if isinstance(result, (tuple, list)) else result

    return call
