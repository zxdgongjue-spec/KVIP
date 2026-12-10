# LIFetchV2 + C8 SFA

The upstream directory contains CANN's quantized sparse flash attention
kernel, host tiling sources, and shared headers from
[ops-transformer v9.2.0](https://gitcode.com/cann/ops-transformer/tree/dff221330eecd2132233b1e73ed1072cd8925140/attention/kv_quant_sparse_flash_attention).
The source retains the original notices and CANN license.

On A5, arch35 uses AIC for the MLA matrix multiplications and AIV for
sparse KV reads, dequantization, softmax and output accumulation.
The kernel uses request-local sparse slot IDs with a request block table.
RoPE64 C8 packs 512 FP8 bytes, 128 BF16 RoPE bytes and 16 scale bytes per token.

This benchmark uses the installed CANN SFA via torch_npu. The imported
source is for device-side fusion and still needs CANN's operator build
environment and generated tiling headers when building from source.

```bash
source scripts/env.sh
python -u tests/operators/lifetch/test_li_fetchv2_sfa.py \
  --device 7 --kvaf-server 127.0.0.1:29887 \
  --batches 16,24,32 --history 131072 --resident 16384 \
  --miss-percent 5,20 --warmup 4 --iterations 20
```

The synthetic Q4 benchmark times two graphs with the same input.
The serial path runs native LI, LIDU, BatchGet and SFA. The fused column
runs LIFetchV2 followed by SFA. Both check the fetched KV and compare
attention output using each path's own request-relative slot IDs.
