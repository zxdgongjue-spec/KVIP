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

## Device-side fusion

Use the standard LIFetch command with `--operator li_fetchv2_sfa` to build
and test the fused kernel. This experiment accepts synthetic Q4, dense
request-local C8 KV and URMA. Score cores switch to SFA after their last LI
shard. Post core groups join SFA when their last Post request finishes.
Flattened Qs are assigned round-robin across the score and Post groups. Post
publishes each request's range in the striped Fetch FIFO. Each Fetch lane
publishes its completed descriptor prefix after consuming successful CQEs
for all jettys in that group. SFA waits for the row publication and the
relevant lane prefixes before reading slots.

```bash
source scripts/env.sh
python -u tests/operators/lifetch/test_lifetch.py diagnose \
  --operator li_fetchv2_sfa --transport urma --input synthetic \
  --device 7 --kvaf-server 127.0.0.1:29887 \
  --batches 28 --sfa-heads 64 --history 131072 --resident 16384 --miss-percent 20 --level 3
```

The first run builds the fused library on demand from the configured KVAF
and CANN build inputs. Replace `diagnose` with `bench` and omit `--level 3`
for the measured fusion comparison. Diagnostics show the measured wait
and attention writeback of both vectors in each score core group in
`v2_core_timeline.html`. The fused result is also checked against native
SFA on the same output slots and KV.

`--sfa-heads` sets the number of query heads per device for all three
comparison paths. The default is 64 (GLM-5.3 with TP=1). Use 8 to
reproduce the original benchmark shape.

For the serial baseline, `--serial-sfa glm53` selects the GLM-5.3 Hybrid
Sparse MLA kernel from vLLM-DSA PR 77 (source commit `490ed16e9`). The
`glm53/` directory keeps the original device implementation and POD
tiling, with a KVIP AscendC entry and launch bridge. KVIP builds the
bridge on demand under `build/lifetch`. This mode needs a CANN toolchain
with the Ascend SIMD C API and 64 query heads per device. The default
`--serial-sfa native` uses torch_npu's C8 operator.

`--fused-sfa-backend glm53` enables the GLM53 kernel inside the fused
operator for 64 heads per Q. It uses the same static LI/Post Q assignment
as the native fused backend. At each Q boundary the cube and both vectors
use one readiness decision. If the next row is still waiting for KV,
the vectors drain the current Q and the cube issues its final PV before
waiting for the next Q's first tile.
