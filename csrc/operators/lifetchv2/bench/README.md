# LIFetchV2 URMA smoke test

Use the same built KVAF checkout and Python environment as the LIFetch URMA
bench. Run from the KVIP root. Set the CANN, KVAF and server paths to those
used by the device under test.

```bash
CANN_ROOT=/usr/local/Ascend/cann-9.2.0
KVAF_ROOT=/vllm-workspace/vllm-ascend/third_party/KVAF
source "$CANN_ROOT/set_env.sh"
export PYTHONPATH="$KVAF_ROOT/build-npu/python${PYTHONPATH:+:$PYTHONPATH}"
BUILD=/tmp/kvip-lifetchv2-npu
cmake -S csrc/operators/lifetchv2 -B "$BUILD" \
  -DCANN_ROOT="$CANN_ROOT" \
  -DSOC_VERSION=Ascend950PR_9599 -DRUN_MODE=npu
cmake --build "$BUILD" --target lifetchv2_bridge -j2
timeout 120s python csrc/operators/lifetchv2/bench/smoke.py \
  --library "$BUILD/liblifetchv2_bridge.so" --kvaf-root "$KVAF_ROOT" \
  --kvaf-server 127.0.0.1:28885 --device 4 \
  --batch 32 --batch-per-round 8 --history 256 --warmup 1 --iterations 3
```

This synthetic all-miss smoke test uses a 256-token sequence by default.
It checks the request's TopK bounds, miss deduplication, selected output slots,
fetched KV bytes and the committed map. BS32 with eight requests per round
uses eight Jettys and reserves 28 AICs for scoring. Device events measure
the launch, including the ready reset, through the final CQ drain.

Each lane reserves room for all of its WQEs until the terminal drain. The
current device code reports a capacity error if the lane would exhaust its SQ
or CQ. The smoke test stays below that limit. This command has been syntax
checked and the bridge built in Docker. Hardware execution is pending.

By default the console prints latency, the per-round table when traced, and
the correctness result. KVAF and CANN messages and per-row traces go to
`lifetchv2-{eager,graph}-PID.log`. Set `--native-log PATH` to choose the file.

For longer histories, append the following options to the smoke command to
seed resident hits from native LI and replay one graph.

```bash
--history 131072 --resident 16384 --miss-percent 5 --graph
```

The target miss percentage controls how many of native LI's unique tokens
are resident before the launch. The report prints observed unique misses
because equal-score cutoffs can select different IDs. Seeded payload slots
stay intact across iterations. Eager events exclude the map reset. Graph
events include the reset copies captured in the graph so every iteration
starts with the same resident membership. Both modes include the device
ready reset and the final CQ drain.

Append `--profile-dir /tmp/lifetchv2-profile --profile-iterations 3` to
a graph run to export a Chrome device timeline from additional warmed
replays. The console reports the device durations of the ready reset
and the fused kernel, plus the gap between them. Graph input copies
before the ready reset are outside that span. For kernel performance
without extra device timestamps, omit `--post-trace` in the profiler run.

Use `--topk-detail` to print the per-round breakdown of score loading
and prefix preparation, block selection, cross-block merge, and final
HBM writeback. This option enables post tracing and adds diagnostic
pipeline barriers. Use a separate run without this option for
production timing. Changing `--batch-per-round` also changes score
worker allocation and overlap, even when BS and the generated input
stay fixed.

Append `--post-trace` to report per-round score scheduling spans and per-row
TopK, LIDU, validation and URMA submission, output, and CQ times for the
final invocation. Score spans run from the first scoring AIV entering the
round to the last scoring AIV finishing its writes, before ready publication.
They show when the scoring group is scheduled relative to postprocessing. `ready_to_post`
starts after all score AIVs publish the round and stops at the row's final
doorbell. It is the sample for the TopK + LIDU + Fetch submission target.
`output_to_final_cq` can include subsequent rounds on the same AIV before
it drains the Jetty. The default unit is device ticks. Supply a calibrated
`--clock-mhz` for microseconds. Leave tracing off for uninstrumented timing.

The two-round all-hit simulator smoke validated the trace ordering with
no LIDU output errors. TopK records were 4,100 and 6,860 device ticks.
LIDU records were 8,252 and 8,122 ticks. This workload skips WQE submissions,
so these records do not cover the mixed-miss target.

To check every row of the final invocation against 50 µs, append
`--post-trace --clock-mhz "$CALIBRATED_CLOCK_MHZ" --post-limit-us 50`.
The threshold excludes output adaptation and CQ completion, which are
printed separately.

The standalone WQE packing probe matched all 64 words for four WQEs
crossing the ring boundary. It covered local and remote address carries,
owner flip, and the final completion bit. The host CQ check exercised
owner wrap, error CQE, timeout after a successful prefix, and capacity
rejection. These checks do not transfer remote KV bytes.

The V2 bridge builds against CANN using its own URMA device ABI subset
and does not require KVAF device headers. The benchmark still uses the
KVAF runtime for Jetty allocation, memory registration, DDR Put and the
output lease. The queue and entity field offsets were checked against
the KVAF Direct URMA ABI.

The 256-token, 102-unique-miss simulator probe found an overlap between
the SIMD VF argument stack and the UB row scratch. With the UB reservation
in CMake, a rerun checked the selected IDs, all output slots including
padding, all 102 WQE address pairs, and the committed maps with zero
errors. The probe used one simulated CQE and did not move remote data.
It measured 3,796 TopK ticks, 56,755 LIDU ticks, and 10,602 validation
and submission ticks, totaling 71,153 simulated ticks through the
doorbell. This short-history result does not cover the long-history
performance gate.

### Score tile cadence in the simulator

For the matched 4K-token, Q4 run, the 16,384 FP16 scores matched the
native LI output byte for byte. Both traces issued 32 MMADs of the same
shape. After dropping the first and last four MMADs, the remaining 23
intervals gave these results (lower is faster):

| Metric (simulator ticks) | Native LI | LIFetchV2 |
| --- | ---: | ---: |
| Mean interval | 571.91 | 517.26 |
| Median interval | 310.00 | 437.00 |
| Mean per tile over consecutive two-interval pairs | 586.18 | 529.05 |
| Median per tile over consecutive two-interval pairs | 581.50 | 555.50 |

Use `python csrc/operators/lifetchv2/bench/cadence.py NATIVE_TRACE V2_TRACE`
with the cube instruction dumps to reproduce this comparison. The
two-interval calculation averages over alternating MMAD gaps. These
measurements cover one 4K shard and do not measure multi-round throughput.

### 128K single-AIV postprocessing baseline

The 16K-chunk prototype used one AIV, four Qs with the same distinct
selected IDs, 230 unique misses and one mocked CQE. The first 1,818
entries in the LRU list were protected hits. The fixture also included
a repeated LRU entry. The simulator validated all 230 WQEs, the CQ
consumption, selected IDs and outputs, and the committed maps with zero
errors.

| Stage | Simulator ticks | Model µs at 200 ps/tick |
| --- | ---: | ---: |
| TopK and selected-ID publication | 173,305 | 34.66 |
| Hit classification and miss deduplication | 158,462 | 31.69 |
| LRU slot assignment | 89,209 | 17.84 |
| Address validation and WQE submission | 16,523 | 3.30 |
| Ready through submission | 437,499 | 87.50 |

The model time uses the AIC/scheduler period printed by this run.
The mocked CQ does not transfer remote KV. Keep model time and device
latency separate when comparing against the 50 µs target.

With the same input, increasing the TopK chunk from 16K to 32K and
publishing all four Qs in one copy reduced TopK and publication to
148,158 ticks (29.63 model µs). The original LIDU implementation took
158,746 ticks to classify and deduplicate, and 89,487 ticks to assign
slots. Validation and submission took 16,689 ticks. Total ready to
submission was 413,080 ticks (82.62 model µs). The correctness checks
passed with 230 WQEs and one mocked completion.

The 32K TopK path allocates 201,120 bytes of explicit post-AIV UB
buffers against the 223,232-byte reservation. The 81,152-byte TopK
scratch is reused for up to 65,536 one-byte hit tags after selection.
The 69,632-byte merge buffer then holds the miss bitmap (up to 65,536
bytes), followed by a 4,096-entry LRU tile (16,384 bytes) after the
bitmap is dead.

Replacing the hit-slot bitmap with byte tags reduced the same 128K
probe to 262,392 ticks (52.48 model µs). The stage counts were 148,158
for TopK and output publication, 34,316 for classification, 62,944 for
slot assignment, and 16,974 for validation and submission. All 230 WQEs,
the mocked CQE, output slots, and mapping checks passed. Reaching
50 model µs now requires saving another 12,392 ticks on this input.

In the BS32, eight-rows-per-round, 256-token all-hit control run, the
last score producer in each round finished at 8,681, 13,677, 19,895,
and 24,931 ticks. Post lane 0 took until 54,720 ticks to pass the
original round-one scalar check of all 56 producer flags. It passed
the round-two check at 114,173 ticks, 49,747 ticks after writing the
previous round's output. The parallel flag check has a separate
same-input simulation so its behavior can be compared independently.

The scalar-check device traces contain all four rounds on all eight
post AIVs. The ranges below are the first and last post AIV to pass
the readiness check. The host simulator reported a
`std::bad_function_call` after the device work completed, so these are
instruction-trace timings only.

| Round | Last score writer (ticks) | Post AIV start range (ticks) |
| --- | ---: | ---: |
| 1 | 8,681 | 54,115–54,720 |
| 2 | 13,677 | 112,684–114,173 |
| 3 | 19,895 | 169,057–171,160 |
| 4 | 24,931 | 225,751–229,188 |

Batching LRU loads into UB reduced the matched 128K probe to 231,568 ticks
(46.31 model µs). This is 3.69 model µs below the 50 µs target. The split
was 147,976 ticks for TopK/publication, 34,030 for classification, 34,111
for LRU selection, and 15,451 for validation/submission. All 230 WQEs, the
mocked CQE, output slots, and mapping checks passed. Integrated URMA
transfer and the device latency threshold remain separate hardware checks.

The parallel check reads flags into two warp masks. The scalar AIV
continues only when both masks are full. The first attempt used an
empty SIMT polling loop around a non-volatile load. The compiler
removed the wait, and the independent score and post traces detected
the early start even though the small fixture's output checks passed.

The corrected four-round run passed all 32,768 score checks, 224
ready-line checks, selected-ID and slot checks, and the per-lane
ordering checks on the 256-token all-hit fixture. Independent
instruction timestamps show all eight post lanes started after the
last scorer in every round:

| Round | Last score writer (ticks) | Post AIV start range (ticks) |
| --- | ---: | ---: |
| 1 | 8,594 | 12,834–13,917 |
| 2 | 13,646 | 27,663–29,696 |
| 3 | 19,988 | 40,617–43,169 |
| 4 | 25,100 | 54,175–57,022 |

Three first-round post lanes overlapped the next score round's
scheduling span. The later score rounds finished ahead of post on
this short fixture. Real URMA traffic and graph replay remain hardware
checks.

The same corrected four-round fixture also passed with 16 unique
misses per request. It verified eight Jettys with 64 posted WQEs and
four simulated completions each, all WQE source and destination
addresses, and the final token-to-slot and slot-to-token maps.
Independent instruction traces placed all eight post AIVs after the
last score writer in each of the four rounds.

A repeated-launch regression wrote all ones into the ready workspace
before the second launch. The simulator kept stale flags when using
`aclrtMemsetAsync`. The explicit AIV reset kernel runs on the same
stream before scoring. With it, both invocations completed with zero
errors, and the second invocation republished all four ready lines,
cleared unused flag words, and rewrote all 2,048 scores (BS2, two rounds).

The reset kernel guards the round index because the simulator launches
two vector subcores per configured block. A standalone four-round
guard test cleared all 7,168 intended words and left 50,176 trailing
canary words untouched. In the local model, CANN graph capture begin and
end returned success, but `aclmdlRIExecuteAsync` returned ACL 507000.
A graph containing only the reset kernel reproduced the same result.
Check graph execution with the hardware command above.

The guarded reset also passed the full launch entry point with BS32,
eight rows per round and 16 unique misses per row. The fixture started
with all 224 ready cache lines filled with ones. All trailing canaries
were preserved. The run completed with zero errors across 32,768
scores, 512 WQE addresses, 32 simulated CQEs and both committed maps.
Every post lane started after the peer score producers completed that
round. Five first-round lanes overlapped the next score round's
scheduling span in this fixture.

## Standalone TopK threshold experiment

This runs the existing TopK and the threshold-compaction prototype on the
same scores. Each AIV selects four rows of 2,048 entries from 128K scores
per row. The eight-AIV run replicates the same request. Both variants check
the selected score multisets and reject duplicate and out-of-range IDs.

```bash
source /usr/local/Ascend/cann-9.2.0/set_env.sh
bash csrc/operators/lifetchv2/bench/topk_ab/run.sh 4 "$(mktemp -d /tmp/lifetchv2-topk.XXXXXX)"
```

The default uses CPU-reconstructed scores for request 0 of the BS24 smoke
workload. To use scores produced by the device, append
`--dump-topk-scores /tmp/lifetchv2-score.u16` to the 128K smoke command, then
pass that file as the third argument to `run.sh`. The prototype accepts at
most 4,096 retained candidates per later chunk and the host checks this
before launching. Set `LIFETCH_TOPK_CLOCK_MHZ` to a calibrated device clock
to report microseconds. The experiment builds its copies of the headers in
the output directory.
