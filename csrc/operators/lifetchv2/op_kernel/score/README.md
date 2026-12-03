# LIv2 score source

These arch35 files are extracted from the checked-in native LI experiment at
`70682b3b`, based on CANN ops-transformer v9.2.0
(`dff221330eecd2132233b1e73ed1072cd8925140`).

The Cube and vector tile operations come from that implementation. V2 supplies
one history range at a time, drains the credits at range end, and writes score
tiles directly to the full batch's row/query score matrix. This score kernel
does not run TopK.

## Local baseline

The historical CANN simulator traces in
`/tmp/kvip-score4k.hnaOSS/fixed-native-{hot,cold}` inside `qli-cann91`
each contain 32 MMADs for one AIC, Q4 and 4K tokens. Excluding the first
and last four MMADs, the 23 MMAD start-to-start gaps have a mean of
571.91 ticks and a p50 of 310 ticks in both runs. Compare V2 using the
same Q4 tile and simulator tick scope. A Q2 MMAD interval or a whole-kernel
duration measures different work.

A V2 score-only smoke run with BS2 and one request per round wrote all
32,768 scores and all eight ready lines. The 16,384 scores for the first
request are bitwise equal to the native Hot fixture on that input.

The mixed-core smoke run in `/tmp/kvip-lifetchv2-post-volatile` inside
`qli-cann91` used two identical Q4 requests across two rounds, history
2304 and query limits 2177, 2048, 0 and 2176. It wrote all 18,432 scores,
published eight ready lines and produced identical in-range TopK IDs
across the two rounds. The zero-length Q was fully padded.

## Q4 steady tile comparison

One scoring AIC and its two vector lanes computed the same 4K-token Q4
fixture. The cube dump contains 32 identical MMAD shapes in each arm.
The table uses the same window as the historical baseline. Pairing
adjacent gaps gives the average ticks per tile over each two-tile
ping-pong cycle, alongside the individual-gap distribution.

| Version | Single-gap mean | Single-gap p50 | Paired mean | Paired p50 |
| --- | ---: | ---: | ---: | ---: |
| Native LI | 571.91 | 310 | 586.18 | 581.5 |
| Initial V2 | 588.13 | 258 | 603.14 | 574.0 |
| V2, 32-tile scale banks | 580.57 | 258 | 595.23 | 577.5 |
| V2, fixed Q4 and merged contiguous scale DMA | 542.04 | 351 | 554.95 | 567.0 |

The last contiguous run wrote all 16,384 score values bitwise equal to
native. Its average interval improved 5.22%, while the single-gap p50
increased by 41 ticks. It does not establish a no-regression result for
all layouts. Traces are retained in the simulator container under
`/tmp/kvip-lifetchv2-q4-cadence*`. Use the V2 bench `cadence.py` script
on their `core0.cubecore0.instr_popped_log.dump` files to reproduce the table.

A separate layout check physically permuted all 32 key and scale pages
and used the same reordered page table in a 4K native build and V2.
All 16,384 outputs were bitwise equal. Native averaged 574.61 ticks and
V2 averaged 516.70 ticks per MMAD interval. The means over two-tile
pairs were 589.00 and 528.45 ticks per tile, and their p50 values were
584.00 and 576.00 ticks per tile. The single-gap p50 was 310 and 421
ticks, respectively. The native and V2 traces are in
`/tmp/kvip-lifetchv2-native-shuffled` and `/tmp/kvip-lifetchv2-q4-shuffled`.

A native rerun with the same 4K allocation and contiguous page table
confirmed the contiguous score result bitwise. The matched native
mean was 574.61 ticks and its two-tile p50 was 584.00 ticks per tile,
against 542.04 and 567.00 for V2. The matched native trace is in
`/tmp/kvip-lifetchv2-native-contiguous`.

After reserving the SIMD VF stack above the UB tensor region, the
contiguous 4K score check was rerun with the mixed-core V2 binary.
The 16,384 outputs still matched bitwise. V2 averaged 540.09 ticks
per MMAD interval and 552.91 ticks per tile across adjacent pairs.
The paired p50 was 579 ticks and the single-gap p50 was 377 ticks.
The rerun trace is in `/tmp/kvip-lifetchv2-final-score-sim`.
