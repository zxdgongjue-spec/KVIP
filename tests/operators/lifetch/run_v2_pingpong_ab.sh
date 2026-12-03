#!/usr/bin/env bash
set -euo pipefail

repo="$(git rev-parse --show-toplevel)"
base="$(git -C "$repo" rev-parse 'fcfd921f^{commit}')"
kvaf="$(cd "${1:?usage: run.sh KVAF_ROOT [SERVER] [DEVICE]}" && pwd)"
server="${2:-127.0.0.1:28885}"
device="${3:-4}"
vendor="$repo/csrc/operators/lidu/_custom_opp"
[[ -d "$vendor/vendors" && -d "$kvaf/build-npu/python/kvaf" ]] || {
    echo "Run bash scripts/build.sh --kvaf-root '$kvaf' in KVIP first." >&2
    exit 1
}
out="$(mktemp -d "${TMPDIR:-/tmp}/lifetchv2-real-ab.XXXXXX")"
printf 'Results: %s\nBase: %s\nKVAF: %s\n' "$out" "$base" "$kvaf"
git -C "$repo" worktree add --detach "$out/A" "$base"
git -C "$repo" worktree add --detach "$out/B" "$base"
cat > "$out/pingpong.patch" <<'PATCH'
--- a/csrc/operators/lifetchv2/op_kernel/score_topk.h
+++ b/csrc/operators/lifetchv2/op_kernel/score_topk.h
@@ -32,6 +32,7 @@
         pipe.InitBuffer(merge_, (kCount + kChunk) * sizeof(uint16_t));
         pipe.InitBuffer(indices_, (kCount + 64) * sizeof(uint32_t));
         pipe.InitBuffer(scores_, kCount * sizeof(uint16_t));
+        pipe.InitBuffer(otherChunk_, kChunk * sizeof(uint16_t));
         pipe.InitBuffer(scratch_, topk_.GetSharedTmpBufferSize());
         auto storage = scratch_.Get<uint32_t>();
         auto indices = indices_.Get<uint32_t>();
@@ -39,7 +40,7 @@
     }

     __aicore__ inline AscendC::LocalTensor<uint32_t> Select(
-        AscendC::GlobalTensor<uint16_t> input, uint32_t length, uint64_t* timing = nullptr) {
+        AscendC::GlobalTensor<uint16_t> input, uint32_t length, uint64_t* timing, AscendC::LocalTensor<uint16_t> firstChunk) {
         using namespace AscendC;
         auto indices = indices_.Get<uint32_t>();
         if (length <= kCount) {
@@ -55,43 +56,44 @@
         auto merged = merge_.Get<uint16_t>();
         auto scores = scores_.Get<uint16_t>();
         const uint32_t chunks = 1 + (length - 1) / kChunk;
+        LocalTensor<uint16_t> staging[2]{firstChunk, otherChunk_.Get<uint16_t>()};
+        SubmitCopy(input, length, 0, staging[0]);
         for (uint32_t i = 0; i < chunks; ++i) {
-            const uint32_t start = i * kChunk;
-            const uint32_t remaining = length - start;
+            auto current = staging[i % 2];
+            const uint32_t remaining = length - i * kChunk;
             const uint32_t size = remaining < kChunk ? remaining : kChunk;
             const uint32_t prefix = i ? kCount : 0;
             const uint32_t aligned = (size + kAlignment - 1) / kAlignment * kAlignment;
             const uint64_t loadBegin = timing ? GetSystemCycle() : 0;
-            if (i) {
-                DataCopy(merged, scores, kCount);
+            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
+            if (i + 1 < chunks) {
+                SubmitCopy(input, length, i + 1, staging[(i + 1) % 2]);
             }
             if (size != aligned) {
-                const uint32_t last = size / kAlignment * kAlignment;
-                Duplicate(merged[prefix + last], uint16_t{0}, aligned - last);
+                const uint32_t copied = (size + 15) / 16 * 16;
+                if (copied < aligned) Duplicate(current[copied], uint16_t{0}, aligned - copied);
+                PipeBarrier<PIPE_V>();
+            }
+            if (timing) timing[0] += GetSystemCycle() - loadBegin;
+            bool keep = false;
+            if (i) {
+                auto maximum = indices[kCount].ReinterpretCast<uint16_t>();
+                ChunkMax(reinterpret_cast<__ubuf__ uint16_t*>(current.GetPhyAddr()),
+                         reinterpret_cast<__ubuf__ uint16_t*>(maximum.GetPhyAddr()), aligned);
+                SetFlag<HardEvent::V_S>(EVENT_ID0);
+                WaitFlag<HardEvent::V_S>(EVENT_ID0);
+                keep = maximum.GetValue(0) < topk_.Cutoff();
+            }
+            if (keep) {
+                topk_.KeepPrevious(i, i + 1 == chunks);
+            } else {
+                if (i) DataCopy(merged, scores, kCount);
+                DataCopy(merged[prefix], current, aligned);
+                PipeBarrier<PIPE_V>();
+                topk_(merged, indices, scores, prefix + aligned, i, chunks, timing ? timing + 1 : nullptr);
             }
             SetFlag<HardEvent::V_MTE2>(EVENT_ID0);
             WaitFlag<HardEvent::V_MTE2>(EVENT_ID0);
-            const DataCopyExtParams copy{1, size * uint32_t(sizeof(uint16_t)), 0, 0, 0};
-            const DataCopyPadExtParams<uint16_t> pad{true, 0, 0, 0};
-            DataCopyPad(merged[prefix], input[start], copy, pad);
-            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
-            WaitFlag<HardEvent::MTE2_V>(EVENT_ID0);
-            if (timing) {
-                PipeBarrier<PIPE_ALL>();
-                timing[0] += GetSystemCycle() - loadBegin;
-            }
-            if (i) {
-                auto maximum = indices[kCount].ReinterpretCast<uint16_t>();
-                ChunkMax(reinterpret_cast<__ubuf__ uint16_t*>(merged[prefix].GetPhyAddr()),
-                         reinterpret_cast<__ubuf__ uint16_t*>(maximum.GetPhyAddr()), aligned);
-                PipeBarrier<PIPE_ALL>();
-                // Strict comparison retains the native selection order for ties.
-                if (maximum.GetValue(0) < topk_.Cutoff()) {
-                    topk_.KeepPrevious(i, i + 1 == chunks);
-                    continue;
-                }
-            }
-            topk_(merged, indices, scores, prefix + aligned, i, chunks, timing ? timing + 1 : nullptr);
         }
         PipeBarrier<PIPE_ALL>();
         return indices;
@@ -108,7 +110,18 @@


 private:
-    AscendC::TBuf<AscendC::TPosition::VECCALC> merge_, indices_, scores_, scratch_;
+    __aicore__ inline void SubmitCopy(AscendC::GlobalTensor<uint16_t> input, uint32_t length,
+                                     uint32_t chunk, AscendC::LocalTensor<uint16_t> target) {
+        using namespace AscendC;
+            const uint32_t start = chunk * kChunk;
+            const uint32_t remaining = length - start;
+            const uint32_t size = remaining < kChunk ? remaining : kChunk;
+            const DataCopyExtParams copy{1, size * uint32_t(sizeof(uint16_t)), 0, 0, 0};
+            const DataCopyPadExtParams<uint16_t> pad{true, 0, 0, 0};
+            DataCopyPad(target, input[start], copy, pad);
+            SetFlag<HardEvent::MTE2_V>(EVENT_ID0);
+    }
+    AscendC::TBuf<AscendC::TPosition::VECCALC> merge_, indices_, scores_, scratch_, otherChunk_;
     topk::LITopk<uint16_t> topk_;
 };

--- a/csrc/operators/lifetchv2/op_kernel/post_group.h
+++ b/csrc/operators/lifetchv2/op_kernel/post_group.h
@@ -219,7 +219,7 @@
             const uint32_t valid = Shorter(visible, kTopK);
             const bool topkDetail = timings && timings->topkDetail;
             uint64_t topkTicks[3]{};
-            auto ids = select.Select(scores[uint64_t(index) * stride], visible, topkDetail ? topkTicks : nullptr);
+            auto ids = select.Select(scores[uint64_t(index) * stride], visible, topkDetail ? topkTicks : nullptr, post.ReinterpretCast<uint16_t>());
             const auto writeBegin = topkDetail ? GetSystemCycle() : 0;
             const auto idsUb = reinterpret_cast<__ubuf__ uint32_t*>(ids.GetPhyAddr());
             const uint64_t rowBase = uint64_t(row) * kRowTopK;
PATCH
git -C "$out/B" apply --check "$out/pingpong.patch"
git -C "$out/B" apply "$out/pingpong.patch"
for variant in A B; do
    (
        cd "$out/$variant"
        ln -s "$vendor" csrc/operators/lidu/_custom_opp
        mkdir -p build
        python3 - "$kvaf" > build/dependencies.json <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
print(json.dumps({"kvaf": str(root), "kvaf_build_dir": str(root / "build-npu"), "transport": "urma"}))
PY
        source scripts/env.sh
        python3 -u tests/operators/lifetch/test_lifetch.py diagnose \
            --operator lifetchv2 --input synthetic --transport urma --level 3 \
            --kvaf-root "$kvaf" --kvaf-server "$server" --device "$device" \
            --batches 32 --batch-per-round 8 --post-aiv-count 16 \
            --queries 4 --index-heads 32 --history 131072 --resident 16384 \
            --miss-percent 5 --seed 43 --warmup 4 --iterations 20 --timeout-seconds 900 \
            --output "$out/results-$variant"
    ) 2>&1 | tee "$out/$variant.log"
done
python3 - "$out" <<'PY'
import json, statistics, sys
from pathlib import Path

out = Path(sys.argv[1])
metrics = []
reports = []
for name in ("A", "B"):
    results = out / f"results-{name}"
    report, = (data for p in results.rglob("report.json")
               if "prototype_with_update" in (data := json.loads(p.read_text())).get("timing", {}))
    if report["correctness"] != "PASS":
        raise SystemExit(f"{name} correctness failed")
    trace_path, = results.rglob("v2_timeline.json")
    trace = json.loads(trace_path.read_text())
    timing = report["timing"]["prototype_with_update"]
    rows = trace["rows"]
    span = [row["published_at"] - row["start_at"] for row in rows]
    metrics.append([timing["mean_us"], timing["p50_us"], timing["p90_us"],
                    statistics.median(span), max(span),
                    statistics.median(row["topk"] for row in rows), trace["cq_tail"], trace["last_commit"]])
    reports.append(report)
if reports[0]["v2_misses"] != reports[1]["v2_misses"]:
    raise SystemExit("A/B V2 miss counts differ")
print(f"{'Metric':35} {'A':>10} {'B':>10} {'B - A':>10}")
for label, a, b in zip(("Graph event mean (us)", "Graph event p50 (us)", "Graph event p90 (us)",
                        "Start to WQE median (ticks)", "Start to WQE max (ticks)",
                        "TopK + write median (ticks)", "Last WQE to CQ (ticks)", "Device score to commit (ticks)"), *metrics):
    print(f"{label:35} {a:10.2f} {b:10.2f} {b-a:+10.2f}")
print(f"Graph event p50 gain: {(1-metrics[1][1]/metrics[0][1])*100:+.2f}%")
print(f"Full results: {out}")
PY
