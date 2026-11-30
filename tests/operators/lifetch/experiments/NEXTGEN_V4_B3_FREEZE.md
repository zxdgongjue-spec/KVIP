# B3 Host Planner migration freeze

Base: c439885976962950bbaebb165a7bdcfe10615477
Parity test: 364e1fb58ed34186e4ddf36c4a62f6c49cb2684c
Server evidence: /tmp/nextgen-b3-three-way.EKs0tS (reported terminal log; raw TSV remains on server).

The three sources below are byte-identical to the tested production O3 extraction.
No effective() noinline attribute is added. No candidate, cost or gate change.
The three-way test passed 11 accepted and 3 rejected fixtures in both modes,
with exact active descriptor parity and 198000 measured samples.

- planner_core.hpp: d02ffa6d8cbf68815ad741d26c52c2d8fb2c535903553310bd5e88f55eac6770
- mtp_planner.h: c2355597df0838afd495826aaa2ae66c21d6257ed75c6fdc2c09c0f07a25e0e2
- mtp_planner.cpp: 3f8e508caacd2f47704cfaeee9f1438c31b81c9cfbf87fe530be7171fd171df1

Complex-search V04-V10: unweighted mean relative P50 overhead vs Legacy
was 1.98% for O3 and 8.28% for effective-noinline; P95 1.85% and 8.07%.
Static dominant call-chain estimate for O3: 193344 bytes before callees
and caller frames; actual thread stack headroom is not yet verified.
This is a CPU-only conditional integration, not a device or full-forward PASS.

CMake adds an independent host object target only with KVIP_ENABLE_NEXTGEN_DYNAMIC=ON.
The existing LI kernels, Host launch and default OFF path are unchanged.
PIC/shared-library build, parity with the actual linked object, thread stack
headroom, runtime geometry and device plan upload are subsequent gates.
The experimental legacy files remain frozen as references.
