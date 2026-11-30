# NextGen V4-C2: unified opt-in build

## Scope

C2 integrates the already validated V2 Score Queue, V3 Local TopK, V3 Global TopK, B1 Finalizer, and B4 Host Planner/DevicePlan packer into one `libv9_bridge.so`.

- The build remains opt-in through `KVIP_ENABLE_NEXTGEN_DYNAMIC=ON`.
- The default build remains Generic LI / existing SequenceSplit.
- The Score-only QScale lifetime adjustment is generated in a private build include directory. The production `indexer_vector.h` is not modified.
- The three stage launch functions are exported from the same shared library and enqueue exactly one stage on the caller-supplied stream.

## Build gate

```bash
bash tests/operators/lifetch/experiments/run_nextgen_v4_c2_unified_build.sh \
  /usr/local/Ascend/cann-9.2.1 \
  /path/to/KVAF/access_operator/algorithms/get/direct/urma_aiv/include \
  Ascend950DT_9582
```

Required evidence: default-off target absence, opt-in shared-library build, exported `mtp_plan` and stage/finalizer symbols, private Score header overlay, dependency closure, and SHA-256 manifest.

The normal deployment build can opt in with `python scripts/build.py --transport urma --soc Ascend950DT_9582 --enable-nextgen-dynamic`. This only builds the symbols; it does not select a new Python Forward.

After building the unified library, C2.2's NPU staging/status gate is:

```bash
bash tests/operators/lifetch/experiments/run_nextgen_v4_c2_status_npu.sh \
  /usr/local/Ascend/cann-9.2.1 \
  /path/to/libv9_bridge.so \
  v07 7 /tmp/nextgen-c2-status-v07
```

Use `smoke` first; use `v07` for H_cap=512K and mixed K_b. The runner executes DevicePlan Pack/H2D, then eager and graph-replay Score/Local/Global correctness and status checks.

## Explicit non-claims / next gates

This is a unified compile/link gate, not a serving-path integration or device correctness pass.

- No Python `forward_p2c` is wired yet.
- C2.1 exports `kvip_nextgen_prepare_shape` only in the opt-in build; it prepares geometry but does not allocate Runtime Context or H-sized scratch.
- C2.2 adds `kvip_nextgen_pack_device_plan` and `kvip_nextgen_stage_device_plan`: the former runs MTP planning plus checked Pack into a caller-owned host image; the latter enqueues a 6688-byte H2D copy into a caller-owned persistent device image on the supplied stream. The host image must remain alive and immutable until the stream consumes it; page-locked host memory is recommended.
- C2.2 exposes DevicePlan/status byte sizes and Score/Local/Global binding pointer counts. The caller still constructs and owns the device-resident pointer arrays and all stage buffers.
- Score, Local TopK and Global TopK now have separate 64-lane completion/error records (4096 Bytes per stage). Host must initialize each lane's expected epoch and clear the publication fields before launch. Device writes code/task/tile/error and publishes the epoch last.
- The stage binding arrays now append completion pointers: Score=16 entries, Local=9, Global=10. The Python eager/graph test harnesses were updated to validate all three status buffers.
- Completion status is observable, but no device-side dependency guard is wired yet. For the correctness path, synchronize and inspect each stage status before launching its consumer. The B1 finalizer still requires externally synchronized and validated upstream results; do not pass `upstream_validated=1` without performing that validation.
- C2.2 does not yet allocate persistent scratch or wire Python `forward_p2c`.
- C2.1 adds a separate opt-in `kvip_nextgen_prepare_shape` admission for B16/Q4, R=16384 and H_cap up to 512K. The legacy `kvip_prepare_shape` remains capped at 210944; the default LI path is unchanged.
- The staged Finalizer accepts only a RuntimeShape that exactly matches `PrepareNextgenShape` output. This is a geometry/admission change, not proof that H-sized Mapping, incremental, resolver, or output buffers have been allocated correctly.
- 512K NPU end-to-end correctness remains unverified.
- No change is made to the default LI Forward or to the legacy execution path.

Next: C2.3 will add a checked Workspace/Context size-and-layout contract and persistent scratch ownership. C3 will wire the Python-owned binding arrays and distinct `forward_p2c`; C4 will add device-side dependency guards and run the first full-chain eager correctness gate before graph capture or performance measurement.
