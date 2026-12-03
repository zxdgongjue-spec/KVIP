# SPDX-License-Identifier: Apache-2.0
"""Run the pinned V2 worker with the same test-side capture in both revisions."""

import argparse
from hashlib import sha256
import importlib.util
import json
from pathlib import Path
import sys


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected V2 harness source near {old!r}")
    return source.replace(old, new, 1)


def capture_source(path):
    # Overlay the pinned benchmark in memory. Neither checkout nor device code
    # changes. fcfd921 already stamps producers but does not copy them to JSON.
    source = path.read_text()
    for indent, label, check in (
        (12, "DIAGNOSTIC", 'trace_counts = check_status("diagnostic replay")'),
        (16, "TOPK_DETAIL", 'check_status("TopK diagnostic replay")'),
    ):
        pad = " " * indent
        source = replace_once(
            source, f"{pad}submit(stream)\n{pad}stream.synchronize()\n{pad}{check}",
            f'{pad}_mr55_replay(stream, submit, "LIFETCH_MR55_V2_{label}")\n{pad}{check}',
        )
    anchor = "            atomic_json(diagnostic_folder / \"v2_timeline.json\", detail)"
    # If the pinned baseline does not export producers, read them in the
    # first diagnostic replay, before the TopK diagnostic resets the flags.
    if 'detail["score_producers"]' not in source:
        line = "            detail = v2_timeline(trace.cpu().tolist(), visible.tolist(), trace_counts, size, groups)"
        source = replace_once(source, line, line + "\n            _mr55_producers(detail, ready)")
    source = replace_once(source, anchor, anchor + "\n" +
        "            _mr55_fingerprint(diagnostic_folder, query, key, weights, qscale, kscale, "
        "page_table, initial_map, initial_inverse)")
    # External msprof already captures the serial reference. Avoid nesting
    # the built-in torch_npu profiler in the same process.
    line = "diagnose=diagnose if diagnostic_folder is not None else None)"
    source = replace_once(source, line, "diagnose=None)")
    return compile(source, str(path), "exec")


def marked_replay(stream, submit, marker):
    import torch_npu

    stream.synchronize()
    mark = torch_npu.npu.mstx.range_start(marker, stream)
    if not mark:
        raise RuntimeError(f"Could not mark {marker}")
    try:
        submit(stream)
        stream.synchronize()
    finally:
        torch_npu.npu.mstx.range_end(mark)


def add_producers(detail, ready):
    origin = min(q[7] for row in detail["raw"] for q in row)
    detail["score_aics"] = ready.shape[1] // 2
    detail["score_producers"] = [
        dict(request=row + 1, aiv=lane, start_at=begin - origin, published_at=end - origin)
        for row, values in enumerate(ready[:, :, :3].cpu().tolist())
        for lane, (published, begin, end) in enumerate(values)
        if published and origin <= begin <= end
    ]


def fingerprint(folder, *inputs):
    import torch

    digest = sha256()
    for tensor in inputs:
        digest.update(f"{tensor.dtype}:{tuple(tensor.shape)}\n".encode())
        cpu = tensor.detach().contiguous().view(torch.uint8).cpu()
        digest.update(memoryview(cpu.numpy()).cast("B"))
    fixture = folder.parents[1] / "fixture.json"
    config = json.loads(fixture.read_text())
    config["input_sha256"] = digest.hexdigest()
    fixture.write_text(json.dumps(config, indent=2) + "\n")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("checkout", type=Path)
    cli.add_argument("output", type=Path, nargs="?", help="Omit to check source compatibility only")
    cli.add_argument("--device")
    cli.add_argument("--kvaf-root")
    cli.add_argument("--kvaf-server")
    cli.add_argument("--timeout", default="900")
    args = cli.parse_args()
    checkout = args.checkout.resolve()
    support = checkout / "tests/operators/lifetch/support"
    source = support / "v2_bench.py"
    capture = capture_source(source)
    if args.output is None:
        print(f"Checked capture anchors in {checkout}")
        return 0
    sys.path[:0] = [str(support), str(checkout / "python")]
    spec = importlib.util.spec_from_file_location("v2_bench", source)
    module = importlib.util.module_from_spec(spec)
    module.__dict__.update(_mr55_replay=marked_replay, _mr55_producers=add_producers,
                           _mr55_fingerprint=fingerprint)
    sys.modules[spec.name] = module
    exec(capture, module.__dict__)
    from execution import run_config
    from reporting import atomic_json
    from workloads import configuration

    output = args.output.resolve()
    config = configuration([
        "diagnose", "--operator", "lifetchv2", "--transport", "urma", "--input", "synthetic",
        "--batches", "32", "--queries", "4", "--index-heads", "32", "--history", "131072",
        "--resident", "16384", "--miss-percent", "10", "--seed", "43", "--batch-per-round", "4",
        "--post-aiv-count", "16", "--iterations", "2", "--warmup", "1", "--level", "3",
        "--device", args.device, "--kvaf-root", args.kvaf_root, "--kvaf-server", args.kvaf_server,
        "--output", str(output), "--timeout-seconds", args.timeout,
    ])
    values = {k: str(v) if isinstance(v, Path) else v for k, v in vars(config).items()}
    atomic_json(output / "fixture.json", {k: values[k] for k in (
        "batches", "queries", "index_heads", "history", "resident", "miss_percent", "seed",
        "batch_per_round", "post_aiv_count", "transport", "device", "kvaf_root", "iterations", "warmup",
    )})
    atomic_json(output / "config.json", values)
    return run_config(output / "config.json")


if __name__ == "__main__":
    raise SystemExit(main())
