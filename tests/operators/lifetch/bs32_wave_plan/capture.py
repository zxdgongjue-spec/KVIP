# SPDX-License-Identifier: Apache-2.0
"""Run one wave-plan diagnostic worker in the native msprof capture process."""

import importlib.util
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "support"))
from mr55_capture import marked_replay, replace_once


def capture_source(path):
    source = path.read_text()
    if 'detail["score_producers"]' not in source:
        raise ValueError(f"The staged wave worker does not export Score producers: {path}")
    for indent, label, check in (
        (12, "DIAGNOSTIC", 'trace_counts = check_status("diagnostic replay")'),
        (16, "TOPK_DETAIL", 'check_status("TopK diagnostic replay")'),
    ):
        pad = " " * indent
        source = replace_once(
            source, f"{pad}submit(stream)\n{pad}stream.synchronize()\n{pad}{check}",
            f'{pad}_msprof_replay(stream, submit, "LIFETCH_MR55_V2_{label}")\n{pad}{check}',
        )
    # External msprof owns collection. Keep diagnostic and correctness work
    # while avoiding the internal torch_npu profiler for the serial reference.
    source = replace_once(source, "diagnose=diagnose if diagnostic_folder is not None else None)",
                          "diagnose=None)")
    return compile(source, str(path), "exec")


def main(argv):
    check_only = argv[:1] == ["--check"]
    if not argv or (check_only and len(argv) != 2):
        raise SystemExit("Usage: capture.py (--check CHECKOUT | CHECKOUT diagnose OPTIONS...)")
    checkout = Path(argv[1] if check_only else argv[0]).resolve()
    support = checkout / "tests/operators/lifetch/support"
    source = support / "v2_bench.py"
    capture = capture_source(source)
    if check_only:
        print(f"Checked wave MSProf capture anchors in {checkout}")
        return 0

    sys.path[:0] = [str(support), str(checkout / "python")]
    from reporting import atomic_json
    from workloads import configuration

    config = configuration(argv[1:])
    if (config.mode, config.operator, config.level, config.batches) != ("diagnose", "lifetchv2", 3, (32,)):
        raise ValueError("Expected a BS32 lifetchv2 diagnostic run at level 3")
    spec = importlib.util.spec_from_file_location("v2_bench", source)
    module = importlib.util.module_from_spec(spec)
    module._msprof_replay = marked_replay
    sys.modules[spec.name] = module
    exec(capture, module.__dict__)

    from execution import run_config

    values = {key: str(value) if isinstance(value, Path) else value for key, value in vars(config).items()}
    config_path = config.output.resolve() / "config.json"
    atomic_json(config_path, values)
    return run_config(config_path)


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
