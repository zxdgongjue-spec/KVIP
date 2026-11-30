#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Collect three traces for one MR44 BS4 case and attribute LIFetch handoffs."""

import argparse
import ctypes
from decimal import Decimal
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import tempfile
from types import SimpleNamespace


KVAF = "813f1750a50b7e6c92d5f5397f2fbc05befef6da"
REPO = Path(__file__).resolve().parents[4]
SUPPORT = Path("tests/operators/lifetch/support")
LAUNCH = Path("csrc/operators/lightning_indexer_with_fetch/op_host/launch.cpp")
HOST_STAGES = ("Hot", "Threshold", "Cold+Service", "Terminal")
MODES = ("eager_unmarked", "graph_unmarked", "eager_marked")
MODES_ENV = "KVIP_MR44_HANDOFF_MODE"
PROFILE_ENV = "KVIP_FIXED_Q4_PRESSURE_PROFILE"

HOST_CODE = r"""
// Diagnostic only. Each marked launch records its Host API bounds on its submitter thread.
static thread_local uint64_t kvipHandoffHostNs[4][3][2];

static uint64_t HandoffMonotonicNs() {
    using namespace std::chrono;
    return uint64_t(duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count());
}

extern "C" uint32_t kvip_handoff_read_host_ns(uint64_t* out, uint32_t words) {
    if (!out || words != 24) return 1;
    std::memcpy(out, kvipHandoffHostNs, sizeof(kvipHandoffHostNs));
    return 0;
}

template <typename Call>
static uint32_t RecordHandoffHost(uint64_t (&span)[2], Call call) {
    span[0] = HandoffMonotonicNs();
    const uint32_t result = call();
    span[1] = HandoffMonotonicNs();
    return result;
}

template <typename Launch>
static uint32_t FixedStage(void* stream, const char* begin, const char* end,
                            bool profile, uint32_t stage, Launch launch) {
    if (!profile) return launch();
    auto& timing = kvipHandoffHostNs[stage];
    uint32_t result = RecordHandoffHost(timing[0], [&] {
        return aclprofMarkEx(begin, std::strlen(begin), stream);
    });
    if (result) return result;
    result = RecordHandoffHost(timing[1], launch);
    if (result) return result;
    return RecordHandoffHost(timing[2], [&] {
        return aclprofMarkEx(end, std::strlen(end), stream);
    });
}

"""

WORKER_HOOK = """
        handoff_mode = os.environ.get('KVIP_MR44_HANDOFF_MODE')
        if profile_path and handoff_mode in ('eager_unmarked', 'graph_unmarked'):
            import acl
            from fixed_q4_pressure_msprof import scoped_msprof
            first, inputs = states[0], next(iter(sequence))
            folder = Path(profile_path)
            first.reset()
            first.prepare(inputs)
            stream.synchronize()
            before = algorithm_before(first.rotating)
            before['logical_ids'] = first.input_layout.copy()
            with scoped_msprof(acl.prof, folder, config.device) as capture_status:
                pending = True
                if handoff_mode == 'graph_unmarked':
                    replay()
                else:
                    first.forward()
                stream.synchronize()
                pending = False
            first.validate(inputs)
            detail = algorithm_after(first.rotating, before)
            atomic_json(folder / 'window_cycles.json', dict(algorithm=detail))
            atomic_json(folder / 'capture.json',
                        dict(capture_status, correctness='PASS', scope=handoff_mode))
            profile_path = None
"""


def replace_once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Unexpected pinned source anchor: {old.splitlines()[0]!r}")
    return source.replace(old, new, 1)


def instrument_launch(source):
    start = source.index("template <typename Launch>\nstatic uint32_t FixedStage(")
    end = source.index("static uint32_t LaunchSmallPhases(", start)
    source = source[:start] + HOST_CODE + source[end:]
    anchor = "#include <acl/acl_prof.h>\n#include <cstring>"
    source = replace_once(source, anchor, anchor + "\n#include <chrono>")
    for index, stage in enumerate(("HOT", "THRESHOLD", "COLD_SERVICE", "TERMINAL")):
        anchor = f'"KVIP_LIFETCH_{stage}_END", profile, [&] {{'
        source = replace_once(source, anchor, f'"KVIP_LIFETCH_{stage}_END", profile, {index}, [&] {{')
    return source


def instrument_worker(source):
    anchor = "        profile_path = os.environ.get('KVIP_FIXED_Q4_PRESSURE_PROFILE')\n"
    source = replace_once(source, anchor, anchor + WORKER_HOOK)
    anchor = "                first.validate(inputs)\n                algorithm = algorithm_after(first.rotating, before, admissions="
    source = replace_once(source, anchor, """                if handoff_mode == 'eager_marked':
                    from run_mr44_launch_detail_a5 import save_host_trace
                    save_host_trace(first.rotating.library, profile_path)
""" + anchor)
    anchor = "                options = dict(cache_dir=build / 'lifetch', cann=cann, headers=headers, soc=soc)"
    return replace_once(source, anchor, """                probe_cache = os.environ.get('KVIP_MR44_HANDOFF_BUILD')
                cache = Path(probe_cache) if probe_cache else build / 'lifetch'
                options = dict(cache_dir=cache, cann=cann, headers=headers, soc=soc)""")


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def host_report(stamps):
    origin = stamps[0]
    spans = []
    for i, stage in enumerate(HOST_STAGES):
        current = []
        for j, operation in enumerate(("BEGIN mark API", "Kernel launch API", "END mark API")):
            start, end = stamps[i * 6 + j * 2:i * 6 + j * 2 + 2]
            if not origin or start < origin or end < start:
                raise ValueError(f"Missing or invalid Host timing: {stage} {operation}")
            current.append(dict(stage=stage, operation=operation, start_us=(start-origin)/1000,
                                end_us=(end-origin)/1000, duration_us=(end-start)/1000))
        spans.extend(current)
    if any(a["end_us"] > b["start_us"] for a, b in zip(spans, spans[1:])):
        raise ValueError("Host launch/mark calls out of order")
    return spans


def save_host_trace(library, folder):
    read = library.kvip_handoff_read_host_ns
    read.argtypes = [ctypes.POINTER(ctypes.c_uint64), ctypes.c_uint32]
    read.restype = ctypes.c_uint32
    stamps = (ctypes.c_uint64 * 24)()
    if read(stamps, len(stamps)):
        raise RuntimeError("Failed to read the Host enqueue timestamps")
    spans = host_report(stamps)
    write_json(folder / "host_submit.json", dict(clock="Host steady_clock", spans=spans))
    trace = [dict(name="process_name", ph="M", pid=1, tid=0,
                  args=dict(name="KVIP Host submissions | independent monotonic clock"))]
    trace.extend(dict(name=f"{span['stage']} {span['operation']}", ph="X", pid=1, tid=1,
                      cat="KVIP Host API", ts=span["start_us"], dur=span["duration_us"], args=span)
                 for span in spans)
    write_json(folder.parent / "lifetch_host_submit_trace.json", dict(traceEvents=trace))


def git_head(path):
    return subprocess.check_output(["git", "-C", str(path), "rev-parse", "HEAD"], text=True).strip()


def patch_isolated_repo(repo, checkout, revision):
    subprocess.run(["git", "-C", str(repo), "worktree", "add", "--detach", str(checkout), revision], check=True)
    source = checkout / LAUNCH
    worker = checkout / SUPPORT / "execution.py"
    launch = instrument_launch(source.read_text())
    execution = instrument_worker(worker.read_text())
    source.write_text(launch)
    worker.write_text(execution)
    return {name: hashlib.sha256(content.encode()).hexdigest()
            for name, content in (("bridge_source_sha256", launch), ("worker_source_sha256", execution))}


def native_intervals(paths, case, marked):
    # Rebase the epoch-sized CANN timestamps before any float conversion.
    from fixed_q4_pressure_msprof import _device_handoffs, _events, _stage_intervals

    errors = {}
    hot, cold = case["hot_kernel"], case["cold_kernel"]
    threshold = case.get("threshold_kernel", "v9_li_kernel_1")
    stems = (hot, threshold, cold, "v9_parallel_terminal")
    kernel = re.compile(r"(?:" + "|".join(map(re.escape, stems)) +
                        r")(?:(?:_\d+)|(?:_mix_ai[cv])|(?:_ai[cv]))*", re.I)
    first_mark = "KVIP_LIFETCH_HOT_BEGIN"
    for path in paths:
        try:
            events = _events(json.loads(path.read_text(), parse_float=Decimal))
            tasks = [e for e in events if isinstance(e, dict) and e.get("ph") == "X"
                     and "ts" in e and kernel.fullmatch(str(e.get("name", "")))]
            anchors = tasks
            if not anchors and marked:
                anchors = [e for e in events if isinstance(e, dict) and e.get("name") == first_mark
                           and "ts" in e and isinstance(e.get("args"), dict)
                           and {"Physic Stream Id", "Task Id"} <= e["args"].keys()]
            if not anchors:
                raise ValueError("No named LIFetch kernel or expected device marker in this export")
            origin = min(Decimal(str(e["ts"])) for e in anchors)
            rebased = [dict(e, ts=str(Decimal(str(e["ts"]))-origin)) if "ts" in e else e
                       for e in events if isinstance(e, dict)]
            intervals = _stage_intervals(rebased, hot, cold, threshold)
            if marked != ("begin_mark_us" in intervals[0]):
                raise ValueError("Unexpected native marker coverage")
            streams = sorted({str(e["args"]["Physic Stream Id"]) for e in tasks
                              if isinstance(e.get("args"), dict) and "Physic Stream Id" in e["args"]})
            if marked:
                streams = sorted({*streams, intervals[0]["stream_id"]})
            if len(streams) > 1:
                raise ValueError(f"Four kernels observed on different physical streams: {streams}")
            return dict(status="VERIFIED", raw=str(path), native_origin_us=str(origin),
                        physical_streams=streams, stages=intervals, handoffs=_device_handoffs(intervals))
        except (ArithmeticError, OSError, TypeError, ValueError, KeyError) as error:
            errors[str(path)] = str(error)
    return dict(status="UNATTRIBUTED", errors=errors)


def case_plan(args):
    from fixed_q4_combo_a5 import plan

    options = SimpleNamespace(score_reassign=True, pressure=False, trace_only=True, miss_percent=(10,),
                              device=args.device, warmup=args.warmup, iterations=1,
                              timeout_seconds=args.timeout_seconds)
    matrix = plan(options)
    case = next(case for case in matrix.pop("cases") if case["arm"] == args.arm)
    return dict(matrix, case=case)


TERMINAL_PHASES = {
    1: "body", 160: "topk", 161: "resolve", 162: "capacity", 163: "output", 164: "wqe",
    165: "first_doorbell", 166: "index", 167: "final_cq", 168: "prefetch_cq",
    169: "join", 213: "resolve_vf", 233: "resolve_prepare",
}


def terminal_breakdown(trace, batch):
    queries = {}
    for event in trace["traceEvents"]:
        detail = event.get("args", {})
        phase = detail.get("phase_id")
        if detail.get("kernel_entry") != "v9_parallel_terminal" or phase not in TERMINAL_PHASES:
            continue
        query = detail["detail"]
        start, duration = event["ts"], event["dur"]
        sample = dict(start_us=start, end_us=start + duration, duration_us=duration,
                      logical_aiv=event["tid"])
        queries.setdefault(query, {}).setdefault(TERMINAL_PHASES[phase], []).append(sample)
    if set(queries) != set(range(batch * 4)):
        raise ValueError("Terminal trace does not cover every B/Q")
    rows = []
    for b in range(batch):
        lane_rows = [dict(query=q, phases=queries[b * 4 + q]) for q in range(4)]
        for row in lane_rows:
            phases = row["phases"]
            if any(len(phases.get(scope, [])) != 1 for scope in ("body", "join")):
                raise ValueError(f"Missing or duplicate Terminal scopes for B{b}/Q{row['query']}")
        arrival = max(lane_rows, key=lambda row: row["phases"]["join"][0]["start_us"])
        finish = max(lane_rows, key=lambda row: row["phases"]["body"][0]["end_us"])
        rows.append(dict(request=b, queries=lane_rows, last_join=arrival["query"], tail=finish["query"],
                         end_us=finish["phases"]["body"][0]["end_us"]))
    return dict(clock="marked source trace, microseconds", requests=rows,
                last_request=max(rows, key=lambda row: row["end_us"])["request"])


def terminal_lines(path, batch, get_counts):
    business = path / "eager_marked/lifetch_business_trace.json"
    report = terminal_breakdown(json.loads(business.read_text()), batch)
    call, = get_counts
    for request, counts in zip(report["requests"], call, strict=True):
        for query, posted in zip(request["queries"], counts["final_per_q"], strict=True):
            query["final_get_posted"] = posted
            phases = query["phases"]
            if posted and "first_doorbell" in phases and "final_cq" in phases:
                query["first_doorbell_to_final_cq_end_us"] = (
                    phases["final_cq"][-1]["end_us"] - phases["first_doorbell"][0]["end_us"]
                )
    output = path / "terminal_critical_path.json"
    write_json(output, report)
    lines = ["\nTerminal per-request tail (marked source trace)",
             f"  Last Terminal request: B{report['last_request']}",
             "  Resolve VF and capacity are nested inside Resolve."]
    for request in report["requests"]:
        queries = dict.fromkeys((request["last_join"], request["tail"]))
        lines.append(f"  B{request['request']} last join Q{request['last_join']}, last finish Q{request['tail']}")
        for query in queries:
            row = request["queries"][query]
            phases = row["phases"]
            times = ", ".join(
                f"{name}=" + "+".join(f"{scope['duration_us']:.3f}" for scope in phases[name])
                for name in ("topk", "resolve", "resolve_vf", "capacity", "output", "wqe",
                             "first_doorbell", "index", "final_cq", "prefetch_cq", "join") if name in phases
            )
            interval = row.get("first_doorbell_to_final_cq_end_us")
            span = f" | first doorbell end → final CQ end {interval:.3f} µs" if interval is not None else ""
            lines.append(f"    Q{query} | Final Get {row['final_get_posted']} | {times} µs{span}")
    return [*lines, f"Terminal per-Q scopes: {output}"]


def run_case(args, root):
    from execution import launch
    from fixed_q4_combo_a5 import (case_environment, kvaf_service, match_counts, native_arguments,
                                   read_arm, read_counters)
    from fixed_q4_pressure_msprof import STEPS, _export, _profiler_path, collect_arm
    from workloads import configuration

    case = case_plan(args)["case"]
    profiler = _profiler_path()
    result = {}
    ledger = {}

    def run_worker(case, worker, *, env, iterations=1):
        config = configuration(native_arguments(args, case, iterations=iterations))
        with case_environment(case, dict(env, KVIP_MR44_HANDOFF_BUILD=str(root / "bridge-build"),
                                         KVIP_FIXED_Q4_MR41_ROOT=None)):
            if launch(config, worker):
                raise RuntimeError(f"Worker did not complete. See {worker / 'summary.log'}")
        return read_arm(worker, case, iterations)

    with kvaf_service(args, root):
        for mode in MODES:
            route = root / mode
            route.mkdir()
            print(f"Collecting BS4 {case['arm']} {mode}", flush=True)
            folder = route / "msprof"
            export_errors = {}
            if mode == "eager_marked":
                def marked_worker(case, worker, *, env):
                    return run_worker(case, worker, env=dict(env, **{MODES_ENV: mode}))

                capture, row, counts = collect_arm(route, mode, case, launch_case=marked_worker,
                                                   profiler=profiler)
                paths = [Path(path) for path in capture["raw"]]
                receipt = capture
            else:
                folder.mkdir()
                row = run_worker(case, route / "worker", env={MODES_ENV: mode, PROFILE_ENV: str(folder)})
                receipt = json.loads((folder / "capture.json").read_text())
                if (receipt.get("scope") != mode or receipt.get("correctness") != "PASS"
                        or receipt.get("status") != dict.fromkeys(STEPS, 0)):
                    raise ValueError(f"Unchecked {mode} capture")
                try:
                    paths = _export(profiler, folder, route / "msprof-export.log")
                except (OSError, RuntimeError, subprocess.SubprocessError) as error:
                    paths = sorted(folder.rglob("msprof_*.json"))
                    export_errors[str(folder)] = str(error)
                algorithm = json.loads((folder / "window_cycles.json").read_text())["algorithm"]
                counts = read_counters([dict(accounting=dict(invocation=0), algorithm=algorithm)], case, 1)
            for field in ("fixture_sha256", "library_sha256"):
                if result and row[field] != result[MODES[0]][field]:
                    raise ValueError(f"{mode} {field} differs from the first capture")
            ledger[mode] = counts
            native = native_intervals(paths, case, mode == "eager_marked")
            if export_errors:
                native["export_errors"] = export_errors
            if native["status"] == "VERIFIED" and mode != "eager_marked":
                from fixed_q4_pressure_msprof import _label_capture
                native["annotated_timeline"] = _label_capture(paths, route, mode, case, write_json).get("trace")
            graph = json.loads(Path(row["report"]).read_text())["all_rounds"]
            result[mode] = dict(
                correctness=row["correctness"], capture=receipt,
                fixture_sha256=row["fixture_sha256"], library_sha256=row["library_sha256"],
                graph_event_us=row["kv_ready_us"], graph_inter_kernel_gap_us=graph["inter_kernel_gap_mean_us"],
                graph_summary={key: row[key] for key in
                    ("hot_us", "threshold_us", "cold_service_us", "terminal_us")},
                native=native, raw=[str(path) for path in paths], counts=counts,
                get_vs_eager_unmarked=match_counts(ledger[MODES[0]], counts),
            )
            write_json(root / "handoff_summary.json", result)
            print(f"  Native attribution: {native['status']}; raw: {paths[0] if paths else folder}", flush=True)

    manifest = json.loads((root / "manifest.json").read_text())
    text = [f"MR44 {manifest['revision']} | BS4 Q4 H128K R16K W4 miss10 | {case['arm']}",
            f"Cold Score groups W1–W3 {case['expected_cold_score_groups_by_window']}"]
    for mode, summary in result.items():
        text.append(f"\n{mode} | correctness={summary['correctness']} | native={summary['native']['status']} | "
                    f"same-arm Graph Event {summary['graph_event_us']:.3f} µs | "
                    f"Graph kernel gap {summary['graph_inter_kernel_gap_us']:.3f} µs | "
                    f"Get={summary['get_vs_eager_unmarked']}")
        for stage in summary["native"].get("stages", []):
            text.append(f"  {stage['name']} 核时长 {stage['duration_us']:.3f} µs")
        call, = summary["counts"]
        prefetch = sum(sum(request["prefetch_per_window"]) for request in call)
        final = sum(sum(request["final_per_q"]) for request in call)
        text.append(f"  Early prefetch / final Get / total: {prefetch} / {final} / {prefetch + final}")
        for handoff in summary["native"].get("handoffs", []):
            line = f"  {handoff['name']}: {handoff['duration_us']:.3f} µs"
            if "between_marks_us" in handoff:
                line += " | 前核→END {:.3f} / END→BEGIN {:.3f} / BEGIN→后核 {:.3f}".format(
                    handoff["kernel_to_end_mark_us"], handoff["between_marks_us"],
                    handoff["begin_mark_to_kernel_us"])
            text.append(line)
    if all(item["native"]["status"] == "VERIFIED" for item in result.values()):
        totals = {mode: sum(row["duration_us"] for row in item["native"]["handoffs"])
                  for mode, item in result.items()}
        text.append("\n三个原生 kernel 交接合计（同 ACL 采集配置）")
        text.extend(f"  {mode} {total:.3f} µs" for mode, total in totals.items())
        text.append(f"  eager 无标→Graph 无标 {totals['graph_unmarked'] - totals['eager_unmarked']:+.3f} µs")
        text.append(f"  eager 无标→带标与源码诊断 {totals['eager_marked'] - totals['eager_unmarked']:+.3f} µs")
    host = json.loads((root / "eager_marked/msprof/host_submit.json").read_text())["spans"]
    text.append("\nHost monotonic clock (independent of CANN device axis)")
    for span in host:
        text.append(f"  {span['stage']} | {span['operation']} | "
                    f"{span['start_us']:.3f}→{span['end_us']:.3f} µs | {span['duration_us']:.3f} µs")
    for index in range(2, 11, 3):
        gap = host[index + 1]["start_us"] - host[index]["end_us"]
        text.append(f"  Host API gap {host[index]['stage']} → {host[index+1]['stage']}: {gap:.3f} µs")
    text.extend(terminal_lines(root, case["batch"], result["eager_marked"]["counts"]))
    marked_raw = root / "eager_marked"
    text.append(f"\nHost trace: {marked_raw / 'lifetch_host_submit_trace.json'}")
    text.append(f"Business trace: {marked_raw / 'lifetch_business_trace.json'}")
    marked_capture = result["eager_marked"]["capture"]
    text.append(f"Marked msprof: {marked_capture.get('trace') or marked_capture['raw'][0]}")
    text.append(f"Native paths and Graph stage summary: {root / 'handoff_summary.json'}")
    summary = "\n".join(text) + "\n"
    (root / "handoff_summary.txt").write_text(summary, encoding="utf-8")
    print(summary)
    if any(summary["native"]["status"] != "VERIFIED" for summary in result.values()):
        print("部分 ACL 原始导出缺少可归因任务，已保留原始数据和同臂 Graph 结果。")


def main():
    base = Path(os.environ.get("KVIP_A5_ROOT", "/home/w00568585/vLLM-DSA"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=("score_reassign_q1", "fixed_q1"), default="score_reassign_q1")
    parser.add_argument("--expected-head", default=os.environ.get("KVIP_MR44_EXPECTED_HEAD"))
    parser.add_argument("--kvaf-root", type=Path,
                        default=Path(os.environ.get("KVIP_KVAF_ROOT", base / "third_party/KVAF-unified-813f1750")))
    parser.add_argument("--kvaf-server", default=os.environ.get("KVIP_KVAF_SERVER", "127.0.0.1:28987"))
    parser.add_argument("--output", type=Path, default=base / "results/mr44-launch-detail")
    parser.add_argument("--device", type=int, default=int(os.environ.get("KVIP_A5_DEVICE", "0")))
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--timeout-seconds", type=int, default=2400)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--run-isolated", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.device < 0 or args.warmup < 0 or args.timeout_seconds <= 0:
        parser.error("invalid device/warmup/timeout")
    try:
        host, port = args.kvaf_server.rsplit(":", 1)
        if not host or not 0 < int(port) < 65536:
            raise ValueError
    except ValueError:
        parser.error("KVAF server must be HOST:PORT")
    if args.run_isolated:
        # execution.launch selects this tree's package for all child workers.
        sys.path.insert(0, str(REPO / "python"))
        run_case(args, args.run_isolated)
        return
    revision = git_head(REPO)
    if args.expected_head and revision != args.expected_head:
        parser.error(f"Expected MR44 {args.expected_head}, found {revision} at {REPO}")
    plan = dict(case_plan(args), revision=revision, graph_calls=1, modes=MODES,
                repo=str(REPO), kvaf_root=str(args.kvaf_root), kvaf_server=args.kvaf_server)
    if args.dry_run:
        print(json.dumps(plan, indent=2))
        return

    repo, kvaf = REPO, args.kvaf_root.resolve()
    if not kvaf.is_dir() or git_head(kvaf) != KVAF:
        parser.error(f"Expected built KVAF {KVAF} at {kvaf} (use --kvaf-root to override)")
    build = kvaf / "build-npu"
    for name in ("python/kvaf/__init__.py", "bin/kvaf_execute_batch_get_kernels.o",
                 "bin/kvaf_execute_batch_put_kernels.o", "CMakeCache.txt"):
        if not (build / name).is_file():
            parser.error(f"Missing {build / name}")
    cann = next((line.split("=", 1)[1] for line in (build / "CMakeCache.txt").read_text().splitlines()
                 if line.startswith("ASCEND_CANN_PACKAGE_PATH:") and "=" in line), "")
    env_file = Path(cann) / "set_env.sh"
    if not cann or not env_file.is_file():
        parser.error(f"Missing CANN environment from {build / 'CMakeCache.txt'}")
    args.output.mkdir(parents=True, exist_ok=True)
    root = Path(tempfile.mkdtemp(prefix=f"{args.arm}.", dir=args.output.resolve()))
    print(f"Run output: {root}", flush=True)
    checkout = root / "source"
    plan.update(kvaf_revision=KVAF, cann=cann, **patch_isolated_repo(repo, checkout, revision))
    write_json(root / "manifest.json", plan)
    command = [sys.executable, "-B", str(checkout / SUPPORT / "run_mr44_launch_detail_a5.py"),
               "--run-isolated", str(root), "--kvaf-root", str(kvaf), "--kvaf-server", args.kvaf_server,
               "--device", str(args.device), "--warmup", str(args.warmup), "--arm", args.arm,
               "--timeout-seconds", str(args.timeout_seconds)]
    subprocess.run(["bash", "-c", 'set -e; source "$1"; shift; exec "$@"',
                    "mr44-handoff", str(env_file), *command], check=True)


if __name__ == "__main__":
    main()
