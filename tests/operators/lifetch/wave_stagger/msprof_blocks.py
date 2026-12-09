# SPDX-License-Identifier: Apache-2.0
"""Export measured AIC/AIV lifetimes from one MSTX-marked LIFetchV2 replay."""

from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
import json
import re
import sqlite3

from mr55_business_trace import DIAGNOSTIC_MARKER, write_json


KERNEL = re.compile(
    r"(?:Stream\s+\d+\s+)?lifetch_v2(?:_(?:wave_plan|joint_plan|terminal_trial))?"
    r"(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*",
    re.IGNORECASE,
)
ROLES = {0: "AIC", 1: "AIV"}
BLOCK_TRACKS = {f"{role} {end}": index for index, role in ROLES.items()
                for end in ("Earliest", "Latest")}
EXPECTED_CORES = {"AIC": 32, "AIV": 64}


def timestamp(value):
    try:
        value = Decimal(str(value))
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def native_events(path):
    document = json.loads(path.read_text(encoding="utf-8-sig"), parse_float=Decimal)
    return document["traceEvents"] if isinstance(document, dict) else document


def replay_bounds(profile):
    # Prefer CANN's device-side MSTX spans. The JSON exports can split the
    # marker and Block Detail events into different files in the same PROF.
    for path in sorted(profile.rglob("msprof_tx_*.csv")):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            reader.fieldnames = [re.sub("[^a-z0-9]", "", name.lower())
                                 for name in (reader.fieldnames or ())]
            for row in reader:
                if (row.get("message") or "").strip() == DIAGNOSTIC_MARKER:
                    start, end = (timestamp(row.get(key)) for key in
                                  ("devicestarttimeus", "deviceendtimeus"))
                    if start is not None and end is not None and 0 < start < end:
                        yield start, end


def block_anchors(events):
    tracks = {(e.get("pid"), e.get("tid")): e.get("args", {}).get("name", "")
              for e in events if e.get("ph") == "M" and e.get("name") == "thread_name"}
    for event in events:
        label = (event.get("name") or "").strip()
        if event.get("ph") != "X" or not KERNEL.fullmatch(label):
            continue
        role = BLOCK_TRACKS.get(tracks.get((event.get("pid"), event.get("tid"))))
        start = timestamp(event.get("ts"))
        args = event.get("args", {})
        values = [args.get(key) for key in ("Physic Stream Id", "Task Id", "Subtask Id", "Core Id")]
        batch = args.get("Batch Id")
        if (role is not None and start is not None and all(str(value).isdigit() for value in values)
                and (batch is None or str(batch).isdigit())):
            stream, task, subtask, core = map(int, values)
            yield start, (stream, task, subtask, None if batch is None else int(batch)), role, core, label


def diagnostic_task(profile, timelines):
    scopes = set(replay_bounds(profile))
    source = "device MSTX CSV"
    anchors = set()
    json_scopes = set()
    starts = defaultdict(set)
    finishes = defaultdict(set)
    for path in timelines:
        events = native_events(path)
        anchors.update(block_anchors(events))
        if not scopes:
            for event in events:
                name, phase = event.get("name"), event.get("ph")
                if phase == "X" and name == DIAGNOSTIC_MARKER:
                    start, duration = (timestamp(event.get(key)) for key in ("ts", "dur"))
                    if start is not None and duration is not None and duration > 0:
                        json_scopes.add((start, start + duration))
                if phase in ("b", "e") and name == DIAGNOSTIC_MARKER:
                    identifier = event.get("id2", event.get("id"))
                    stamp = timestamp(event.get("ts"))
                    if identifier is not None and stamp is not None:
                        key = (event.get("pid"), json.dumps(identifier, sort_keys=True))
                        (starts if phase == "b" else finishes)[key].add(stamp)
    if not scopes:
        for key in starts.keys() & finishes.keys():
            if len(starts[key]) != 1 or len(finishes[key]) != 1:
                raise ValueError(f"{profile}: ambiguous MSTX begin/end for {DIAGNOSTIC_MARKER}")
            begin, end = next(iter(starts[key])), next(iter(finishes[key]))
            if begin < end:
                json_scopes.add((begin, end))
        scopes = json_scopes
        source = "MSTX timeline"
    if not scopes:
        return None
    if len(scopes) != 1:
        raise ValueError(f"{profile}: expected exactly one {DIAGNOSTIC_MARKER} range")
    (begin, end), = scopes
    selected = sorted((anchor for anchor in anchors if begin <= anchor[0] < end), key=lambda a: a[0])
    launches = {(key[0], key[1], key[3] or 0) for _, key, _, _, _ in selected}
    if len(launches) != 1:
        raise ValueError(f"{profile}: expected one LIFetchV2 Block Detail task in the diagnostic range, "
                         f"got {len(launches)}")
    return selected, (begin, end), source


def block_rows(database, anchors, bounds):
    query = """SELECT start_time, duration, core_type, core_id FROM V6BlockPmu
               WHERE stream_id=? AND task_id=? AND subtask_id=? AND batch_id IS ?"""
    rows_by_key = {}
    try:
        with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as connection:
            for key in dict.fromkeys(anchor[1] for anchor in anchors):
                rows = set(connection.execute(query, key))
                if not rows and key[3] == 0:
                    # Some exports label nullable DB batch IDs as zero in the timeline.
                    rows = set(connection.execute(query, (*key[:3], None)))
                rows_by_key[key] = rows
    except sqlite3.Error as error:
        raise ValueError(f"{database}: unable to read per-core V6BlockPmu records: {error}") from error
    offsets = []
    for start, key, role, core, _ in anchors:
        matches = [timestamp(ns) for ns, _, r, c in rows_by_key[key] if (r, c) == (role, core)]
        if len(matches) != 1 or matches[0] is None:
            raise ValueError(f"{database}: ambiguous or missing Block Detail match for {key}, {role}/{core}")
        offsets.append(start - matches[0] / 1000)
    if max(offsets) - min(offsets) > Decimal("0.005"):
        raise ValueError(f"{database}: inconsistent Block Detail clock anchors")

    spans = set()
    for key, rows in rows_by_key.items():
        for ns, microseconds, role, core in rows:
            if role not in ROLES:
                continue
            start, duration = timestamp(ns), timestamp(microseconds)
            if start is None or duration is None or duration <= 0:
                raise ValueError(f"{database}: invalid lifetime for core {role}/{core}")
            spans.add((start / 1000, duration, ROLES[role], core, (*key[:3], key[3] or 0)))
    origin = min(span[0] for span in spans)
    if (origin + offsets[0] < bounds[0] - Decimal("0.005")
            or max(span[0] + span[1] for span in spans) + offsets[0] > bounds[1] + Decimal("0.005")):
        raise ValueError(f"{database}: hardware spans fall outside the diagnostic MSTX replay")
    return [dict(core_type=role, physical_core=core, start_us=float(start - origin),
                 duration_us=float(duration), stream=key[0], task=key[1], subtask=key[2], batch_id=key[3])
            for start, duration, role, core, key in sorted(spans, key=lambda s: (s[2], s[3], s[0], s[4]))]


def export_hardware(raw, output, business_replay):
    profiles = defaultdict(list)
    for path in sorted(raw.rglob("msprof_*.json")):
        profiles[path.parent.parent].append(path)
    candidates = []
    for profile, timelines in profiles.items():
        selected = diagnostic_task(profile, timelines)
        if selected is not None:
            candidates.append((profile, timelines, *selected))
    if len(candidates) != 1:
        raise ValueError(f"{raw}: expected one PROF with the marked V2 hardware task, got {len(candidates)}")
    profile, timelines, anchors, bounds, source = candidates[0]
    databases = sorted(profile.glob("device_*/sqlite/metric_summary.db"))
    if len(databases) != 1:
        raise ValueError(f"{profile}: expected one profiled device Block Detail database")
    database, = databases
    spans = block_rows(database, anchors, bounds)
    coverage = {role: len({row["physical_core"] for row in spans if row["core_type"] == role})
                for role in EXPECTED_CORES}
    output.mkdir(parents=True, exist_ok=True)
    trace = output / "v2_hardware_trace.json"
    csv_path = output / "v2_hardware_blocks.csv"
    result = dict(hardware_trace=str(trace), hardware_blocks=str(csv_path), observed_cores=coverage,
                  expected_cores=EXPECTED_CORES, coverage_complete=coverage == EXPECTED_CORES,
                  block_database=str(database), mstx_marker=DIAGNOSTIC_MARKER, marker_source=source,
                  profiled_business_counters=str(business_replay), msprof_timelines=list(map(str, timelines)),
                  op_summary=[str(path) for path in sorted(profile.rglob("op_summary_*.csv"))],
                  time_zero="first measured hardware block start in the marked replay",
                  scope="physical core task lifetime")
    pids = dict(AIC=1, AIV=2)
    events = [dict(ph="M", name="process_name", pid=pid, tid=0, args=dict(name=f"Hardware {role}"))
              for role, pid in pids.items()]
    for role, core in sorted({(row["core_type"], row["physical_core"]) for row in spans}):
        events.append(dict(ph="M", name="thread_name", pid=pids[role], tid=core,
                           args=dict(name=f"{role} physical core {core}")))
    for row in spans:
        events.append(dict(ph="X", cat="Measured core lifetime", name="LIFetchV2 block",
                           pid=pids[row["core_type"]], tid=row["physical_core"],
                           ts=row["start_us"], dur=row["duration_us"], args=row))
    with csv_path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(spans[0]))
        writer.writeheader()
        writer.writerows(spans)
    write_json(trace, dict(traceEvents=events, displayTimeUnit="us", metadata=result))
    return result
