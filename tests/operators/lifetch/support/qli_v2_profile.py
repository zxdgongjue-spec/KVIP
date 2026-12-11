# SPDX-License-Identifier: Apache-2.0
"""Attribute a separate ten-call serial replay to actual QuantLightningIndexerV2 tasks."""
from collections import defaultdict
from decimal import Decimal
import math
from pathlib import Path
import re
import tempfile

from performance import capture_graph_events, split_graph_invocations
from reporting import atomic_json

CALLS = 10
_SCOPE = "lifetch_measured_graph"
# CANN reports either operator names or compiled names with a hash and MIX suffix.
_SYMBOL = re.compile(
    r"(?:(?:aclnn_?)?(?:vllm_?ascend_?)?quant_?lightning_?indexer_?v2"
    r"|(?P<prepare>a5_?lidu_?fused_?batch_?get_?prepare_?mtp)"
    r"|(?P<fetch>kvaf_?execute_?batch_?get_?aiv_?kernel_?v3))"
    r"(?:_(?:[0-9a-f]+|(?:mix_)?ai[cv]))*", re.I)
_CONTROL = ("MODEL_", "NOTIFY", "EVENT", "MEMCPY", "MEMSET", "STREAM", "LABEL", "PROFILING")


def _stage(symbol):
    match = _SYMBOL.fullmatch(symbol)
    if not match:
        return None
    return {"prepare": "lidu_prepare", "fetch": "fetch", None: "li"}[match.lastgroup]


def _device_records(events):
    scopes = [e for e in events if e.get("ph") == "X" and e.get("name") == _SCOPE]
    if len(scopes) != 1:
        raise ValueError(f"Expected one serial replay scope, found {len(scopes)}")
    origin = Decimal(str(scopes[0]["ts"]))
    duration = Decimal(str(scopes[0]["dur"]))
    hardware = {e["pid"] for e in events if e.get("ph") == "M" and e.get("name") == "process_name"
                and (e.get("args") or {}).get("name") == "Ascend Hardware"}
    records = defaultdict(list)
    for event in events:
        if event.get("ph") != "X" or event is scopes[0]:
            continue
        category = (event.get("cat") or "").lower().replace("_", "").replace(" ", "")
        args = event.get("args") or {}
        task = str(args.get("Task Type", "")).upper()
        # Some trace exports omit cat for hardware. AICPU metadata is a device task.
        if "aicpu" not in category and any(x in category for x in ("cpu", "runtime", "python", "annotation")):
            continue
        if task.startswith(_CONTROL):
            continue
        if not ("kernel" in category or "aicpu" in category or event.get("pid") in hardware
                or task.startswith(("KERNEL", "MIX_AI", "AI_", "AIC", "AIV"))):
            continue
        start = Decimal(str(event["ts"])) - origin
        end = start + Decimal(str(event.get("dur", 0)))
        if end <= 0 or start >= duration:
            continue
        name = str(event.get("name", ""))
        stage = _stage(name)
        if stage is None:
            if "lightningindexer" in name.lower().replace("_", ""):
                raise ValueError(f"Expected a QuantLightningIndexerV2 task, found {name}")
            raise ValueError(f"Unattributed serial compute task: {name!r} ({task})")
        if "aicpu" in category or "AICPU" in task.replace("_", ""):
            raise ValueError(f"Unexpected AICPU task in serial graph: {name}")
        if not 0 <= start < end <= duration:
            raise ValueError(f"Incomplete serial device interval: {name}")
        stream = args.get("Physic Stream Id", args.get("Stream Id", event.get("tid")))
        identity = (event.get("pid"), stream, args.get("Task Id"))
        role = re.search(r"(?:^|_)(ai[cv])(?:_|$)", name.lower()) if stage == "li" else None
        engine = role.group(1) if role else {"MIX_AIC": "aic", "MIX_AIV": "aiv",
                                            "KERNEL_MIX_AIC": "aic", "KERNEL_MIX_AIV": "aiv"}.get(task)
        records[stage].append((float(start), float(end), engine, identity))
    return records


def _intervals(records, stage):
    launches = []
    for start, end, role, identity in sorted(records, key=lambda item: item[:2]):
        if launches and start < launches[-1][1]:
            first, last, other, task = launches[-1]
            if stage != "li" or {role, other} != {"aic", "aiv"} or None in identity or identity != task:
                raise ValueError(f"Ambiguous overlapping {stage} tasks")
            launches[-1] = (first, max(last, end), None, identity)
        else:
            launches.append((start, end, role, identity))
    if len(launches) != CALLS:
        raise ValueError(f"Expected {CALLS} serial {stage} launches, found {len(launches)}")
    return [(a, b) for a, b, _, _ in launches]


def decode_serial(events, event_us):
    """Require exactly ten LI-v2 → LIDU → GET chains. Metadata is prepared once outside the graph."""
    if not math.isfinite(event_us) or event_us <= 0:
        raise ValueError("Invalid serial graph event time")
    records = _device_records(events)
    intervals = {stage: _intervals(records[stage], stage) for stage in ("li", "lidu_prepare", "fetch")}
    fetch = intervals["fetch"]
    for i, (li, prep, get) in enumerate(zip(intervals["li"], intervals["lidu_prepare"], fetch)):
        if li[1] > prep[0] or prep[1] > get[0] or (i and fetch[i - 1][1] > li[0]):
            raise ValueError(f"Out-of-order LI-v2, LIDU or GET at call {i}")
    accounting = dict(intervals_us=intervals, event_us=event_us,
                      kernel_span_us=fetch[-1][1] - intervals["li"][0][0])
    result = split_graph_invocations(accounting, CALLS, serial=True)
    result["li_source"] = "QuantLightningIndexerV2"
    result["metadata_in_graph"] = False
    return result


def profile_serial(torch, graph, stream, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    directory = Path(tempfile.mkdtemp(prefix="profile-", dir=folder))
    events, _, event_us, trace = capture_graph_events(
        torch, graph, calls=CALLS, folder=directory, stream=stream)
    result = decode_serial(events, event_us)
    result["trace"] = str(trace)
    atomic_json(directory / "graph_profile.json", result)
    return result
