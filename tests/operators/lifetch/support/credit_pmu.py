# SPDX-License-Identifier: Apache-2.0
"""Read the unique graph replay's BS32 LIFetch task PMU counters."""
from collections import defaultdict
import csv
from decimal import Decimal, InvalidOperation
import re


KERNELS = {
    "hot": "v9_li_large_hot",
    "li23": "v9_li_large_threshold_cold",
    "terminal": "v9_parallel_terminal_large",
}
KERNEL_SUFFIX = r"(?:_(?:mix_ai[cv]|ai[cv]|[0-9]+))*"
METRICS = (
    "aic_mac_ratio",
    "aic_mte1_ratio",
    "aic_mte2_ratio",
    "aic_fixpipe_ratio",
    "cube_utilization_pct",
)
NO_MODEL = (1 << 32) - 1


def column(name):
    return re.sub(r"[^a-z0-9]", "", name.lower())


def decimal_cell(row, key):
    try:
        value = Decimal((row.get(key) or "").strip())
    except InvalidOperation:
        return None
    return value if value.is_finite() else None


def integer_cell(row, key):
    value = (row.get(key) or "").strip()
    return int(value) if value.isascii() and value.isdecimal() else None


def bounded_metric(row, key):
    is_pct = key == "cube_utilization_pct"
    value = decimal_cell(row, column("cube_utilization" if is_pct else key))
    return value if value is not None and 0 <= value <= (100 if is_pct else 1) else None


def read_tasks(path):
    """Yield graph tasks from one export, keeping task identity and precision."""
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if rows.fieldnames is None:
            return
        rows.fieldnames = [column(name) for name in rows.fieldnames]
        for row in rows:
            name = (row.get("opname") or "").strip().lower()
            kind = next((kind for kind, kernel in KERNELS.items()
                         if re.fullmatch(kernel + KERNEL_SUFFIX, name)), None)
            if kind is None:
                continue
            model = integer_cell(row, "modelid")
            if model is None or model >= NO_MODEL:
                continue
            device = integer_cell(row, "deviceid")
            graph_stream = integer_cell(row, "streamid")
            task = integer_cell(row, "taskid")
            start = decimal_cell(row, "taskstarttimeus")
            duration = decimal_cell(row, "taskdurationus")
            counts = (integer_cell(row, "blocknum"), integer_cell(row, "mixblocknum"))
            metrics = tuple(bounded_metric(row, key) for key in METRICS)
            mac_time = decimal_cell(row, "aicmactimeus")
            aic_cycles = integer_cell(row, "aictotalcycles")
            yield (device, model, graph_stream), kind, (task, start, duration, counts, metrics, mac_time, aic_cycles)


def valid_triplet(address, tasks):
    if None in address or set(tasks) != set(KERNELS):
        return False
    identifiers, starts, lengths = zip(*(tasks[kind][:3] for kind in KERNELS))
    return (None not in identifiers and len(set(identifiers)) == len(KERNELS)
            and None not in lengths and all(length > 0 for length in lengths)
            and None not in starts and all(a < b for a, b in zip(starts, starts[1:])))


def read_graph_pmu(case):
    """Identify one ordered non-eager Hot, LI23, Terminal triplet.

    The model and stream IDs identify the source graph tasks in the CSV export.
    `graph_kernel_span_us` covers these three tasks and the intervening gaps.
    `aic_*_ratio` are fractions, and the two utilization fields are percentages.
    """
    paths = sorted((case / "msprof").rglob("op_summary_*.csv"))
    result = dict(status="missing_csv", kernels={}, pmu_available=False)
    if not paths:
        return result

    observed = set()
    candidates = set()
    try:
        for path in paths:
            groups = defaultdict(dict)
            for address, kind, task in read_tasks(path):
                observed.add((address, kind, task))
                if kind in groups[address] and groups[address][kind] != task:
                    return dict(result, status="ambiguous_graph")
                groups[address][kind] = task
            for address, tasks in groups.items():
                if valid_triplet(address, tasks):
                    candidates.add((address, tuple(tasks[kind] for kind in KERNELS)))
    except (OSError, UnicodeError, csv.Error):
        return dict(result, status="invalid_csv")

    if not candidates:
        return dict(result, status="incomplete_graph" if observed else "missing_graph")
    if len(candidates) != 1:
        return dict(result, status="ambiguous_graph")
    address, tasks = candidates.pop()
    if observed != {(address, kind, task) for kind, task in zip(KERNELS, tasks)}:
        return dict(result, status="ambiguous_graph")

    for kind, (task, _, duration, counts, metrics, mac_time, aic_cycles) in zip(KERNELS, tasks):
        mac_ratio, _, _, _, occupancy = metrics
        nominal_mac = None if mac_ratio is None or occupancy is None else mac_ratio * occupancy
        result["kernels"][kind] = dict(
            task_id=task, duration_us=float(duration), block_num=counts[0], mix_block_num=counts[1],
            aic_total_cycles=aic_cycles, aic_mac_time_us=None if mac_time is None else float(mac_time),
            nominal_wall_mac_pct=None if nominal_mac is None else float(nominal_mac),
            **{key: None if value is None else float(value) for key, value in zip(METRICS, metrics)},
        )
    device, model, graph_stream = address
    return dict(
        result, status="ok", device_id=device, model_id=model, stream_id=graph_stream,
        selection="unique_ordered_non_eager_triplet",
        graph_kernel_span_us=float(tasks[-1][1] + tasks[-1][2] - tasks[0][1]),
        pmu_available=result["kernels"]["li23"]["aic_mac_ratio"] is not None,
    )
