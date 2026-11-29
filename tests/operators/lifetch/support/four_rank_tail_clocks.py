# SPDX-License-Identifier: Apache-2.0
"""Isolated terminal diagnostic for the four-rank candidate. Timestamps are observed by the consuming AIV."""
import ctypes
import fcntl
import hashlib
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from b24_tail_archive import query_spans, require


def build_probe(repo, normal_library, sdk_build, soc):
    from kvip.runtime.build import build_failure, kvaf_build_paths
    cann, headers = kvaf_build_paths(sdk_build)
    op = repo / "csrc/operators/lightning_indexer_with_fetch"
    src = Path(__file__).with_name("terminal_batch_clock_native")
    digest = hashlib.sha256(normal_library.parent.name.encode())
    observe_windows = os.environ.get("BS20_WINDOW_CQ_PROBE") == "1"
    for file in sorted(src.iterdir()):
        if file.is_file() and (observe_windows or file.name not in ("window_ready.h","private_ready.h")):
            digest.update(file.read_bytes())
    if observe_windows:
        digest.update(Path(__file__).with_name("bs20_w3_probe.py").read_bytes())
    folder = normal_library.parent / ("terminal-private-clock-" + digest.hexdigest()[:16])
    folder.mkdir(exist_ok=True)
    library = folder / "libterminal_clock_bridge.so"
    log = folder / "build.log"
    with (folder / "build.lock").open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not library.is_file():
            with tempfile.TemporaryDirectory(dir=folder) as tmp, log.open("w") as output:
                stage = Path(tmp)
                for name in ("kernel.cpp", "bridge.cpp", "CMakeLists.txt"):
                    shutil.copyfile(src / name, stage / name)
                for name in ("row_kernel.h", "terminal_transport.h", "terminal_schedule.h"):
                    shutil.copyfile(op / "op_kernel/terminal" / name, stage / name)
                shutil.copyfile(op / "op_kernel/staged_fetch_worker.h", stage / "staged_fetch_worker.h")
                for command in (
                    ["patch", "--batch", "--fuzz=0", "-p1", "-i", str(src / "device-clock.patch")],
                    ["cmake", "-S", ".", "-B", "build", f"-DOP={op}", f"-DSOC_VERSION={soc}",
                     f"-DASCEND_CANN_PACKAGE_PATH={cann}", f"-DKVAF_INCLUDE={headers}"],
                    ["cmake", "--build", "build", "--target", "terminal_clock_bridge", "--parallel", "2"]
                ):
                    status = subprocess.run(command, cwd=stage, stdout=output, stderr=subprocess.STDOUT)
                    if status.returncode:
                        output.flush()
                        raise build_failure(log, "terminal batch clocks", status.returncode)
                    if command[0] == "patch" and observe_windows:
                        from bs20_w3_probe import instrument
                        instrument(stage, src)
                (stage / "build/libterminal_clock_bridge.so").replace(library)
    return ctypes.CDLL(str(library))


def expected_final_prefixes(own, total):
    if not own:
        return []
    ends = [(own * n + 15) // 16 for n in (1, 6, 11)] if total >= 256 and own > 1 else []
    return list(dict.fromkeys([*ends, own]))


def decode_team_assignments(stamps, records):
    """Decode the schedule recorded by all four Qs. Legacy probe words are zero."""
    if all(not any(t) for row in records for t in row):
        return None
    batch = len(stamps)
    versions = {team[0] for row in records for team in row}
    require(len(versions) == 1 and versions <= {1, 2}, "Invalid team clock schema version")
    assignments = []
    for row, teams in enumerate(records):
        _, team, previous = teams[0]
        require(all(candidate == teams[0] for candidate in teams), f"R{row}: Qs disagree on the actual team")
        require(1 <= team <= 16 and 0 <= previous <= batch,
                f"R{row}: invalid team clock record")
        assignments.append(dict(row=row, team=team-1, predecessor=previous-1 if previous else None))

    roots = [entry["team"] for entry in assignments if entry["predecessor"] is None]
    preceding = [entry["predecessor"] for entry in assignments if entry["predecessor"] is not None]
    require(sorted(roots) == list(range(16)) and len(set(preceding)) == len(preceding),
            "Expected one root per resident team and at most one successor per row")
    for entry in assignments:
        row, previous = entry["row"], entry["predecessor"]
        if previous is None:
            continue
        require(assignments[previous]["team"] == entry["team"]
                and max(t[10] for t in stamps[previous]) <= min(t[0] for t in stamps[row]),
                f"R{row}: predecessor's team or retirement time does not match")
    return assignments


def decode_prefetch(stamps, detail, mhz, window_events):
    """Attribute queue-order observations to windows only for one CQE per nonempty window."""
    if detail[0][0][5] != 2:
        return None
    if window_events is not None:
        require(len(window_events) == 4 and all(len(w) == len(stamps) for w in window_events),
                "Invalid four-window events for prefetch CQ mapping")
    out = []
    for row, (stamp, extra) in enumerate(zip(stamps, detail, strict=True)):
        q2 = stamp[1]
        pending, begin, end, polls, *cycles = extra[1][24:32]
        require(all(not any(extra[q][24:]) for q in (0, 2, 3)), f"R{row}: only Q2 may observe prefetch CQEs")
        require(0 <= pending <= 4 and q2[24] <= begin <= end <= q2[17] and polls >= pending,
                f"R{row}: invalid aggregate prefetch drain clocks or counts")
        observed = cycles[:pending]
        require(all(begin <= tick <= end for tick in observed) and observed == sorted(observed)
                and not any(cycles[pending:]), f"R{row}: invalid prefetch CQE clocks")
        windows = None
        reason = "missing_window_events"
        if window_events is not None:
            posts = []
            for epoch, events in enumerate(window_events):
                event = events[row]
                require(len(event) == 16 and event[2] >> 32 == epoch and event[3] == 1,
                        f"R{row} W{epoch}: incomplete or wrong prefetch event")
                if event[10]:
                    posts.append((epoch, event[10], event[11], event[12]))
            if len(posts) != pending:
                reason = "prefetch_CQE_count_differs_from_nonempty_windows"
            else:
                reason = "ordered_one_CQE_per_nonempty_window"
                windows = []
                for (epoch, tokens, first, last), tick in zip(posts, observed, strict=True):
                    if not 0 < first <= last <= begin:
                        first = last = None
                        reason = "ordered_one_CQE_per_nonempty_window_post_clocks_incomplete"
                    windows.append(dict(window=epoch, tokens=tokens, first_post=first, last_post=last,
                                        observed_cq=tick,
                                        first_post_to_observed_us=(tick-first)/mhz if first is not None else None))
        out.append(dict(row=row, pending_before_drain=pending, drain_begin=begin, drain_end=end, polls=polls,
                        drain_us=(end-begin)/mhz, prefetch_join_us=(q2[17]-q2[24])/mhz,
                        observed_cqe_cycles=observed, windows=windows, window_mapping=reason,
                        last_nonempty_window=windows[-1] if windows else None))
    return out


def decode(stamps, detail, mhz, window_events=None, final_observations=None):
    require(math.isfinite(mhz) and mhz > 0 and len(stamps) == len(detail), "Invalid clock calibration/shape")
    if final_observations is not None:
        require(len(final_observations) == len(stamps) and all(len(row) == 4 for row in final_observations),
                "Invalid private CQ observation shape")
    origin = min(q[0] for row in stamps for q in row)
    last_row, last_q = max(((r, q) for r in range(len(stamps)) for q in range(4)),
                           key=lambda x: stamps[x[0]][x[1]][10])
    out = []
    for r, (row, clocks) in enumerate(zip(stamps, detail)):
        require(len(row) == len(clocks) == 4, "Invalid Q geometry")
        total = sum(t[20] for t in row)
        for q, (t, extra) in enumerate(zip(row, clocks)):
            stages = query_spans(t, q)
            own = t[20]
            ends = expected_final_prefixes(own, total)
            require(len(extra) == 32 and extra[0] == len(ends) and extra[1:1+len(ends)] == ends,
                    f"R{r} Q{q+1}: evaluated prefix counts do not match")
            windows = []
            seen = None if final_observations is None else final_observations[r][q]
            if seen is not None:
                require(len(seen) == 32 and not any(seen[len(ends):]), f"R{r} Q{q+1}: stale private CQ clock")
            last = t[16]
            for b, end in enumerate(ends):
                at = extra[8+4*b:12+4*b]
                if not b:
                    at = [t[15], t[4], at[2], at[3]]
                require(at[0] <= at[1] <= at[2] <= at[3] <= t[24] and at[0] > 0
                        and (last <= at[0] if b else at[1] <= t[26] <= t[16] <= at[2]),
                        f"R{r} Q{q+1}: invalid Post/Index/CQ chronology")
                windows.append(dict(prefix_end=end, post_begin=at[0], post_end=at[1],
                                    drain_begin=at[2], drain_end=at[3]))
                if seen is not None:
                    require(at[2] <= seen[b] <= at[3], f"R{r} Q{q+1} batch{b+1}: private CQ observation outside drain")
                    windows[-1]["cq_observed"] = seen[b]
                last = at[3]
            out.append(dict(row=r, query=q+1, own=own, phases_us={k:v/mhz for k,v in stages.items()},
                       start_us=(t[0]-origin)/mhz, until_exit_us=(t[10]-origin)/mhz,
                       index_begin=t[26], index_end=t[16], batches=windows,
                       last_final_cq_to_exit_us=(t[10]-last)/mhz if windows else None))
    teams = decode_team_assignments(stamps, [[extra[5:8] for extra in row] for row in detail])
    return dict(last_row=last_row, last_q=last_q+1, qs=out, origin=origin,
                terminal_span_us=(stamps[last_row][last_q][10]-origin)/mhz, team_assignments=teams,
                prefetch_by_row=decode_prefetch(stamps, detail, mhz, window_events))


def attach_probe(state, repo, library=None):
    import torch
    launch = state.large_window_launch
    require(launch.window_policy == "four-ranks" and not launch.trace_only, "Expected original timed LI")
    lib = library
    if lib is None:
        # Only the primary state built the image. All nine replicas reuse that image and live lease.
        _, normal, sdk_build, soc, _ = state.large_window_build_args
        lib = build_probe(repo, normal, sdk_build, soc)
    tail = ctypes.cast(lib.kvip_test_terminal_clocks, ctypes.c_void_p)
    hot = ctypes.cast(state.rotating.library.aclrtlaunch_v9_li_large_hot, ctypes.c_void_p)
    fwd, terminal = state.forward, state.forward.terminal
    planes = 4 if os.environ.get("BS20_WINDOW_CQ_PROBE") == "1" else 3
    words = torch.zeros((planes, state.batch, 4, 32), dtype=torch.int64, device=state.device)
    pointer = torch.tensor(list(struct.pack("<Q", words.data_ptr())), dtype=torch.uint8, device=state.device)
    saved = fwd.terminal_function
    old_pointer = terminal.workspace[32:40].clone()
    require(int.from_bytes(bytes(old_pointer.cpu().tolist()), "little") == terminal.times.data_ptr(),
            "Unexpected terminal timing pointer")
    # These tensor handles stay live until the isolated diagnostic worker exits, including a quarantine path.
    state._terminal_probe = (words, lib, pointer, old_pointer, saved)
    fwd.events_src.fill_(-1)
    fwd.events_dst.fill_(-1)
    terminal.workspace[32:40].copy_(pointer)
    fwd.terminal_function = lambda a,b,s,shape: launch(a,b,s,shape,hot,tail)
    fwd.set_diagnostics(True)
    return lib


def restore_probe(state):
    _, _, _, old_pointer, saved = state._terminal_probe
    fwd = state.forward
    fwd.terminal_function = saved
    fwd.terminal.workspace[32:40].copy_(old_pointer)
    fwd.set_diagnostics(False)


def read_bound_probe(state, mhz, *, group=None, verbose=True, verify_index=True):
    from large_batch_pair import check_ordered_index

    words = state._terminal_probe[0]
    fwd = state.forward
    planes = words.cpu().tolist()
    stamps, detail, observed = planes[:3]
    window_events = state.rotating.events.cpu().numpy().view("<u8").tolist()
    standard = observed
    if len(planes) == 4:
        standard = [[row[:4] + [0]*5 + row[9:] for row in qs] for qs in observed]
    report = decode(stamps, detail, mhz, window_events, standard)
    if len(planes) == 4:
        from bs20_w3_probe import decode as decode_window_observations, private_evidence
        observation = decode_window_observations(planes[3], report)
        observation["private_first_CQ"] = private_evidence(observed,report,mhz)
        report["window_cq_at_first_final"] = observation
    if verify_index:
        check_ordered_index(state, state.initial.captured_layout, state.initial.captured_hot_valid)
    # The original Index journal separates initial window admissions from the final assignments.
    # Keep token/slot identities for later CPU comparisons of this specific diagnostic call.
    tokens = fwd.events_src.cpu().numpy()
    slots = fwd.events_dst.cpu().numpy()
    window_ends = state.rotating.rows[:, 9].cpu().tolist()
    journal_ends = state.rotating.change_count.cpu().tolist()
    final_assignments = [
        dict(tokens=tokens[i, first:end].tolist(), hot_slots=slots[i, first:end].tolist())
        for i, (first, end) in enumerate(zip(window_ends, journal_ends))
    ]
    if verbose:
        r, q = report["last_row"], report["last_q"]
        label = f"G{group} BS{state.batch}" if group is not None else f"BS{state.batch}"
        print(f"LAST_TEAM {label} row={r} Q={q} diagnostic_span_us={report['terminal_span_us']:.2f}")
        useful = [x for x in report["qs"] if x["batches"]]
        latest = max(useful, key=lambda x:x["batches"][-1]["drain_end"]) if useful else None
        for entry in report["qs"]:
            if entry["row"] != r and entry is not latest:
                continue
            spans = entry["batches"]
            drains = "/".join(f"{(c['drain_end']-c['drain_begin'])/mhz:.2f}" for c in spans) or "-"
            posts = "/".join(f"{(c['post_end']-report['origin'])/mhz:.2f}" for c in spans) or "-"
            after = entry["last_final_cq_to_exit_us"]
            print(f"BATCH_CLOCK {label} row={entry['row']} Q={entry['query']} final={entry['own']} "
                  f"post_end_from_first_entry_us={posts} Index_join_us={entry['phases_us']['Index_join']:.2f} "
                  f"drain_duration_us={drains} last_final_CQ_to_exit_us={after if after is None else round(after,2)}")
    return dict(clock_mhz=mhz, separate_terminal_query_stamps=stamps, prefix_clock_words=detail,
                separate_window_event_u64=window_events,
                decoded=report, final_index_assignments_by_row=final_assignments, ordered_Index_rows=state.batch)


def collect(state, directory, repo, *, group=None):
    # Keep the single-eager diagnostic entry point used by existing replays.
    mhz = state.forward.calibrate_counter_mhz()
    stream = state.torch.npu.current_stream(state.device)
    attach_probe(state, repo)
    stream.synchronize()
    state.forward()
    stream.synchronize()
    restore_probe(state)
    stream.synchronize()
    return read_bound_probe(state, mhz, group=group)
