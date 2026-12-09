# SPDX-License-Identifier: Apache-2.0
"""Perfetto business-event export."""

import json


DIAGNOSTIC_MARKER = "LIFETCH_MR55_V2_DIAGNOSTIC"


def write_json(path, value):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n",
                       encoding="utf-8")
    pending.replace(path)


class BusinessTrace:
    def __init__(self, arm, pid, ticks_per_us):
        self.pid = pid
        self.ticks_per_us = ticks_per_us
        self.events = [dict(ph="M", name="process_name", pid=pid, tid=0, args=dict(name=arm))]
        self.tracks = {}

    def span(self, track, name, start, stop, **args):
        if start < 0 or stop < start:
            raise ValueError(f"Invalid {name} span on {track}: {start} -> {stop}")
        if track not in self.tracks:
            tid = self.tracks[track] = len(self.tracks) + 1
            self.events.append(dict(ph="M", name="thread_name", pid=self.pid, tid=tid, args=dict(name=track)))
        event = dict(name=name, ph="X", cat="V2 business", pid=self.pid, tid=self.tracks[track],
                     ts=start / self.ticks_per_us, dur=(stop - start) / self.ticks_per_us,
                     args=dict(begin_tick=start, end_tick=stop, **args))
        if start == stop:
            del event["dur"]
            event.update(ph="i", s="t")
        self.events.append(event)
