# SPDX-License-Identifier: Apache-2.0
"""Decode the MR12-format source records from one checked MR49 replay."""

import ctypes
import math
import struct
from collections import defaultdict

from reporting import atomic_json


MAGIC = 0x4B56495054524331
VERSION = 1
LANES = 96
CAPACITY = 4096
HEADER_BYTES = LANE_BYTES = 128
EVENT = struct.Struct('<3Q8IQ')
WORKSPACE_OFFSET = 192
DEPENDENCY_ROWS = (0, 7, 15, 16, 23, 31)
TILE_MASK = (1 << 20) - 1
KERNELS = {
    16: {20: 'v9_li_kernel', 21: 'v9_li_kernel_1',
         22: 'v9_li_kernel_2', 23: 'v9_parallel_terminal'},
    32: {20: 'v9_li_large_hot', 21: 'v9_li_large_threshold_cold',
         22: 'v9_li_large_threshold_cold', 23: 'v9_parallel_terminal_large'},
}
STAGES = {20: 'Hot Score', 21: 'Resident threshold', 22: 'Cold Score + Service',
          23: 'Parallel Terminal'}

PHASES = {
    1: 'Kernel body', 2: 'Kernel setup',
    21: 'AIC QK matmul scan', 22: 'AIV Score and classify scan',
    23: 'Resident Top2048 and threshold', 25: 'Window advance and TopK publication',
    27: 'AIC tail dependency wait',
    150: 'Rotating Service', 151: 'Service predecessor wait',
    152: 'Service candidate union and dedup', 153: 'Prefetch descriptor preparation',
    154: 'Prefetch WQE submission', 155: 'Window per-Q TopK and classify',
    160: 'Terminal Top2048 and classify', 161: 'Resolve and dedup',
    162: 'Resolve capacity pass', 163: 'Publish output slots and logical IDs',
    164: 'Final Get WQE write', 165: 'Final Get doorbell',
    166: 'Persistent Index update', 167: 'Wait final Get CQ',
    168: 'Join prefetch CQ', 169: 'Request join and completion status',
    180: 'Wait for AIV credit', 181: 'K GM to L1 (MTE2)',
    182: 'Q GM to L1 (MTE2)', 183: 'L1 to L0A/L0B (MTE1)',
    184: 'MMAD issue', 185: 'Cube output issue (FIXP)', 186: 'Wait for FIXP output bank',
    188: 'Query weights and scales (MTE2)', 189: 'K scales (MTE2)',
    190: 'Wait for Cube result', 191: 'Score and classify VF',
    192: 'Score and progress writeback (MTE3)', 193: 'Wait for output bank',
    196: 'Resident threshold input (MTE2)', 197: 'Resident Top2048 VF',
    198: 'Resident threshold publication (MTE3)',
    200: 'Service window inputs (MTE2)', 201: 'Service window TopK VF',
    202: 'Service window publication (MTE3)', 203: 'Service candidate union VF',
    204: 'Prefetch descriptor WQE build VF', 205: 'Prefetch SQ write (MTE3)',
    206: 'Service candidate input (MTE2)',
    210: 'Terminal TopK input (MTE2)', 211: 'Terminal Top2048 VF',
    212: 'Terminal TopK scratch write (MTE3)', 213: 'Terminal resolve VF',
    214: 'Terminal output publication (MTE3)', 215: 'Terminal SQ write (MTE3)',
    216: 'Terminal Index update VF', 217: 'Terminal WQE build VF',
    223: 'Prefetch doorbell',
    226: 'Initialize pipeline events and credits', 227: 'Drain pipeline events and output banks',
    228: 'Destroy LI pipeline', 229: 'Clear Cold progress before Resident Top2048',
    230: 'Read resident thresholds into Cold UB', 232: 'Prepare Cold progress staging in UB',
    233: 'Publish final TopK generation and prepare Resolve', 234: 'Read LI shape and select split',
    235: 'Initialize local LI buffers', 236: 'Bind LI prefix and progress workspace',
    237: 'Wait for Score output banks to retire', 238: 'Resident minimum VF',
    239: 'Resident victim IDs (MTE2)', 240: 'Resident victim classify VF',
    241: 'Resident hit bitmap (MTE3)', 242: 'Publish initial window Top2048 state',
    243: 'Stage window state and ready cursors', 244: 'Drain and publish window state',
    245: 'Prepare LI per-query run info',
    250: 'Wait for request Threshold publication', 251: 'Wait for helper score suffix',
    252: 'Wait for sibling window TopK publication', 253: 'Publish Cold Score ready cursor',
    254: 'Stage published misses for Terminal', 255: 'Load published TopK and staged misses',
    256: 'AIV credit publication issue',
    257: 'Observe K at L0B via completion relay',
    258: 'Observe producer FIXP bank release',
    259: 'Observe AIV credit publication',
}


class BusinessTrace:
    """Bind the opt-in recorder only after graph capture and before one replay."""

    def __init__(self, state, *, dependency=False):
        self.state = state
        self.dependency = dependency
        self.workspace = state.forward.workspace
        probe = getattr(state.rotating.library, 'kvip_stage_trace_supported', None)
        if probe is None:
            raise RuntimeError('Rebuild LIFetch with KVIP_STAGE_TRACE=ON')
        probe.argtypes, probe.restype = [], ctypes.c_uint32
        if probe() != VERSION or self.workspace.numel() != 256:
            raise RuntimeError('Incompatible LIFetch business trace ABI')
        torch = state.torch
        size = HEADER_BYTES + LANES * (LANE_BYTES + CAPACITY * EVENT.size)
        self.buffer = torch.zeros(size, dtype=torch.uint8, device=state.device)
        header = struct.pack('<Q4IQ', MAGIC, VERSION, LANES, CAPACITY, EVENT.size, int(dependency))
        self.buffer[:len(header)].copy_(torch.tensor(list(header), dtype=torch.uint8, device=state.device))
        pointer = struct.pack('<Q', self.buffer.data_ptr())
        self.pointer = torch.tensor(list(pointer), dtype=torch.uint8, device=state.device)
        self.clock_mhz = state.forward.calibrate_counter_mhz()

    def attach(self):
        self.workspace[WORKSPACE_OFFSET:WORKSPACE_OFFSET + 8].copy_(self.pointer)

    def detach(self, stream):
        self.workspace[WORKSPACE_OFFSET:WORKSPACE_OFFSET + 8].zero_()
        stream.synchronize()

    def export(self, path):
        raw = self.buffer.cpu().numpy().tobytes()
        document = render(decode(raw), self.state.batch, self.clock_mhz, dependency=self.dependency)
        atomic_json(path, document)


def decode(raw):
    if len(raw) < HEADER_BYTES:
        raise ValueError('Missing LIFetch source trace header')
    magic, version, lanes, capacity, stride = struct.unpack_from('<Q4I', raw)
    if (magic, version, lanes, stride) != (MAGIC, VERSION, LANES, EVENT.size) or not 0 < capacity <= 65536:
        raise ValueError('Invalid LIFetch source trace header')
    lane_bytes = LANE_BYTES + capacity * EVENT.size
    if len(raw) != HEADER_BYTES + lanes * lane_bytes:
        raise ValueError('LIFetch source trace size differs from header')

    records = []
    for lane in range(lanes):
        base = HEADER_BYTES + lane * lane_bytes
        count, overflow = struct.unpack_from('<2I', raw, base)
        if overflow or count > capacity:
            raise ValueError(f'LIFetch source trace overflow on lane {lane}, capacity={capacity}')
        for slot in range(count):
            fields = EVENT.unpack_from(raw, base + LANE_BYTES + slot * EVENT.size)
            begin, end, core, kernel, phase, block, subblock, iteration, detail, complete, _, _ = fields
            if complete != 1 or begin <= 0 or end < begin or (phase == 1 and end == begin):
                raise ValueError(f'Incomplete source trace record at lane {lane}, slot {slot}')
            if kernel not in STAGES or phase not in PHASES or block != lane % 64:
                raise ValueError(f'Invalid source trace record at lane {lane}, kernel {kernel}, phase {phase}')
            records.append(dict(lane=lane, begin=begin, end=end, core=core, kernel=kernel, phase=phase,
                                block=block, subblock=subblock, iteration=iteration, detail=detail))
    if not records:
        raise ValueError('The device did not record LIFetch source scopes')
    return sorted(records, key=lambda row: (row['begin'], -row['end'], row['lane']))


def render(records, batch, clock_mhz, *, dependency=False):
    if batch not in KERNELS or not math.isfinite(clock_mhz) or clock_mhz <= 0:
        raise ValueError('Business trace requires BS16/32 and a calibrated counter clock')
    scopes = {(row['kernel'], row['phase'], row['lane'] >= 64) for row in records}
    expected = {(20, 21, True), (20, 22, False), (21, 23, False),
                (22, 21, True), (22, 22, False), (22, 25, False),
                (22, 150, False), (22, 151, False), (22, 155, False),
                (23, 160, False), (23, 161, False), (23, 166, False)}
    if expected - scopes:
        missing = ', '.join(f'{STAGES[kernel]}/{PHASES[phase]}' for kernel, phase, _ in sorted(expected - scopes))
        raise ValueError(f'BS{batch} missing source scopes: {missing}')
    for kernel, lane_count in ((20, 96), (21, 64), (22, 96), (23, 64)):
        lanes = {r['lane'] for r in records if r['kernel'] == kernel and r['phase'] == 1}
        if lanes != set(range(lane_count)):
            raise ValueError(f'BS{batch} incomplete {STAGES[kernel]} core coverage: {sorted(lanes)}')
    for kernel, phase in ((21, 23), (23, 161)):
        queries = sorted(r['detail'] for r in records if r['kernel'] == kernel and r['phase'] == phase)
        if queries != list(range(4 * batch)):
            raise ValueError(f'BS{batch} incomplete {PHASES[phase]} query coverage')

    origin = min(row['begin'] for row in records)
    trace = []
    counts = defaultdict(int)
    envelopes = {}

    def label(pid, tid, kind, name):
        trace.append(dict(name=kind, ph='M', pid=pid, tid=tid, args={'name': name}))

    def span(pid, tid, name, category, begin, end, args):
        trace.append(dict(name=name, ph='X', cat=category, pid=pid, tid=tid,
                          ts=(begin - origin) / clock_mhz, dur=(end - begin) / clock_mhz, args=args))

    label(0, 0, 'process_name', 'LIFetch business stage envelopes')
    label(1, 0, 'process_name', 'AIC source lanes')
    label(2, 0, 'process_name', 'AIV source lanes')
    label(3, 0, 'process_name', 'LIFetch business handoffs')
    known_lanes = set()
    for row in records:
        lane, kernel, phase = row['lane'], row['kernel'], row['phase']
        core_type = 'AIC' if lane >= 64 else 'AIV'
        pid = 1 if core_type == 'AIC' else 2
        if lane not in known_lanes:
            known_lanes.add(lane)
            label(pid, lane, 'thread_name', f'{core_type} lane {row["block"]}')
        entry = KERNELS[batch][kernel]
        args = dict(kernel_entry=entry, stage=STAGES[kernel], phase_id=phase,
                    block=row['block'], subblock=row['subblock'], raw_core_id=row['core'],
                    iteration=row['iteration'], detail=row['detail'],
                    begin_tick=row['begin'], end_tick=row['end'])
        name = PHASES[phase]
        if kernel == 22:
            args['window'] = row['iteration']
        if phase in (23, 155, 160, 161, 162, 163, 164, 165, 166, 167, 168, 169, 233):
            args['request'], query = divmod(row['detail'], 4)
            args['query'] = query + 1
        if phase in (21, 22):
            if batch == 32 and row['detail'] >= (1 << 20):
                name = f'{core_type} Score job (setup through credit drain)'
                args['request'] = row['detail'] >> 24
                args['first_tile'] = row['detail'] & TILE_MASK
            else:
                args['request'] = row['detail']
        if kernel == 22 and (180 <= phase <= 193 or 256 <= phase <= 259):
            detail = row['detail']
            tile = detail & TILE_MASK
            args['request'] = detail >> 24
            query = (detail >> 20) & 15
            if query != 15:
                args['query'] = query + 1
            if tile != TILE_MASK:
                args['tile'] = tile
        span(pid, lane, name, STAGES[kernel], row['begin'], row['end'], args)
        counts[f'{kernel}/{phase}'] += 1
        begin, end = envelopes.get(kernel, (row['begin'], row['end']))
        envelopes[kernel] = (min(begin, row['begin']), max(end, row['end']))

    for kernel, (begin, end) in sorted(envelopes.items()):
        label(0, kernel, 'thread_name', STAGES[kernel])
        span(0, kernel, STAGES[kernel], 'Recorded source envelope', begin, end,
             dict(kernel_entry=KERNELS[batch][kernel], begin_tick=begin, end_tick=end))

    if batch == 16:
        launches = [(STAGES[kernel], *envelopes[kernel]) for kernel in (20, 21, 22, 23)]
    else:
        li23 = envelopes[21], envelopes[22]
        launches = [(STAGES[20], *envelopes[20]),
                    ('LI23 (Threshold + Cold + Service)', min(r[0] for r in li23), max(r[1] for r in li23)),
                    (STAGES[23], *envelopes[23])]
    for index, (before, after) in enumerate(zip(launches, launches[1:])):
        left, _, begin = before
        right, end, _ = after
        name = f'{left} → {right}'
        label(3, index, 'thread_name', name)
        if end >= begin:
            span(3, index, name, 'Between recorded source envelopes', begin, end,
                 dict(begin_tick=begin, end_tick=end))

    metadata = dict(
        batch=batch, clock='AIC/AIV GetSystemCycle', counter_mhz=clock_mhz,
        source='MR49 native fused replay', sample_count=1, phase_counts=dict(counts),
        scope_semantics='Source scopes include existing waits and can overlap. MTE/VF labels describe '
                        'source issue or issue plus fence, not hardware busy intervals.',
        wide_semantics='BS32 Resident threshold and Cold Score + Service share the LI23 hardware launch.',
    )
    if dependency:
        metadata.update(qk_tile_dependency=True, dependency_rows=list(DEPENDENCY_ROWS),
                        dependency_scope_semantics='Source-ordered scalar observations are upper bounds. '
                        'They include queue/observation effects and are separate from clean timing. '
                        'K observation includes the MTE1 to MTE2 to scalar completion relay.')
    return dict(traceEvents=trace, displayTimeUnit='ms', metadata=metadata)
