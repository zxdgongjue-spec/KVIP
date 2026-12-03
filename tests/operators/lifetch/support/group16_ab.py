# SPDX-License-Identifier: Apache-2.0
"""Device-independent checks and stream scheduling for two distinct BS16 groups."""
from copy import copy
import ctypes
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
import sys

from main_split_ab import FIXTURE, checked, write_comparison

ARMS = ('native', 'group_window', 'group_exact')
OVERLAP = 'group_exact_overlap'
W0 = 'group_window_w0'
WINDOW_ARMS = ('group_window', W0)
PAIRS = {'w0': WINDOW_ARMS, 'overlap': ('group_exact', OVERLAP)}
REQUESTS = (tuple(range(16)), tuple(range(16, 32)))


def group_bindings(inputs, pages, logical_addresses):
    import numpy as np

    if inputs.geometry['batch'] != 32 or pages.identities != inputs.identities:
        raise ValueError('Grouping requires the original 32-request fixture and page table')
    first_pages, second_pages = pages.page_indices[:16], pages.page_indices[16:]
    if first_pages.shape != second_pages.shape or len(first_pages) != 16:
        raise ValueError('Incomplete DDR page table')
    if np.intersect1d(first_pages, second_pages).size:
        raise ValueError('Grouped benchmark requires disjoint DDR pages')
    groups = []
    for lo, hi in ((0, 16), (16, 32)):
        rows = slice(lo, hi)
        part = replace(inputs, geometry=dict(inputs.geometry, batch=16), **{
            key: getattr(inputs, key)[rows] for key in (
                'identities', 'logical_keys', 'logical_scales', 'query', 'weights', 'query_scale',
                'query_ends', 'tail_bounds', 'logical_address_valid', 'page_keys', 'captured_layout',
                'captured_hot_valid', 'captured_lru', 'logical_score_keys', 'logical_score_valid')
        })
        view = copy(pages)
        view.identities, view.geometry, view.page_indices = part.identities, part.geometry, pages.page_indices[rows]
        groups.append((part, view, logical_addresses[rows]))
    return groups


class ExactPipeline:
    """Only group 1's score runs off lease. Both Terminal launches queue in order."""

    def __init__(self, torch, states, transport):
        if not states or len(states) % 2 or any(
            s.forward.terminal is None or s.rotating.rounds or s.lease is not states[0].lease for s in states
        ):
            raise ValueError('Pipeline requires paired no-prefetch states and one KVAF lease')
        self.transport = transport
        self.compute = torch.npu.Stream(device=states[0].device)
        self.pairs = list(zip(states[::2], states[1::2]))
        self.events = [(torch.npu.Event(), torch.npu.Event()) for _ in self.pairs]
        self.launch = states[0].rotating.library.kvip_group16_exact_phase
        self.launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        self.launch.restype = ctypes.c_uint32

    def phase(self, state, stream, phase):
        forward = state.forward
        if phase and state.lease.check_stream().npu_stream != stream.npu_stream:
            raise RuntimeError('Terminal must use the active KVAF lease stream')
        result = self.launch(forward.bindings.data_ptr(), forward.terminal.workspace.data_ptr(),
                             stream.npu_stream, forward.shape_pointer, phase)
        if result:
            raise RuntimeError(f'Group16 exact phase {phase} launch failed: {result}')

    def __call__(self):
        for (first, second), (ready, scored) in zip(self.pairs, self.events):
            self.phase(first, self.transport, 0)
            ready.record(self.transport)
            self.compute.wait_event(ready)
            self.phase(second, self.compute, 0)
            scored.record(self.compute)
            self.phase(first, self.transport, 1)
            self.transport.wait_event(scored)
            self.phase(second, self.transport, 1)


def exact_overlap_invocations(accounting, calls):
    if 'error' in accounting:
        raise ValueError(f'Group16 profile could not isolate graph: {accounting}')
    groups = accounting['intervals_us']
    li, terminal = sorted(groups['li']), sorted(groups['topk_resolve_update'])
    if len(li) != 6 * calls or len(terminal) != 2 * calls:
        raise ValueError('Each BS32 pair must include exactly six LI and two Terminal kernels')
    samples = []
    prior_end = float('-inf')
    for i in range(calls):
        first, second = li[6*i:6*i+3], li[6*i+3:6*i+6]
        tail0, tail1 = terminal[2*i:2*i+2]
        if first[0][0] < prior_end or first[-1][1] > min(second[0][0], tail0[0]) or (
            max(second[-1][1], tail0[1]) > tail1[0]
        ):
            raise ValueError('Group16 profile violates the stream dependency order')
        stages = dict(terminal_us=sum(b - a for a, b in (tail0, tail1)),
                      group0_terminal_us=tail0[1] - tail0[0],
                      group1_li_us=sum(b - a for a, b in second))
        for key, (a, b), (c, d) in zip(('hot_us', 'threshold_us', 'cold_service_us'), first, second):
            stages[key] = (b - a) + (d - c)
        stages['group1_score_overlaps_group0_terminal_us'] = sum(
            max(0., min(end, tail0[1]) - max(start, tail0[0])) for start, end in second)
        samples.append(stages)
        prior_end = tail1[1]
    return dict(stages={key: mean(row[key] for row in samples) for key in samples[0]},
                samples=samples, accounting=accounting)


def initialize(case, mode, arm, device, kvaf_root, server):
    from workloads import configuration
    from reporting import atomic_json

    if arm not in (*ARMS[1:], OVERLAP, W0) or mode not in ('trace', 'timing'):
        raise ValueError(f'Unexpected grouped mode or route: {mode} {arm}')
    args = ['bench', '--batches', '16', '--device', device, '--kvaf-root', kvaf_root,
            '--kvaf-server', server, '--output', str(case),
            '--iterations', '2' if mode == 'trace' else '8', '--warmup', '0' if mode == 'trace' else '2']
    for key, value in FIXTURE.items():
        args.extend(('--' + key.replace('_', '-'), str(value)))
    config = vars(configuration(args)) | dict(bs32_split_baseline=mode, group16_arm=arm)
    if arm not in WINDOW_ARMS:
        config['intermediate_fetches'] = 0
    atomic_json(case / 'config.json', {key: str(value) if isinstance(value, Path) else value
                                       for key, value in config.items()})


def compare(output, mode, overlap, paths):
    arms = (*ARMS, OVERLAP) if overlap == 'true' else ARMS
    order = arms if mode == 'trace' else (*arms, *reversed(arms))
    if len(paths) != len(order):
        raise ValueError('Missing one or more Group16 measurements')
    legs = [checked(case, arm, mode, grouped=arm != 'native') for case, arm in zip(paths, order)]
    write_comparison(output, mode, legs, arms)


def compare_pair(output, mode, pair, paths):
    arms = PAIRS[pair]
    order = arms if mode == 'trace' else (*arms, *reversed(arms))
    if len(paths) != len(order):
        raise ValueError('Missing one or more Group16 pair measurements')
    legs = [checked(case, arm, mode, grouped=True) for case, arm in zip(paths, order)]
    write_comparison(output, mode, legs, arms, baseline_arm=arms[0])


if __name__ == '__main__':
    command, *args = sys.argv[1:]
    if command == 'init':
        case, *config = args
        initialize(Path(case), *config)
    elif command == 'compare':
        output, mode, overlap, *cases = args
        compare(Path(output), mode, overlap, list(map(Path, cases)))
    elif command == 'compare-pair':
        output, mode, pair, *cases = args
        compare_pair(Path(output), mode, pair, list(map(Path, cases)))
    else:
        raise SystemExit(f'Unknown command {command}')
