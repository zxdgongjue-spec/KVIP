# SPDX-License-Identifier: Apache-2.0
"""Freeze a checked local capture's GET operands on the current card, after natural timings."""
import os
from pathlib import Path
from statistics import mean

import numpy as np


def verify_source(root, archived, live, *, machine_id=Path('/etc/machine-id'),
                  boot_id=Path('/proc/sys/kernel/random/boot_id')):
    # Archived user-space/physical addresses, timings, queue IDs and NUMA settings are never loaded.
    left = dict(archived)
    right = dict(live)
    source_card, current_card = left.pop('physical_npu'), right.pop('physical_npu')
    for data in (left, right):
        digest = data.pop('kvaf_get_kernel_sha256')
        if len(digest) != 64 or any(ch not in '0123456789abcdef' for ch in digest):
            raise ValueError('Invalid GET kernel fingerprint')
    current = Path(os.environ['BS20_TAIL_PAIR_ROOT'])
    for field, pinned in (('kvaf.txt', '813f1750a50b7e6c92d5f5397f2fbc05befef6da'),
                          ('kvaf_tree.txt', '1de18e8315137d7a0227c3ae4c82afd45b5fe743')):
        if any((base/field).read_text().strip() != pinned for base in (current, root)):
            raise ValueError(f'Portable journal and live replay require the same KVAF source ({field})')
    if left != right or left['batch'] != 20 or left['calls'] != 10 or left['warmup'] != 4:
        raise ValueError('Journal differs from this capture, donors, native revision, runtime or graph protocol')
    if not (right['protocol'] == 'ten_independent_states_one_graph_one_event_v1'
            and left['donor_rows'] == [*range(16), 2, 6, 10, 14]
            and right['host'] == os.uname().nodename and right['native'] == (root/'native.txt').read_text().strip()
            and str(source_card) == (root/'physical_npu.txt').read_text().strip()
            and str(current_card) == os.environ['PEER_PHYSICAL_NPU'] == os.environ['ASCEND_RT_VISIBLE_DEVICES']
            and (root/'bs20_score_donor_phase.txt').read_text().strip() == '2'
            and (root/'bs20_roster_arm.txt').read_text().strip() == 'fixed'):
        raise ValueError('Source or live physical card, capture mode or input revision does not match')
    for system, name in ((machine_id, 'machine_id.txt'), (boot_id, 'boot_id.txt')):
        local, remote = Path(system), root/name
        if local.is_file() and remote.is_file() and local.read_text().strip() and remote.read_text().strip():
            if local.read_text().strip() != remote.read_text().strip():
                raise ValueError(f'Journal came from a different machine ({name})')
            return source_card
    raise ValueError('Journal is missing the machine or boot identifier')


def guarded_arm(ex, torch, states, sequence, config, folder, args, oracle, counts, enabled):
    from bs20_combined_pair import arm_receipts
    from bs20_roster import ROLLING_SYMBOL
    from bs20_stage_candidate import attach, read_schedule
    from fixed_q4_packed_timing import profile_fixed_graph_batch
    from fixed_q4_packed_worker import FrozenPackedRound

    symbol, tail_id = attach(states, args.timed, 'fine_order', [counts] * 10, flow=enabled)
    frozen = FrozenPackedRound(states, sequence.inputs, oracle, True, roster_dir=folder)
    restore = frozen.reset

    def reset(state):
        restore(state)
        state._bs20_flow[1:].zero_()
        state._bs20_stage_guard[:, :, 2:].zero_()

    frozen.reset = reset
    packed = {}

    def profile(*args, **kwargs):
        result = profile_fixed_graph_batch(*args, **kwargs, batch=20, expected_li23=ROLLING_SYMBOL, expected_tail=symbol)
        packed.update(result['packed'])
        return result

    folder.mkdir(parents=True, exist_ok=True)
    result = ex.measure_replay_batch(torch, states, sequence, config, folder, fused=True, profile=profile, frozen=frozen)
    if result['correctness'] != 'PASS' or result['failures'] or len(frozen.traffic) != 10 or len(frozen.roster_checks) != 10:
        raise ValueError('Guarded ten-call packed graph did not retire or pass correctness')
    for state, call, receipt in zip(states, frozen.traffic, frozen.roster_checks, strict=True):
        if (not np.array_equal(call['row_query_final'], counts) or np.any(state._bs20_stage_guard.cpu().numpy()[:, :, 2])
                or not receipt['ordered']['ordered_prefetch_match'] or not receipt['ordered']['ordered_tail_source_match']):
            raise ValueError('Measured GETs differ from the input journal or final private-Q counts')
    schedules = [read_schedule(state, 'fine_order') for state in states]
    decisions, signatures = arm_receipts(states, frozen, schedules, enabled, 'guarded')
    record = {key: packed[key] for key in ('mean_us', 'p50_us', 'graph_protocol')}
    record.update(traffic={k: mean(call[k] for call in frozen.traffic) for k in ('prefetch', 'final')},
                  gate_receipt=decisions, tail_build_fingerprint=tail_id)
    return record, signatures


def measure_guarded(ex, torch_mod, states, sequence, config, directory, args, oracle, identity):
    source = os.environ.get('BS20_LIVE_GUARD_SOURCE') or os.environ.get('BS20_TAIL_PORTABLE_JOURNAL')
    if not source or not Path(source).exists():
        return dict(status='unavailable', reason='missing_local_input_journal', input_journal=source)
    from bs20_roster_replay import bind_ordered, reference
    from four_rank_controlled import validate_physical_operands
    from large_two_cold import build

    root = Path(source).resolve(strict=True)
    cell = root/f'g{args.group}/bs20/block1/fused'
    if not cell.exists():
        return dict(status='unavailable', reason='missing_local_journal_cell', input_journal=str(cell))
    archived, journal = reference(str(root), args.group)
    if (archived['large_window_policy'] != 'four-ranks' or archived['selection_oracle'] != 'captured_logical_scores'
            or archived['diagnostic_ranks']['ranks'] != [1024, 1568, 1792, 2048]):
        raise ValueError('Archived input journal does not belong to the checked four-window score policy')
    source_card = verify_source(root, archived['identity'], identity)
    if (len(states) != 10 or len({id(s) for s in states}) != 10 or len(sequence.rounds) != 1
            or config.mode != 'bench' or config.warmup != 4 or len(oracle) != 10
            or any(s.bs20_phase != i or s.large_window_launch.bs20_arm != 'rolling' or hasattr(s, 'bs20_reference')
                   or s.pages is not states[0].pages or s.lease is not states[0].lease for i, s in enumerate(states))):
        raise ValueError('Expected ten unguarded rolling states on the same local lease')
    validate_physical_operands(journal, sequence.inputs, states[0].pages)
    counts = np.array([[len(journal[f'r{r}_q{q}']) for q in range(4)] for r in range(20)], dtype=np.int32)
    if 'BS20_ROSTER_FIXED_ROOT' in os.environ:
        raise ValueError('Expected the natural graph to finish before binding the ordered journal')
    # Build and bind the guarded LI variant; a natural binary ignores the frozen inputs.
    os.environ['BS20_ROSTER_FIXED_ROOT'] = str(root)
    try:
        guarded = build(*states[0].large_window_build_args)
    finally:
        del os.environ['BS20_ROSTER_FIXED_ROOT']
    if (not getattr(guarded, 'frozen_guard_sha256', None) or guarded.bs20_arm != 'rolling'
            or guarded.source_fingerprint == states[0].large_window_launch.source_fingerprint):
        raise ValueError('Expected a dedicated guarded scoring kernel')
    # Natural timing retired with a modified Index. Restore target-local source addresses
    # before resolving the journal. All ordinary mutable inputs are restored again by
    # FrozenPackedRound before capture. Queue producer/consumer positions stay live.
    first_state = states[0]
    first_state.reset()
    for state in states[1:]:
        if state.logical_addresses is first_state.logical_addresses and state.initial is first_state.initial:
            state.storage.addresses[1:].copy_(first_state.storage.addresses[1:])
        else:
            state.reset()
    for state in states:
        state.large_window_launch = guarded
        bind_ordered(state, journal)
        state.bs20_reference = journal
    torch_mod.npu.current_stream(states[0].device).synchronize()

    result, work = {}, {}
    site = os.environ['BS20_TAIL_SITE']
    first = (site == 'B20') == (args.group in (7, 17))
    for enabled in (first, not first):
        label = 'flow_on' if enabled else 'flow_off'
        result[label], work[label] = guarded_arm(ex, torch_mod, states, sequence, config, Path(directory)/label,
                                                args, oracle, counts, enabled)
    off, on = result['flow_off'], result['flow_on']
    if (work['flow_on'] != work['flow_off'] or len(work['flow_off']) != 10
            or off['graph_protocol'] != on['graph_protocol'] or off['tail_build_fingerprint'] != on['tail_build_fingerprint']):
        raise ValueError('Guarded pair changed a route, ordered GET, source/destination address, private queue or graph protocol')
    return dict(**result, status='pass', correctness='PASS', flow_same_work_calls=10, input_journal=str(root),
                source_get_kernel_sha256=archived['identity']['kvaf_get_kernel_sha256'],
                local_get_kernel_sha256=identity['kvaf_get_kernel_sha256'],
                get_kernel_binary_match=archived['identity']['kvaf_get_kernel_sha256']==identity['kvaf_get_kernel_sha256'],
                journal_sha256=archived['bs20_journal_sha256'], source_card=source_card, physical_npu=identity['physical_npu'],
                li_build_fingerprint=guarded.source_fingerprint, tail_build_fingerprint=on['tail_build_fingerprint'],
                graph_protocol=on['graph_protocol'], flow_saved_us={k: off['mean_us'][k]-on['mean_us'][k]
                                                                   for k in ('graph', 'LI', 'tail')},
                get_control=dict(exact_window_calls=10, exact_per_Q_source_calls=10, identical_address_queue_calls=10))
