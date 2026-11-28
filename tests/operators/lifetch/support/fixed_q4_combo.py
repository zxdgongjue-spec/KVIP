# SPDX-License-Identifier: Apache-2.0
"""Opt-in binding for the fixed-score × last-window query experiment."""

import ctypes

import numpy as np

ARMS = {
    'p2_q4': (False, 1),
    'fixed_q4': (True, 1),
    'p2_q2': (False, 2),
    'fixed_q2': (True, 2),
    'p2_q1': (False, 4),
    'fixed_q1': (True, 4),
}
NATIVE_PRESSURE_ARMS = {
    'native': 'p2_q4',
    'native_last_q2': 'p2_q2',
    'native_last_q1': 'p2_q1',
    'native_last_q3_remap': 'p2_q1',
    'native_last_q_dynamic': 'p2_q1',
    'native_all_cold_q1': 'p2_q1',
    'native_all_windows_q1': 'p2_q1',
}
FIXED_PRESSURE_VARIANTS = {
    'cold_p2': (8, False),
    'cold_p4': (16, False),
    'overlap': (32, True),
    'combined': (16, True),
    'score_reassign': (32, False),
}
WINDOW_POLICIES = {'all_cold_q1': 'all_cold', 'all_windows_q1': 'all_windows',
                   'last_q3_remap': 'last_q3_remap', 'last_q_dynamic': 'last_q_dynamic'}
CREDIT_OFFSET = 224
SCRATCH_OFFSET = 232
WINDOW_POLICY_OFFSET = 240
SCORE_REASSIGN_OFFSET = 248
LINES = 5
LINE_BYTES = 128
DYNAMIC_AIVS = 64
DYNAMIC_REQUESTS_PER_GROUP = 2


def supports_pressure_arm(arm, mode):
    if mode in NATIVE_PRESSURE_ARMS:
        return arm == NATIVE_PRESSURE_ARMS[mode]
    if mode == 'score_matrix':
        return arm in ('fixed_q1', 'p2_q1')
    if mode == 'baseline':
        return arm in ('fixed_q4', 'fixed_q1')
    if mode == 'last_q2':
        return arm == 'fixed_q2'
    return arm == 'fixed_q1' and (mode in FIXED_PRESSURE_VARIANTS or mode in WINDOW_POLICIES)


def bind(state, arm, library, pressure_mode=None):
    fixed, workers = ARMS[arm]
    forward = state.forward
    shape = state.rotating.runtime_shape
    terminal = forward.terminal
    if workers == 2 and (shape.batch not in (8, 16) or shape.rounds != 4
                         or not supports_pressure_arm(arm, pressure_mode)):
        raise ValueError('Last-window Q2+Q2 requires a supported BS8/16 W4 staged route')
    if terminal is None or (fixed and terminal.fixed_score_ready is None):
        raise ValueError('Fixed-Q4 score groups are unavailable for this experimental shape')
    groups = terminal.fixed_score_ready.shape[0] // 2 if fixed else shape.liCores
    if not fixed:
        launch = state.rotating.library.kvip_parallel_tail_forward
        launch.argtypes = [ctypes.c_void_p] * 4
        launch.restype = ctypes.c_uint32
        forward.terminal_function = launch
    mode = (pressure_mode or '').removeprefix('native_')
    q_policy = WINDOW_POLICIES.get(mode, 'last') if workers == 4 else 'none'
    if workers == 2:
        q_policy = 'last_pair'
    if q_policy in ('last_q3_remap', 'last_q_dynamic'):
        if shape.batch != (8 if fixed else 16) or shape.rounds != 4 or groups != 32:
            raise ValueError('W3 Q scheduling requires BS8 Fixed P4 or BS16 native P2 with 32 MIX groups')
        if q_policy == 'last_q3_remap':
            workers = 4 if fixed else 3
    if workers > 1:
        layout = (shape.batch, LINES, LINE_BYTES)
        policy_mode = {'last': 0, 'all_cold': 1, 'all_windows': 2,
                       'last_pair': 3, 'last_q3_remap': 4, 'last_q_dynamic': 5}[q_policy]
        if q_policy in ('all_cold', 'all_windows'):
            epochs = shape.rounds - (q_policy == 'all_cold')
            layout = (epochs, *layout)
        elif q_policy == 'last_q_dynamic':
            lines = shape.batch * LINES + 2 * DYNAMIC_AIVS + shape.batch // DYNAMIC_REQUESTS_PER_GROUP
            layout = (lines, LINE_BYTES)
        scratch = state.torch.zeros(layout, dtype=state.torch.uint8, device=state.device)
        address = scratch.data_ptr()
        if not address or address % LINE_BYTES:
            raise ValueError('Window TopK mailbox requires aligned GM lines')
        pointer = np.asarray([address], dtype='<u8').view('u1')
        forward.workspace[SCRATCH_OFFSET:SCRATCH_OFFSET + 8].copy_(state.torch.from_numpy(pointer))
        if q_policy == 'last_q_dynamic':
            # The view also retains the allocation backing the scheduler mailboxes.
            scratch = scratch[:shape.batch * LINES].reshape(shape.batch, LINES, LINE_BYTES)
        forward.fixed_q4_window_scratch = scratch
        if policy_mode:
            option = np.asarray([policy_mode], dtype='<u8').view('u1')
            forward.workspace[WINDOW_POLICY_OFFSET:WINDOW_POLICY_OFFSET + 8].copy_(state.torch.from_numpy(option))
    route = dict(arm=arm, score_groups=groups, windows=shape.rounds, service_lanes=shape.serviceLanes,
                 q_workers=None if q_policy == 'last_q_dynamic' else workers,
                 q_policy=q_policy, library=str(library))
    if pressure_mode is not None and (
            shape.batch not in (1, 2, 4, 8, 16) or shape.rounds != (2 if shape.batch == 1 else 4)
            or not supports_pressure_arm(arm, pressure_mode)):
        raise ValueError('Unsupported staged A5 route or launch geometry')
    if pressure_mode == 'score_matrix':
        if fixed != (shape.batch <= 8):
            raise ValueError('Score matrix requires the original MR41 Hot launch width')
        cold_groups = terminal.enable_score_matrix()
        score_launch = state.rotating.library.kvip_lifetch_score_matrix_forward
        score_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        score_launch.restype = ctypes.c_uint32

        def launch(*args):
            return score_launch(*args, 0)

        def profile_launch(*args):
            return score_launch(*args, 1)

        forward.terminal_function = launch
        forward.pressure_profile_launcher = profile_launch
        route.update(pressure_mode=pressure_mode, cold_score_groups=cold_groups, deferred_credit=False,
                     fixed_score=True, score_reassign=shape.batch >= 4, native_hot=not fixed)
        forward.fixed_q4_pressure = route
    elif pressure_mode in NATIVE_PRESSURE_ARMS:
        profile = state.rotating.library.kvip_lifetch_native_small_profile_forward
        profile.argtypes = [ctypes.c_void_p] * 4
        profile.restype = ctypes.c_uint32
        forward.pressure_profile_launcher = profile
        route.update(pressure_mode=pressure_mode, cold_score_groups=groups, deferred_credit=False, fixed_score=False)
        forward.fixed_q4_pressure = route
    elif pressure_mode is not None:
        if pressure_mode in FIXED_PRESSURE_VARIANTS and (shape.batch != 4 or groups != 32):
            raise ValueError('Cold scheduling variants require BS4 with 32 Hot MIX groups')
        cold_groups, deferred = FIXED_PRESSURE_VARIANTS.get(pressure_mode, (groups, False))
        option = np.asarray([int(deferred)], dtype='<u8').view('u1')
        forward.workspace[CREDIT_OFFSET:CREDIT_OFFSET + 8].copy_(state.torch.from_numpy(option))
        score_reassign = pressure_mode == 'score_reassign'
        if score_reassign:
            option = np.asarray([1], dtype='<u8').view('u1')
            forward.workspace[SCORE_REASSIGN_OFFSET:SCORE_REASSIGN_OFFSET + 8].copy_(state.torch.from_numpy(option))
        pressure_launch = state.rotating.library.kvip_fixed_q4_pressure_forward
        pressure_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 2
        pressure_launch.restype = ctypes.c_uint32

        def launch(*args):
            return pressure_launch(*args, cold_groups, 0)

        def profile_launch(*args):
            return pressure_launch(*args, cold_groups, 1)

        forward.terminal_function = launch
        forward.pressure_profile_launcher = profile_launch
        route.update(pressure_mode=pressure_mode, cold_score_groups=cold_groups, deferred_credit=deferred,
                     fixed_score=True, score_reassign=score_reassign)
        forward.fixed_q4_pressure = route
    return route


def validate_query_join(forward):
    scratch = getattr(forward, 'fixed_q4_window_scratch', None)
    if scratch is not None:
        flags = scratch[..., 1:, :4].contiguous().cpu().numpy().view('<u4')
    else:
        scratch = getattr(getattr(forward, 'terminal', None), 'window_q1_scratch', None)
        if scratch is None:
            return
        flags = scratch[:, 1:, 0].cpu().numpy()
    if not np.all(flags == 1):
        raise RuntimeError('Fixed-Q4 window TopK replay did not publish all four query flags')
