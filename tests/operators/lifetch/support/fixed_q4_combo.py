# SPDX-License-Identifier: Apache-2.0
"""Opt-in binding for the fixed-score × last-window query experiment."""

import ctypes
import struct

import numpy as np

ARMS = {
    'p2_q4': (False, 1),
    'fixed_q4': (True, 1),
    'p2_q1': (False, 4),
    'fixed_q1': (True, 4),
}
NATIVE_PRESSURE_ARMS = {
    'native': 'p2_q4',
    'native_last_q1': 'p2_q1',
    'native_all_cold_q1': 'p2_q1',
    'native_all_windows_q1': 'p2_q1',
}
FIXED_PRESSURE_VARIANTS = {
    'cold_p2': (8, False),
    'cold_p4': (16, False),
    'overlap': (32, True),
    'combined': (16, True),
}
# ABI mode 3 selects two queries per AIV in the archived final-window launcher.
LARGE_WINDOW_MODES = {'large_native': (None, 2), 'large_deferred_q4': (4, 4),
                      'large_deferred_q2': (3, 2), 'large_deferred_q1': (1, 1)}
WINDOW_POLICIES = {'all_cold_q1': 'all_cold', 'all_windows_q1': 'all_windows'}
CREDIT_OFFSET = 224
SCRATCH_OFFSET = 232
WINDOW_POLICY_OFFSET = 240
LINES = 5
LINE_BYTES = 128


def supports_pressure_arm(arm, mode):
    if mode in LARGE_WINDOW_MODES:
        return arm == 'p2_q4'
    if mode in NATIVE_PRESSURE_ARMS:
        return arm == NATIVE_PRESSURE_ARMS[mode]
    if mode == 'baseline':
        return arm in ('fixed_q4', 'fixed_q1')
    return arm == 'fixed_q1' and (mode in FIXED_PRESSURE_VARIANTS or mode in WINDOW_POLICIES)


def bind_large_window(state, library, pressure_mode):
    shape = state.rotating.runtime_shape
    terminal = state.forward.terminal
    if (terminal is None or shape.batch not in (20, 24, 28, 30) or shape.rounds != 4
            or shape.liCores != 32 or shape.serviceLanes != shape.batch):
        raise ValueError('Large Q timing requires the native large W4 launch geometry')
    mode, width = LARGE_WINDOW_MODES[pressure_mode]
    native = state.rotating.library.kvip_parallel_tail_forward
    native.argtypes = [ctypes.c_void_p] * 4
    native.restype = ctypes.c_uint32
    state.forward.terminal_function = native
    if mode is not None:
        supported = state.rotating.library.kvip_large_window_final_supported
        supported.argtypes = [ctypes.POINTER(type(shape))]
        supported.restype = ctypes.c_uint32
        if not supported(ctypes.byref(shape)):
            raise ValueError('Deferred final window is unsupported by this bridge')
        scratch = state.torch.empty((shape.batch + 1, 5, 32), dtype=state.torch.int32, device=state.device)
        address = scratch.data_ptr()
        if not address or address % LINE_BYTES or terminal.workspace.numel() != 128:
            raise ValueError('Unexpected large final-window mailbox layout')
        offset = struct.calcsize('<6Q2I5Q')
        pointer = np.asarray([address], dtype='<u8').view('u1')
        terminal.workspace[offset:offset + 8].copy_(state.torch.from_numpy(pointer))
        state.forward.large_window_receipts = (scratch, shape.batch, width)
        launch = state.rotating.library.kvip_large_window_final_forward
        launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        launch.restype = ctypes.c_uint32

        def launch_with_policy(*args):
            return launch(*args, mode)

        state.forward.terminal_function = launch_with_policy
    return dict(arm='p2_q4', score_groups=32, cold_score_groups=32, windows=shape.rounds,
                service_lanes=shape.serviceLanes, q_workers=4 // width,
                q_policy='native' if mode is None else f'deferred_q{width}', library=str(library),
                pressure_mode=pressure_mode)



def bind(state, arm, library, pressure_mode=None):
    if pressure_mode in LARGE_WINDOW_MODES:
        return bind_large_window(state, library, pressure_mode)
    fixed, workers = ARMS[arm]
    forward = state.forward
    shape = state.rotating.runtime_shape
    terminal = forward.terminal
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
    if workers == 4:
        layout = (shape.batch, LINES, LINE_BYTES)
        policy_mode = {'last': 0, 'all_cold': 1, 'all_windows': 2}[q_policy]
        if policy_mode:
            epochs = shape.rounds - (q_policy == 'all_cold')
            layout = (epochs, *layout)
        scratch = state.torch.zeros(layout, dtype=state.torch.uint8, device=state.device)
        address = scratch.data_ptr()
        if not address or address % LINE_BYTES:
            raise ValueError('Q1 mailbox requires aligned GM lines')
        pointer = np.asarray([address], dtype='<u8').view('u1')
        forward.workspace[SCRATCH_OFFSET:SCRATCH_OFFSET + 8].copy_(state.torch.from_numpy(pointer))
        forward.fixed_q4_window_scratch = scratch
        if policy_mode:
            option = np.asarray([policy_mode], dtype='<u8').view('u1')
            forward.workspace[WINDOW_POLICY_OFFSET:WINDOW_POLICY_OFFSET + 8].copy_(state.torch.from_numpy(option))
    route = dict(arm=arm, score_groups=groups, windows=shape.rounds, service_lanes=shape.serviceLanes,
                 q_workers=workers, q_policy=q_policy, library=str(library))
    if pressure_mode is not None and (
            shape.batch not in (1, 2, 4, 8, 16) or shape.rounds != (2 if shape.batch == 1 else 4)
            or not supports_pressure_arm(arm, pressure_mode)):
        raise ValueError('Unsupported staged A5 route or launch geometry')
    if pressure_mode in NATIVE_PRESSURE_ARMS:
        profile = state.rotating.library.kvip_lifetch_native_small_profile_forward
        profile.argtypes = [ctypes.c_void_p] * 4
        profile.restype = ctypes.c_uint32
        forward.pressure_profile_launcher = profile
        route.update(pressure_mode=pressure_mode, cold_score_groups=groups, deferred_credit=False, fixed_score=False)
        forward.fixed_q4_pressure = route
    elif pressure_mode is not None:
        if pressure_mode in FIXED_PRESSURE_VARIANTS and (shape.batch != 4 or groups != 32):
            raise ValueError('Cold split and credit variants require BS4 with 32 Hot MIX groups')
        cold_groups, deferred = FIXED_PRESSURE_VARIANTS.get(pressure_mode, (groups, False))
        option = np.asarray([int(deferred)], dtype='<u8').view('u1')
        forward.workspace[CREDIT_OFFSET:CREDIT_OFFSET + 8].copy_(state.torch.from_numpy(option))
        pressure_launch = state.rotating.library.kvip_fixed_q4_pressure_forward
        pressure_launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32] * 2
        pressure_launch.restype = ctypes.c_uint32

        def launch(*args):
            return pressure_launch(*args, cold_groups, 0)

        def profile_launch(*args):
            return pressure_launch(*args, cold_groups, 1)

        forward.terminal_function = launch
        forward.pressure_profile_launcher = profile_launch
        route.update(pressure_mode=pressure_mode, cold_score_groups=cold_groups, deferred_credit=deferred, fixed_score=True)
        forward.fixed_q4_pressure = route
    return route


def validate_query_join(forward):
    scratch = getattr(forward, 'fixed_q4_window_scratch', None)
    if scratch is not None:
        flags = scratch[..., 1:, :4].contiguous().cpu().numpy().view('<u4')
        if not np.all(flags == 1):
            raise RuntimeError('Fixed-Q4 Q1 replay did not publish all four query flags')

    large = getattr(forward, 'large_window_receipts', None)
    if large is not None:
        receipts, batch, width = large
        data = receipts[:batch, 1:, :8].contiguous().cpu().numpy()
        team = 4 // width
        rows = np.arange(batch)[:, None] % (64 // team)
        blocks = rows * team + np.arange(4)[None, :] // width + 1
        if (not np.all(data[..., 0] == 1) or not np.all(data[..., 4] == width)
                or not np.array_equal(data[..., 5], blocks)
                or not np.all(data[..., 6] == 64) or not np.all(data[..., 7] == 1)):
            raise RuntimeError('Deferred final-window query receipts disagree with the requested AIV teams')
