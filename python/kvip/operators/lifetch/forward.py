# SPDX-License-Identifier: Apache-2.0
"""One public LIFetch pipeline for URMA and UBmem."""

import ctypes
import os

from kvip.operators.lifetch.terminal import TerminalLeaseBinding
from kvip.operators.lifetch.streaming import StreamingLIFetchForward


def default_window_q1(batch, active_aivs):
    # A request requires four simultaneous Q1 lanes. Use at most half
    # of the configured AIV slots for the default; the bridge checks shape support.
    return 0 < batch and 4 * batch <= active_aivs // 2


class LIFetchForward(StreamingLIFetchForward):
    def __init__(
        self, rotating, update, *, q_workers=2, window_q=None, large_window_queries_per_worker=None,
        small_window_queries_per_worker=None, score_reassign=False, early_window_q1_epoch=None,
    ):
        """Bind the final-window route before graph capture.

        Supported fixed-Q4 batches 1–8 default to Q1. BS16 and larger
        batches default to their native fused window path. Explicit mode
        overrides allow same-binary comparisons.
        """
        large_mode = large_window_queries_per_worker
        small_mode = small_window_queries_per_worker
        if not isinstance(score_reassign, bool):
            raise ValueError("score_reassign must be a boolean")
        early_q1 = early_window_q1_epoch is not None
        if early_q1 and (type(early_window_q1_epoch) is not int or early_window_q1_epoch not in (0, 1, 2)):
            raise ValueError("Early window Q1 epoch must be 0, 1 or 2")
        if window_q is None:
            switch = os.environ.get("KVIP_LIFETCH_WINDOW_Q")
            if switch is None:
                shape = getattr(rotating, "runtime_shape", None)
                # The current MIX launch supplies two AIV slots per configured group.
                active_aivs = 2 * getattr(shape, "aicCount", 0)
                window_q = (large_mode is not None or small_mode is not None or score_reassign or early_q1
                            or default_window_q1(getattr(shape, "batch", 0), active_aivs))
            elif switch in ("0", "1"):
                window_q = switch == "1"
            else:
                raise ValueError("KVIP_LIFETCH_WINDOW_Q must be 0 or 1")
        if not isinstance(window_q, bool):
            raise ValueError("window_q must be a boolean")
        if large_mode is not None and (type(large_mode) is not int or large_mode not in range(5) or not window_q):
            raise ValueError("An explicit large-window policy requires window_q and a mode in 0..4")
        if small_mode is not None and (type(small_mode) is not int or small_mode != 2
                                       or not window_q or large_mode is not None):
            raise ValueError("An explicit small-window policy requires window_q, width 2 and no large-window mode")
        if score_reassign and (not window_q or small_mode is not None or large_mode is not None):
            raise ValueError("Score reassignment requires the fixed small-batch Q1 route")
        if early_q1 and (not window_q or score_reassign or small_mode is not None or large_mode is not None):
            raise ValueError("Early window Q1 requires last-window Q1 and the original Score group count")
        parallel_terminal = False
        if not hasattr(rotating, "lease"):
            supported = rotating.library.kvip_parallel_tail_supported
            supported.argtypes, supported.restype = [ctypes.c_void_p], ctypes.c_uint32
            parallel_terminal = bool(supported(rotating.shape_pointer))
        super().__init__(
            rotating, update, rotating.torch, rotating.prefetch_limit, fused_final=True, q_workers=q_workers,
            parallel_terminal=parallel_terminal,
        )
        self.prepare_metadata = True
        self.ubmem_overlap_fetch = hasattr(rotating, "lease")
        self.parallel_finalize = True
        self.terminal = None
        self.set_options()
        if parallel_terminal:
            self.terminal = TerminalLeaseBinding(rotating)
            if score_reassign:
                self.terminal.attach_workspace(self, score_reassign=True)
            else:
                self.terminal.attach_workspace(self)
            self.terminal_function = (
                rotating.library.kvip_fixed_q4_small_forward if self.terminal.fixed_score_ready is not None
                else rotating.library.kvip_parallel_tail_forward
            )
            self.terminal_function.argtypes = [ctypes.c_void_p] * 4
            self.terminal_function.restype = ctypes.c_uint32
            if early_q1:
                self._bind_early_window_q1(rotating, early_window_q1_epoch)
            elif window_q:
                self._bind_window_q(rotating, large_mode, small_mode, score_reassign)
            rotating.parallel_terminal = self.terminal
        elif large_mode is not None or small_mode is not None or score_reassign or early_q1:
            raise ValueError("An explicit window policy requires a supported URMA terminal")

    def _bind_early_window_q1(self, rotating, epoch):
        supported = getattr(rotating.library, "kvip_fixed_q4_early_q1_supported", None)
        launch = getattr(rotating.library, "kvip_fixed_q4_early_q1_forward", None)
        if supported is None or launch is None:
            raise ValueError("The early window Q1 bridge is unavailable")
        supported.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        supported.restype = ctypes.c_uint32
        if not supported(rotating.shape_pointer, epoch):
            raise ValueError("Early window Q1 requires BS1 W0 or BS2 W1/W2 with the fixed Score route")
        self.terminal.attach_window_q(large=False)
        self.terminal.attach_early_window_q1(epoch)
        self.terminal.small_window_queries_per_worker = 1
        launch.argtypes = [ctypes.c_void_p] * 4 + [ctypes.c_uint32]
        launch.restype = ctypes.c_uint32

        def launch_early_window(bindings, workspace, stream, shape):
            return launch(bindings, workspace, stream, shape, epoch)

        self.terminal_function = launch_early_window

    def _bind_window_q(self, rotating, large_mode, small_mode, score_reassign):
        # Check the native capability at bind time. Bridges predating the
        # final-window interface and non-matching shapes keep the native route.
        library = rotating.library
        routes = ((True, "kvip_large_window_final"), (False, "kvip_fixed_q4_window_q1"))
        if score_reassign:
            routes = ((False, "kvip_fixed_q4_window_q1_reassign"),)
        elif small_mode is not None:
            routes = ((False, "kvip_fixed_q4_window_q2"),)
        elif large_mode is not None:
            routes = routes[:1]
        for large, prefix in routes:
            supported = getattr(library, f"{prefix}_supported", None)
            launch = getattr(library, f"{prefix}_forward", None)
            if supported is None or launch is None:
                continue
            supported.argtypes = [ctypes.c_void_p]
            supported.restype = ctypes.c_uint32
            if not supported(rotating.shape_pointer):
                continue
            self.terminal.attach_window_q(large=large)
            launch.argtypes = [ctypes.c_void_p] * 4 + ([ctypes.c_uint32] if large else [])
            launch.restype = ctypes.c_uint32
            if large:
                mode = 0 if large_mode is None else large_mode
                self.terminal.large_window_queries_per_worker = mode

                def launch_with_mode(bindings, workspace, stream, shape):
                    return launch(bindings, workspace, stream, shape, mode)

                self.terminal_function = launch_with_mode
            else:
                self.terminal.small_window_queries_per_worker = small_mode or 1
                self.terminal.score_reassign = score_reassign
                self.terminal_function = launch
            return
        if large_mode is not None or small_mode is not None or score_reassign:
            raise ValueError("The explicit window policy is unavailable for this shape or bridge")

    def __call__(self):
        if self.terminal is None:
            return super().__call__()
        stream = self.rotating.owner.lease.check_stream()
        result = self.terminal_function(
            self.bindings.data_ptr(), self.terminal.workspace.data_ptr(), stream.npu_stream, self.shape_pointer
        )
        if result:
            raise RuntimeError(f"LIFetch terminal launch failed: {result}")

    def set_options(self, *, diagnostics=False, deferred_fetch=False):
        terminal = getattr(self, "terminal", None)
        if terminal is not None and deferred_fetch:
            raise ValueError("Parallel terminal completes Fetch internally")
        super().set_options(diagnostics=diagnostics, deferred_fetch=deferred_fetch)
        if terminal is not None:
            value = self.torch.tensor(
                list(int(diagnostics).to_bytes(4, "little")), dtype=self.torch.uint8, device=self.rotating.device
            )
            terminal.workspace[52:56].copy_(value)
