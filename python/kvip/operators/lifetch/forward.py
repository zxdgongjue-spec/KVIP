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
        small_window_queries_per_worker=None, score_reassign=None,
    ):
        """Bind the final-window route before graph capture.

        Supported fixed-Q4 batches 1–8 default to Q1 with Cold Score
        reassignment. Pass score_reassign=False to select plain Q1. The
        general window switch follows the small-batch capacity limit.
        Large-batch comparisons require an explicit window mode.
        """
        large_mode = large_window_queries_per_worker
        small_mode = small_window_queries_per_worker
        if score_reassign is not None and not isinstance(score_reassign, bool):
            raise ValueError("score_reassign must be a boolean or None")
        shape = getattr(rotating, "runtime_shape", None)
        active_aivs = 2 * getattr(shape, "aicCount", 0)
        default_q1 = default_window_q1(getattr(shape, "batch", 0), active_aivs)
        explicit_policy = large_mode is not None or small_mode is not None or score_reassign is True
        if window_q is None:
            switch = os.environ.get("KVIP_LIFETCH_WINDOW_Q")
            if switch not in (None, "0", "1"):
                raise ValueError("KVIP_LIFETCH_WINDOW_Q must be 0 or 1")
            window_q = switch != "0" and (default_q1 or explicit_policy)
        if not isinstance(window_q, bool):
            raise ValueError("window_q must be a boolean")
        if large_mode is not None and (type(large_mode) is not int or large_mode not in range(5) or not window_q):
            raise ValueError("An explicit large-window policy requires window_q and a mode in 0..4")
        if small_mode is not None and (type(small_mode) is not int or small_mode != 2
                                       or not window_q or large_mode is not None):
            raise ValueError("An explicit small-window policy requires window_q, width 2 and no large-window mode")
        if score_reassign and (not window_q or small_mode is not None or large_mode is not None):
            raise ValueError("Score reassignment requires the fixed small-batch Q1 route")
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
            launch, reassign = (None, False)
            if window_q:
                launch, reassign = self._window_q_route(
                    rotating, large_mode, small_mode, score_reassign, default_q1)
            self.terminal = TerminalLeaseBinding(rotating)
            if reassign:
                self.terminal.attach_workspace(self, score_reassign=True)
            else:
                self.terminal.attach_workspace(self)
            self.terminal_function = (
                rotating.library.kvip_fixed_q4_small_forward if self.terminal.fixed_score_ready is not None
                else rotating.library.kvip_parallel_tail_forward
            )
            self.terminal_function.argtypes = [ctypes.c_void_p] * 4
            self.terminal_function.restype = ctypes.c_uint32
            if launch is not None:
                self._bind_window_q(launch, large_mode, small_mode, reassign)
            rotating.parallel_terminal = self.terminal
        elif explicit_policy:
            raise ValueError("An explicit window policy requires a supported URMA terminal")

    def _window_q_route(self, rotating, large_mode, small_mode, score_reassign, default_q1):
        library = rotating.library
        if score_reassign is True:
            routes = (("kvip_fixed_q4_window_q1_reassign", True),)
        elif small_mode is not None:
            routes = (("kvip_fixed_q4_window_q2", False),)
        elif large_mode is not None:
            routes = (("kvip_large_window_final", False),)
        else:
            routes = (("kvip_fixed_q4_window_q1", False),)
            if score_reassign is None and default_q1:
                routes = (("kvip_fixed_q4_window_q1_reassign", True), *routes)
        for prefix, reassign in routes:
            supported = getattr(library, f"{prefix}_supported", None)
            launch = getattr(library, f"{prefix}_forward", None)
            if supported is None or launch is None:
                continue
            supported.argtypes = [ctypes.c_void_p]
            supported.restype = ctypes.c_uint32
            if supported(rotating.shape_pointer):
                return launch, reassign
        if large_mode is not None or small_mode is not None or score_reassign is True:
            raise ValueError("The explicit window policy is unavailable for this shape or bridge")
        return None, False

    def _bind_window_q(self, launch, large_mode, small_mode, score_reassign):
        large = large_mode is not None
        self.terminal.attach_window_q(large=large)
        launch.argtypes = [ctypes.c_void_p] * 4 + ([ctypes.c_uint32] if large else [])
        launch.restype = ctypes.c_uint32
        if large:
            self.terminal.large_window_queries_per_worker = large_mode

            def launch_with_mode(bindings, workspace, stream, shape):
                return launch(bindings, workspace, stream, shape, large_mode)

            self.terminal_function = launch_with_mode
        else:
            self.terminal.small_window_queries_per_worker = small_mode or 1
            self.terminal.score_reassign = score_reassign
            self.terminal_function = launch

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
