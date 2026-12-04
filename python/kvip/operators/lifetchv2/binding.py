# SPDX-License-Identifier: Apache-2.0
"""Owner-only LIFetch V2 launch.

This adapter deliberately keeps the V1 selector contract:

* ``arguments[9]`` points at the logical TopK output;
* ``locations`` points at the per-query slot output;
* ``__call__`` only enqueues the V2 kernel.

The production V2 kernel still owns its cache mapping and LRU scratch.  The
first integration uses private, contiguous mapping tables so it can run before
the service's owner-addressed output ABI is wired in.
"""

import ctypes

from kvip.runtime.loader import load_lifetch_library


class LIFetchV2Forward:
    """V2 has no separate V1 update kernel; the launch writes both outputs."""

    def __init__(self, rotating, update):
        self.rotating = rotating
        self.update = update

    def __call__(self):
        return self.rotating()


class LIFetchV2Binding:
    """Graph-safe V2 launch bound to the existing V1 selector buffers."""

    def __init__(
        self,
        torch,
        library,
        arguments,
        owner,
        *,
        batch,
        history,
        resident,
        selected,
        output_slots,
        aic_count=32,
        token_bytes=656,
        query_ends=None,
        addresses=None,
        tail_bounds=None,
        output_stride=None,
        scratch=None,
        **_,
    ):
        if not 1 <= batch <= 16:
            raise ValueError(f"LIFetchV2 supports BS1..16; received BS={batch}")
        if history % 128 or history > 524288:
            raise ValueError("LIFetchV2 history must be 128-aligned and <= 524288")
        if resident <= 0 or resident > 65536:
            raise ValueError("LIFetchV2 resident must be in 1..65536")
        if len(arguments) != 14:
            raise ValueError("LIFetchV2 requires the 14 V1 workspace arguments")

        self.torch, self.owner = torch, owner
        self.library = load_lifetch_library(library)
        self.device = arguments[0].device
        if self.device.type != "npu" or any(
            value.device != self.device or not value.is_contiguous() for value in arguments
        ):
            raise ValueError("LIFetchV2 requires contiguous V1 workspace buffers on one NPU")

        self.batch, self.history, self.resident = batch, history, resident
        self.aic_count = aic_count
        self.token_bytes = token_bytes
        self.output_stride = resident if output_stride is None else output_stride
        self.query_ends = query_ends
        self.addresses = addresses if addresses is not None else arguments[1]
        self.tail_bounds = (
            tail_bounds
            if tail_bounds is not None
            else torch.zeros((batch, 2), dtype=torch.int32, device=self.device)
        )
        self.selected = selected
        self.output_slots = output_slots
        self.locations = output_slots.view(batch, 4, 2048)

        self.query = arguments[0]
        self.key = arguments[1]
        self.weights = arguments[2]
        self.query_scale = arguments[3]
        self.key_scale = arguments[4]
        self.query_lengths = arguments[5]
        self.key_lengths = arguments[6]
        self.block_table = arguments[7]
        self.scores = torch.empty((batch, 4, history), dtype=torch.int16, device=self.device)
        self.ready = torch.empty((batch, 2 * aic_count, 16), dtype=torch.int64, device=self.device)

        # V2 owns these tables; start empty and reset a row when its request
        # changes.  That preserves cross-step hits without importing the
        # service's non-contiguous owner tables.
        self.mapping = torch.full((batch, history), -1, dtype=torch.int32, device=self.device)
        self.inverse = torch.full((batch, resident), -1, dtype=torch.int32, device=self.device)
        self.pending = torch.full((batch, history), -1, dtype=torch.int32, device=self.device)
        self.tokens = torch.empty((batch, 4, 2048), dtype=torch.int32, device=self.device)
        self.destinations = torch.empty_like(self.tokens)
        self.status = torch.zeros((batch, 32), dtype=torch.int32, device=self.device)
        self.misses = torch.zeros((batch, 32), dtype=torch.int32, device=self.device)
        self.post_state = torch.zeros((batch, 29, 32), dtype=torch.int32, device=self.device)

        lru = None if scratch is None else scratch.get("lru_slots")
        if lru is None:
            lru = torch.full((batch, 2048), -1, dtype=torch.int32, device=self.device)
        if lru.device != self.device or lru.dtype != torch.int32 or not lru.is_contiguous():
            raise ValueError("LIFetchV2 LRU candidates must be contiguous int32 on the NPU")
        self.lru = lru

        self.jettys, self.templates, self.post_aivs = owner.build_v2_args()
        self.arguments = tuple(arguments[:9]) + (selected,) + tuple(arguments[10:])
        self._requests = {}
        self._bind()
        launch = self.library.lifetch_v2_launch
        launch.argtypes = [ctypes.c_void_p] * 2 + [ctypes.c_uint32] * 5
        launch.restype = ctypes.c_int
        self.launch = launch

    def _bind(self):
        words = [
            self.query.data_ptr(),
            self.key.data_ptr(),
            self.weights.data_ptr(),
            self.query_scale.data_ptr(),
            self.key_scale.data_ptr(),
            self.query_lengths.data_ptr(),
            self.key_lengths.data_ptr(),
            self.block_table.data_ptr(),
            self.scores.data_ptr(),
            self.ready.data_ptr(),
            self.selected.data_ptr(),
            0 if self.query_ends is None else self.query_ends.data_ptr(),
            self.mapping.data_ptr(),
            self.lru.data_ptr(),
            self.pending.data_ptr(),
            self.tokens.data_ptr(),
            self.destinations.data_ptr(),
            self.output_slots.data_ptr(),
            self.status.data_ptr(),
            self.misses.data_ptr(),
            self.addresses.data_ptr(),
            self.inverse.data_ptr(),
            self.jettys.data_ptr(),
            0,
            self.post_state.data_ptr(),
            self.templates.data_ptr(),
            self.token_bytes | (self.output_stride << 32),
            self.resident | (self.lru.shape[1] << 32),
        ]
        if len(words) != 28:
            raise AssertionError(f"LIFetchV2 requires 28 ScoreBindings words, got {len(words)}")
        self.bindings = self.torch.tensor(words, dtype=self.torch.int64, device=self.device)

    def prepare_plans(self, plans):
        """Reset private mapping rows when a request reuses a graph row."""
        for row, plan in enumerate(plans):
            if row >= self.batch:
                break
            request = getattr(plan, "request", None)
            if self._requests.get(row) == request:
                continue
            self._requests[row] = request
            self.mapping[row].fill_(-1)
            self.inverse[row].fill_(-1)

    def __call__(self):
        stream = self.owner.lease.check_stream()
        result = self.launch(
            stream.npu_stream,
            self.bindings.data_ptr(),
            self.batch,
            self.batch,
            self.history,
            self.aic_count,
            self.post_aivs,
        )
        if result:
            raise RuntimeError(f"LIFetchV2 launch failed: {result}")
