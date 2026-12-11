# SPDX-License-Identifier: Apache-2.0
"""Native Ascend 950 LI v2, fixed BSND query/PA key geometry on the caller's NPU stream."""

import ctypes
import hashlib
import os
import platform
import time
from pathlib import Path

import numpy as np


class Tensor(ctypes.Structure):
    _fields_ = [
        ("data", ctypes.c_void_p),
        ("dims", ctypes.c_int64 * 4),
        ("rank", ctypes.c_int32),
        ("kind", ctypes.c_int32),
    ]


def _bind(library, name, inputs, result):
    f = getattr(library, "cacheos_li2_" + name)
    f.argtypes, f.restype = inputs, result
    return f


def _digest(path):
    with Path(path).open("rb") as f:
        digest = hashlib.sha256()
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Provider:
    def __init__(self, torch, library, cann):
        self.torch = torch
        self.path = Path(library).resolve(strict=True)
        self.library = ctypes.CDLL(str(self.path))
        sdk = Path(cann).resolve(strict=True)
        explicit = os.environ.get("CACHEOS_LI_V2_OPAPI")
        candidates = [Path(explicit)] if explicit else [
            base / name for name in ("libopapi_transformer.so", "libopapi.so")
            for base in (sdk / (platform.machine() + "-linux/lib64"), sdk / "lib64")]
        ptr = ctypes.c_void_p
        self.error = _bind(self.library, "error", [], ctypes.c_char_p)
        load = _bind(self.library, "load", [ctypes.c_char_p], ctypes.c_int)
        errors = []
        for provider in dict.fromkeys(p.resolve() for p in candidates):
            if not provider.is_file():
                errors.append(f"missing {provider}")
            elif load(os.fsencode(provider)) == 0:
                break
            else:
                errors.append(self.error().decode(errors="replace"))
        else:
            raise RuntimeError("CANN QuantLightningIndexerV2 + Metadata are required. "
                               "No V1 fallback. " + " | ".join(errors))
        source = _bind(self.library, "symbol_file", [ctypes.c_int], ctypes.c_char_p)
        self.symbol_paths = {}
        for phase, name in enumerate(("index", "metadata")):
            address = source(phase)
            if not address:
                raise RuntimeError("LI v2 entry point not resolved: " + name)
            self.symbol_paths[name] = str(Path(os.fsdecode(address)).resolve(strict=True))
        self.prepare = _bind(
            self.library,
            "prepare",
            [
                ctypes.c_int,
                ctypes.POINTER(Tensor),
                ctypes.c_size_t,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.c_int64,
                ctypes.POINTER(ctypes.c_uint64),
                ctypes.POINTER(ptr),
            ],
            ctypes.c_int,
        )
        self.submit = _bind(self.library, "launch", [ptr, ptr, ctypes.c_uint64, ptr], ctypes.c_int)
        self.discard = _bind(self.library, "discard", [ptr], None)
        self.kinds = {torch.float8_e4m3fn: 0, torch.float32: 1, torch.int32: 2, torch.bfloat16: 3}
        self.workspaces = {}

    def check(self, rc):
        if rc:
            raise RuntimeError("LI v2 SDK: " + self.error().decode(errors="replace"))

    def call(self, phase, batch, history, mask, tensors):
        torch = self.torch
        device = tensors[0].device
        desc = []
        for x in tensors:
            if (
                x.device != device
                or device.type != "npu"
                or not x.is_contiguous()
                or x.ndim not in (1, 2, 3, 4)
                or x.dtype not in self.kinds
            ):
                raise ValueError("LI v2 requires dense typed tensors on the same NPU")
            desc.append(Tensor(x.data_ptr(), (ctypes.c_int64 * 4)(*x.shape), x.ndim, self.kinds[x.dtype]))
        size, request = ctypes.c_uint64(), ctypes.c_void_p()
        self.check(
            self.prepare(
                phase,
                (Tensor * len(desc))(*desc),
                len(desc),
                batch,
                history,
                mask,
                ctypes.byref(size),
                ctypes.byref(request),
            )
        )
        try:
            # All variants use one device and stream at a time; the captured
            # graphs and their workspaces remain strongly owned until last sync.
            key = (phase, size.value)
            if size.value and key not in self.workspaces:
                self.workspaces[key] = torch.empty(size.value, dtype=torch.uint8, device=device)
            address = self.workspaces[key].data_ptr() if size.value else None
            stream = torch.npu.current_stream(device).npu_stream
        except BaseException:
            self.discard(request)
            raise
        self.check(self.submit(request, address, size.value, stream))


def provider_for_run(torch):
    return Provider(torch, os.environ["CACHEOS_LI_V2_BRIDGE"], os.environ["CACHEOS_LI_V2_CANN"])


class PackedLI:
    """Reuse read-only scheduling metadata only within one immutable Q4 cohort."""

    def __init__(self, torch, fixture, ends, history, calls, provider, *, shared_pages=False, ragged=False):
        q, k, blocks = (fixture[name] for name in ("query", "key", "block_table"))
        qlen, klen = fixture["li_query_lengths"], fixture["actual_key"]
        w, qs, ks = (fixture["native_inputs"][name] for name in ("weights", "query_scale", "key_scale"))
        batch = q.shape[0]
        pages = history // 128
        keys = klen.cpu().numpy()
        used_pages = (keys.astype(np.int64) + 127) // 128
        if ragged and (shared_pages or fixture["sparse_mode"] != 3):
            raise ValueError("Ragged Q4 requires causal masking and independent physical pages")
        storage_pages = int(used_pages.sum()) if ragged else (pages if shared_pages else batch * pages)
        if not (1 <= batch <= 32 and history % 128 == 0 and history >= 2048 and calls == 10):
            raise ValueError("Unsupported Q4 geometry or graph length")
        for label, tensor, shape, dtype in (
            ("query", q, (batch, 4, 32, 128), torch.float8_e4m3fn),
            ("key", k, (storage_pages, 128, 1, 128), torch.float8_e4m3fn),
            ("weights", w, (batch, 4, 32), torch.bfloat16),
            ("query_scale", qs, (batch, 4, 32), torch.float32),
            ("key_scale", ks, (storage_pages, 128, 1), torch.float32),
            ("block_table", blocks, (batch, pages), torch.int32),
            ("li_query_lengths", qlen, (batch,), torch.int32),
            ("actual_key", klen, (batch,), torch.int32),
        ):
            if (tensor.shape != shape or tensor.dtype != dtype or tensor.device != q.device
                    or not tensor.is_contiguous()):
                raise ValueError(f"Invalid LI-v2 {label}: {tensor.shape}, {tensor.dtype}, {tensor.device}")
        page_ids = blocks.cpu().numpy()
        self.mask = fixture["sparse_mode"]
        if shared_pages:
            # PR55 synthetic uses one full-length K history shared in logical order.
            if self.mask != 0 or not np.all(klen.cpu().numpy() == history):
                raise ValueError("Shared synthetic K requires full, unmasked histories")
            if not np.array_equal(page_ids, np.broadcast_to(np.arange(pages), (batch, pages))):
                raise ValueError("Invalid shared synthetic K page table")
        elif ragged:
            live_pages = np.concatenate([row[:n] for row, n in zip(page_ids, used_pages)])
            if not np.array_equal(np.sort(live_pages), np.arange(storage_pages)):
                raise ValueError("Invalid or shared physical page in ragged Q4 replay")
        elif not np.array_equal(np.sort(page_ids.ravel()), np.arange(storage_pages)):
            raise ValueError("Invalid or shared physical page in dense Q4 replay")
        # BSND takes lengths per row. Only LIDU uses cumulative query offsets.
        expected = keys[:, None] + (np.arange(-3, 1) if self.mask == 3 else np.zeros(4, dtype=int))
        if (self.mask not in (0, 3) or qlen.cpu().tolist() != [4] * batch
                or not np.array_equal(ends, expected) or np.min(expected) < (1 if ragged else 2048)
                or np.max(expected) > history):
            raise ValueError("LI-v2 lengths or mask would change visible Q4 tokens")
        self.provider, self.batch, self.history = provider, batch, history
        self.meta = torch.empty(1024, dtype=torch.int32, device=q.device)
        # Explicit zero remainder keeps compatibility with early CANN 9.2 hosts.
        self.remainders = torch.zeros_like(klen)
        # FP8 mode takes FP32 weights. Widen the fixed BF16 inputs losslessly.
        self.operands = (q, k, w.float(), qs, ks, qlen, klen, blocks, self.meta)
        self.indices = torch.full((calls, batch, 4, 1, 2048), -1, dtype=torch.int32, device=q.device)
        self.values = torch.empty(0, dtype=torch.bfloat16, device=q.device)
        self.outputs = [(t, t.view(batch * 4, 1, 2048)) for t in self.indices.unbind(0)]
        if q.device.type == "npu":
            torch.npu.current_stream(q.device).synchronize()
        start = time.perf_counter_ns()
        provider.call(1, batch, history, self.mask, (qlen, klen, self.remainders, self.meta))
        if q.device.type == "npu":
            torch.npu.current_stream(q.device).synchronize()
        self.metadata_setup_wall_us = (time.perf_counter_ns() - start) / 1000

    def launch(self, i):
        out, selected = self.outputs[i]
        self.provider.call(0, self.batch, self.history, self.mask, (*self.operands, out, self.values))
        return selected

    def receipt(self):
        path = self.provider.symbol_paths["index"]
        return dict(serial_li_version="QuantLightningIndexerV2", metadata_policy="fixed_cohort",
                    metadata_setup_wall_us=self.metadata_setup_wall_us,
                    li_v2_provider=path, li_v2_provider_sha256=_digest(path),
                    li_v2_metadata_provider=self.provider.symbol_paths["metadata"],
                    li_v2_mask=self.mask, actual_key=self.operands[6].cpu().tolist())


def _shared_history(value):
    history = int(value)
    if not 2048 <= history <= 524288 or history % 128:
        raise ValueError("Shared smoke history must be 128-aligned in [2048, 524288]")
    return history


def smoke_fixture(torch, device, *, shared_pages=False, history=None):
    weights = torch.zeros((2, 4, 32), dtype=torch.bfloat16)
    weights[:, :, 31] = 1
    expected = np.empty((2, 4, 2048), np.int32)
    expected[:, :, :2047] = np.arange(2047)
    if shared_pages:
        # Each Q must admit the last token. A causal mask hides it from Q1..3.
        history = 131072 if history is None else _shared_history(history)
        pages = history // 128
        ends = np.full((2, 4), history, dtype=np.int32)
        blocks = torch.arange(pages, dtype=torch.int32).expand(2, -1).contiguous()
        scales = torch.ones((1, history), dtype=torch.float32)
        scales[:, :2047] = 64
        scales[:, -1] = 32
        expected[:, :, -1] = history - 1
    else:
        # Each causal Q admits one new high score. Reverse physical page order.
        if history is not None:
            raise ValueError("Custom histories require shared pages")
        history = 131328
        pages = history // 128
        ends = np.array([[130276], [130165]], np.int32) + np.arange(-3, 1, dtype=np.int32)
        blocks = torch.arange(2 * pages, dtype=torch.int32).flip(0).reshape(2, pages)
        scales = torch.ones((2, history), dtype=torch.float32)
        scales[:, :2047] = 64
        for row, lengths in enumerate(ends):
            scales[row, lengths[0]-1:lengths[-1]+1] = torch.tensor([2., 4., 8., 16., 32.])
            expected[row, :, -1] = lengths - 1
    # E4M3FN bit representation of +1. Avoid device-side FP8 constructors.
    def ones(shape):
        return torch.full(shape, 0x38, dtype=torch.uint8).to(device).view(torch.float8_e4m3fn)
    return dict(query=ones((2, 4, 32, 128)), key=ones((pages if shared_pages else 2 * pages, 128, 1, 128)),
                block_table=blocks.to(device), sparse_mode=0 if shared_pages else 3,
                li_query_lengths=torch.tensor([4, 4], dtype=torch.int32, device=device),
                actual_key=torch.from_numpy(ends[:, -1].copy()).to(device),
                native_inputs=dict(weights=weights.to(device), query_scale=torch.ones_like(
                    weights, dtype=torch.float32).to(device),
                    key_scale=scales.reshape(-1, 128, 1).to(device) if shared_pages else
                    scales.reshape(-1, 128, 1).flip(0).to(device))), ends, history, expected


def smoke(*, shared_pages=False, history=None):
    import torch
    import torch_npu  # noqa: F401
    if os.environ.get("TASK_QUEUE_ENABLE") != "0":
        raise RuntimeError("Direct ACLNN and torch dispatch must share stream submission order")
    torch.npu.set_device(0)
    provider = provider_for_run(torch)
    if shared_pages and not callable(getattr(torch_npu, "npu_quant_lightning_indexer", None)):
        raise RuntimeError("PR55 synthetic hot-cache initializer unavailable in torch_npu")
    fixture, ends, history, expected = smoke_fixture(
        torch, "npu:0", shared_pages=shared_pages, history=history)
    li = PackedLI(torch, fixture, ends, history, 10, provider, shared_pages=shared_pages)
    li.launch(0)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    stream = torch.npu.Stream()
    try:
        with torch.npu.stream(stream), torch.npu.graph(graph, stream=stream):
            for i in range(10):
                li.launch(i)
        stream.synchronize()
        li.indices.fill_(-1)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()
        actual = li.indices.cpu().numpy().reshape(10, 2, 4, 2048)
        np.testing.assert_array_equal(np.sort(actual, axis=-1), np.broadcast_to(expected, actual.shape))
        label = "full_Q4_shared_pages" if shared_pages else "causal_Q4_permuted_pages"
        print(f"QLI_V2_CHECK {label}=PASS queries=80/80 graph_calls=10 "
              f"provider={provider.symbol_paths['index']} history={history}", flush=True)
    finally:
        graph.reset()


def main(argv=None):
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group(required=True)
    modes.add_argument("--smoke", action="store_true")
    modes.add_argument("--smoke-shared", type=_shared_history, nargs="*", metavar="HISTORY")
    args = parser.parse_args(argv)
    if args.smoke:
        smoke()
        return
    for history in args.smoke_shared or [131072]:
        smoke(shared_pages=True, history=history)


if __name__ == "__main__":
    main()
