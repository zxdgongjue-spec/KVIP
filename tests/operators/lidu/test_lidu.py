"""Original LIDU: all-hit Q4 and empty graph-padding row, no DDR service."""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / "python"), str(ROOT / "tests/operators/lifetch/support")]


def run(device, forward_dtype):
    import torch
    import torch_npu  # noqa: F401
    from execution import NativeMtp

    map_type = getattr(torch, forward_dtype)
    torch.npu.set_device(device)
    device = torch.device(f"npu:{device}")
    batch, history, hot = 2, 4096, 4096
    owner = SimpleNamespace(
        batch=batch,
        resident_budget=hot,
        lease=None,
        cache_map=torch.arange(history, dtype=torch.int32, device=device).repeat(batch, 1),
        session=SimpleNamespace(cpu_payload=torch.zeros((batch, history, 656), dtype=torch.uint8)),
    )
    fixture = {
        "actual_query": torch.tensor([4, 4], dtype=torch.int32, device=device),
        "actual_key": torch.tensor([history, 0], dtype=torch.int32, device=device),
    }
    native = NativeMtp(torch, device, owner, fixture, source_tokens=history, padded_tokens=history)
    native.forward = native.forward.to(map_type)
    native.entries[1] = batch
    native.budgets[1] = 0
    fixture["logical_key"] = torch.tensor([history, 1], dtype=torch.int32, device=device)
    native.bitmap = torch.zeros((batch, 4176), dtype=torch.int32, device=device)
    native.bitmap[:, :64] = -1
    topk = torch.arange(2048, dtype=torch.int32, device=device).repeat(4, 1).reshape(4, 1, 2048)
    # NativeMtp.prepare uses the public kvip.lidu entry point.
    native.prepare(topk)
    torch.npu.synchronize()
    assert native.counts.cpu().tolist() == [0, 0, 0]
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        native.prepare(topk)
    for shift in (0, 256, 512):
        topk.copy_((torch.arange(2048, dtype=torch.int32, device=device) + shift).repeat(4, 1).reshape_as(topk))
        graph.replay()
        torch.npu.synchronize()
        assert native.counts.cpu().tolist() == [0, 0, 0]
        expected = topk.cpu().reshape(4, 2048).sort().values
        actual = native.destinations[:4].cpu().reshape(4, 2048).sort().values
        torch.testing.assert_close(actual, expected)
    graph.reset()
    # Resident row with invalid maps shares a captured call with an offload
    # row that must actually assemble a descriptor to a non-contiguous page.
    native.reset()
    native.entries[1] = 1
    native.budgets[1] = hot
    native.entries[0] = -1
    native.budgets[0] = 0
    native.forward[0].fill_(-1)
    native.reverse[0].fill_(-1)
    native.forward[1, 7] = -1
    native.reverse[1, 7] = -1
    native.preferred[1, 0] = 7
    native.bitmap.zero_()
    native.block_table[1].copy_(native.block_table[1].flip(0))
    fixture["actual_query"].copy_(torch.tensor([4, 8], dtype=torch.int32, device=device))
    fixture["actual_key"].copy_(torch.tensor([0, history], dtype=torch.int32, device=device))
    fixture["logical_key"] = torch.tensor([history, history], dtype=torch.int32, device=device)
    mixed_topk = torch.arange(2048, dtype=torch.int32, device=device).repeat(8, 1).reshape(8, 1, 2048)
    mixed = torch.npu.NPUGraph()
    with torch.npu.graph(mixed):
        native.prepare(mixed_topk)
    # Capture and replay implementations may execute the capture itself.
    native.forward[1, 7] = -1
    native.reverse[1, 7] = -1
    mixed.replay()
    torch.npu.synchronize()
    assert native.counts.cpu().tolist() == [0, 1, 1]
    torch.testing.assert_close(native.destinations[:4], mixed_topk[:4])
    assert torch.all(native.forward[0] == -1).item()
    assert torch.all(native.reverse[0] == -1).item()
    assert native.outputs[0].item() == native.block_table[1, 0].item() * 128 + 7
    mixed.reset()
    native.reset()
    native.entries[1] = batch
    native.budgets[1] = 0
    native.entries[0] = 0
    native.budgets[0] = hot
    native.bitmap[:, :64] = -1
    fixture["actual_query"].fill_(4)
    fixture["actual_key"][1] = 0
    fixture["logical_key"][1] = 1
    # Four disjoint source tiles have identical low token bits. Each of
    # four queries repeats the same misses, so only 2048 installs are valid.
    history = 1 << 20
    padded = history + 20 * 128
    native.forward = torch.full((batch, padded), -1, dtype=map_type, device=device)
    native.forward[:, :hot].copy_(native.initial)
    native.padded_tokens = padded
    fixture["actual_key"][0] = history
    fixture["logical_key"][0] = history
    tile_size = history // 4
    tokens = torch.cat([
        torch.arange(end - 512, end, dtype=torch.int32, device=device)
        for end in range(tile_size, history + 1, tile_size)
    ])
    topk.copy_(tokens.repeat(4, 1).reshape_as(topk))
    native.prepare(topk)
    torch.npu.synchronize()
    assert native.counts.cpu().tolist() == [2048, 0, 2048]
    slots = native.forward[0, tokens.long()].long()
    assert slots.min().item() >= 0 and slots.max().item() < hot
    torch.testing.assert_close(native.reverse[0, slots], tokens)
    native.prepare(topk)
    torch.npu.synchronize()
    assert native.counts.cpu().tolist() == [0, 0, 0]
    print(f"PASS: {forward_dtype} kvip.lidu eager/graph, Q4 hits/misses, resident and padding rows")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--forward-dtype", choices=("int32", "int16"), default="int32")
    args = p.parse_args()
    run(args.device, args.forward_dtype)
