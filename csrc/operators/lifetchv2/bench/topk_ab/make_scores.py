"""Reconstruct bench BS24, request 0, with seed 43 on the CPU."""
from pathlib import Path
import sys

import torch

torch.manual_seed(43)
# The smoke test fills the DDR payload before drawing query and key tensors.
torch.randint(0, 256, (131072, 656), dtype=torch.uint8)
query = torch.rand(24, 4, 32, 128).to(torch.float8_e4m3fn)[0].float()
key = torch.rand(131072, 128).to(torch.float8_e4m3fn).float()
score = (query @ key.T).relu_().sum(dim=1).to(torch.bfloat16)
bits = score.view(torch.int16).int().bitwise_and(0xffff)
sortable = torch.where(bits >= 0x8000, bits ^ 0xffff, bits ^ 0x8000)
Path(sys.argv[1]).write_bytes(sortable.short().contiguous().numpy().astype("<i2", copy=False).tobytes())
