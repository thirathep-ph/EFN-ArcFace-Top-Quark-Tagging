"""Create the CPU-resident copy of a checkpoint for Linux/CPU consumers.

The canonical ``checkpoint.pt`` was saved from DirectML (PrivateUse1)
tensors and cannot be unpickled by CPU-only torch builds. This writes the
same state dict with CPU tensors to ``checkpoint_cpu.pt`` alongside it.
The original file is left untouched (provenance).

Usage:
    .\\.venv\\Scripts\\python.exe scripts\\make_cpu_checkpoint.py
    .\\.venv\\Scripts\\python.exe scripts\\make_cpu_checkpoint.py SRC DST
"""
import sys
from pathlib import Path

import torch

from arcefn.utils.device import get_device

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SRC = ROOT / "experiments" / "robustness_s16_m05" / "checkpoint.pt"
DEFAULT_DST = ROOT / "experiments" / "robustness_s16_m05" / "checkpoint_cpu.pt"


def main() -> None:
    src = Path(sys.argv[1]) if len(sys.argv) > 1 else DEFAULT_SRC
    dst = Path(sys.argv[2]) if len(sys.argv) > 2 else DEFAULT_SRC.with_name("checkpoint_cpu.pt")
    dev = get_device()
    device = dev[0] if isinstance(dev, tuple) else dev
    ck = torch.load(src, map_location=device, weights_only=False)
    sd = ck.get("model_state_dict", ck) if isinstance(ck, dict) else ck
    cpu_sd = {k: v.detach().cpu().clone() for k, v in sd.items()}
    torch.save(cpu_sd, dst)
    back = torch.load(dst, map_location="cpu", weights_only=True)
    assert all(v.device.type == "cpu" for v in back.values())
    print(f"wrote {dst}: {len(back)} tensors, all CPU")


if __name__ == "__main__":
    main()
