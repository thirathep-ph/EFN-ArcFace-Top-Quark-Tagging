"""Container smoke test: imports, canonical checkpoint load, one CPU forward pass.
If the checkpoint is not available (e.g., on CI where it's gitignored),
the test exits gracefully with a warning instead of failing.
"""
import os
import sys
import torch

from arcefn.models.efn_arcface import TopTaggingModel


def main():
    checkpoint_path = "experiments/robustness_s16_m05/checkpoint_cpu.pt"
    if not os.path.exists(checkpoint_path):
        print(f"WARNING: Checkpoint not found at {checkpoint_path} (likely gitignored on CI).")
        print("SMOKE SKIPPED: checkpoint not available.")
        return 0

    torch.manual_seed(0)
    model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
    # CPU-resident copy: checkpoint.pt holds DirectML (PrivateUse1) tensors
    # that CPU-only torch builds cannot unpickle.
    ck = torch.load("experiments/robustness_s16_m05/checkpoint_cpu.pt",
                    map_location="cpu", weights_only=True)
    sd = ck.get("model_state_dict", ck)
    model.load_state_dict(sd)
    model.eval()
    x = torch.randn(4, 201, 4)
    x[..., 0] = x[..., 0].abs()
    mask = torch.ones(4, 201, dtype=torch.bool)
    with torch.no_grad():
        out = model(x, mask=mask)
    print("logits", tuple(out[0].shape), "emb", tuple(out[-1].shape))
    assert out[0].shape == (4, 2)
    print("SMOKE OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
