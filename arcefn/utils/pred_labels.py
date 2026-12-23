"""Predicted labels (what the model sees) for subclass analyses.

Primary partition throughout the paper is per-PREDICTED-class clustering.
Predictions use no angular margin (inference rule).
"""
from __future__ import annotations

import numpy as np
from pathlib import Path


def normalize(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-10)


def arcface_preds_from_centers(embeddings: np.ndarray, checkpoint: Path | str) -> np.ndarray:
    """Argmax-cosine predictions from a checkpoint's class centers (margin-free)."""
    import torch
    try:
        import torch_directml  # noqa: F401  (registers PrivateUse1 so the checkpoint loads)
    except ImportError:
        pass
    ckpt = Path(checkpoint)
    # Prefer the CPU-resident copy: checkpoint.pt saved from DirectML cannot
    # be unpickled by CPU-only torch builds (see make_cpu_checkpoint.py).
    cpu_copy = ckpt.with_name("checkpoint_cpu.pt")
    if ckpt.name == "checkpoint.pt" and cpu_copy.exists():
        ckpt = cpu_copy
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=False)
    if isinstance(sd, dict) and "arcface_head.class_centers" not in sd \
            and "class_centers" not in sd and "model_state_dict" in sd:
        sd = sd["model_state_dict"]
    key = "arcface_head.class_centers" if "arcface_head.class_centers" in sd else "class_centers"
    centers = normalize(sd[key].detach().cpu().numpy())
    return np.argmax(normalize(embeddings) @ centers.T, axis=1)


def check_cm(preds: np.ndarray, labels: np.ndarray, tag: str = "") -> None:
    tn = int(((preds == 0) & (labels == 0)).sum())
    fp = int(((preds == 1) & (labels == 0)).sum())
    fn = int(((preds == 0) & (labels == 1)).sum())
    tp = int(((preds == 1) & (labels == 1)).sum())
    acc = (tn + tp) / len(labels)
    print(f"[preds{(' ' + tag) if tag else ''}] acc={acc:.4f} CM=[[{tn},{fp}],[{fn},{tp}]]")
