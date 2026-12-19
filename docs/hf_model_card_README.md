---
license: mit
library_name: pytorch
tags:
  - particle-physics
  - jet-tagging
  - top-quark
  - energy-flow-network
  - arcface
pipeline_tag: text-classification
datasets:
  - zenodo/2603256
metrics:
  - accuracy
---

# EFN–ArcFace top jet tagger (canonical checkpoint, seed 42)

Energy Flow Network (EFN) backbone with an ArcFace angular-margin head,
trained for binary top-quark vs QCD jet tagging on the Top Tagging
Reference Dataset (Kasieczka et al., Zenodo 2603256, particle-level).

The 64-dimensional embedding is L2-normalized onto the unit hypersphere
$S^{63}$; classification is nearest class prototype (cosine comparison).
At inference this coincides with the cosine-linear decision rule — the
angular margin acts only during training.

## Files

- `checkpoint.pt` — seed-42 ArcFace ($s=16$, $m=0.5$) `TopTaggingModel`
  state dict (59,072 parameters, 364 KB), the checkpoint behind the
  headline geometry analyses of the accompanying paper. Saved from
  DirectML tensors; load it on Windows/DirectML.
- `checkpoint_cpu.pt` — identical weights with CPU-resident tensors
  (247 KB) for Linux/macOS/CPU-only PyTorch builds.

## Usage

The checkpoint is a raw state dict and needs the model code from the
source repository:

```bash
git clone https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging
cd EFN-ArcFace-Top-Quark-Tagging
pip install -e .   # or use the Docker image (Dockerfile in repo root)
```

```python
import torch
from arcefn.models.efn_arcface import TopTaggingModel

model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128)
ck = torch.load("checkpoint_cpu.pt", map_location="cpu", weights_only=False)
model.load_state_dict(ck.get("model_state_dict", ck))
model.eval()
# logits, _, embedding = model(constituents, mask=mask)
```

## Headline numbers (reference test set, 404,000 jets)

- Accuracy: 91.85% ± 0.03% (mean ± s.d. over 3 training seeds);
  the uploaded seed-42 checkpoint scores 91.84%.
- Two-PC variance fraction of the normalized embeddings: > 99.99%
  (all three seeds); a cosine-linear head without margin does not collapse.
- ROC AUC 0.974 (seed-42 checkpoint).

## Limitations

- Trained and evaluated within the Pythia 8 simulation of the reference
  dataset (particle-level constituents, $p_T \approx 550$–650 GeV).
  Cross-generator behaviour is checked separately in the paper
  (paired Pythia/Herwig particle-level jets); absolute accuracies do
  not transfer across datasets with different selection/conventions.
- Binary task only (top vs QCD). No multiclass or quark/gluon claim.
- The embedding geometry (two-PC concentration) is a property of the
  joint margin training; frozen backbones with a post-hoc ArcFace head
  do not reproduce it.

## Citation

Thirathep N. Phiankham, *What Does a Top Jet Look Like to a Neural
Network? Hyperspherical Class Representatives for Top Tagging with
EFN–ArcFace*. Code: https://github.com/thirathep-ph/EFN-ArcFace-Top-Quark-Tagging
(software DOI and arXiv identifier to be added on release).
