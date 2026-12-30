"""
OOD Generalization: ArcFace Cosine Similarity to Class Prototypes
================================================================
Loads 5 JetNet30 classes (g,q,w,z,t), runs through ArcFace model,
and plots the cosine similarity distributions as violin plots.

The 2D scatter of (cos_QCD, cos_Top) collapses to a curve because the
model has only 2 class centers on a hypersphere, making them anti-correlated.
Violin plots show the per-class distributions clearly.
"""
import os, sys, time, json
import numpy as np
import h5py
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

import io
if hasattr(sys.stdout, "buffer"):
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from arcefn.utils.figure_style import (apply_style, panel_label, add_grid, save_fig,
                                     fig_size, LEGEND_KWARGS, COLORS, LEGEND_SIZE,
                                     TITLE_SIZE, SUPTITLE_SIZE)
from arcefn.utils.paths import EXPERIMENTS, CHECKPOINT, DATA_DIR, get_project_root
from arcefn.utils.device import get_device
from arcefn.models.efn_arcface import TopTaggingModel

dev, backend = get_device()
device = dev
print(f"Device: {device} ({backend})")

model = TopTaggingModel(s=16.0, m=0.5, embedding_dim=64, particle_dim=128).to(device)
# Prefer the CPU-resident copy: checkpoint.pt saved from DirectML cannot
# be unpickled by CPU-only torch builds.
from pathlib import Path as _Path
_ckpt = _Path(CHECKPOINT)
_cpu = _ckpt.with_name("checkpoint_cpu.pt")
if _ckpt.name == "checkpoint.pt" and _cpu.exists():
    _ckpt = _cpu
sd = torch.load(_ckpt, map_location="cpu", weights_only=False)
model.load_state_dict(sd, strict=True)
model.eval()
print(f"Model loaded from {_ckpt}")

apply_style()

N_PAD = 200
JETS_PER_CLASS = None  # use all
BATCH = 2000
SEED = 42

JETNET_DIR = get_project_root() / 'data' / 'jetnet'
class_config = [
    ('g', 'gluon'),
    ('q', 'light quark'),
    ('w', 'W boson'),
    ('z', 'Z boson'),
    ('t', 'top quark'),
]

def reconstruct_4momenta(jets, parts):
    N = len(jets)
    jet_pt = jets[:, 0:1]
    jet_eta = jets[:, 1:2]

    pt_part = parts[:, :, 2] * jet_pt
    eta_part = jet_eta + parts[:, :, 0]
    phi_part = parts[:, :, 1]
    mask_30 = parts[:, :, 3]

    px = pt_part * np.cos(phi_part)
    py = pt_part * np.sin(phi_part)
    pz = pt_part * np.sinh(eta_part)
    E  = pt_part * np.cosh(eta_part)

    result = np.zeros((N, N_PAD, 4), dtype=np.float32)
    mask = np.zeros((N, N_PAD), dtype=np.float32)
    result[:, :30, 0] = E
    result[:, :30, 1] = px
    result[:, :30, 2] = py
    result[:, :30, 3] = pz
    mask[:, :30] = mask_30
    return result, mask

all_cos_qcd = {}
all_cos_top = {}
all_margin = {}
total_time = 0

for jtype, cname in class_config:
    t0 = time.time()
    h5_path = JETNET_DIR / f'{jtype}.hdf5'
    if not h5_path.exists():
        print(f"  SKIP {jtype}/{cname}: {h5_path} not found")
        continue

    with h5py.File(str(h5_path), 'r') as f:
        jets = f['jet_features'][:]
        parts = f['particle_features'][:]

    n_total = len(jets)
    indices = np.arange(n_total) if JETS_PER_CLASS is None else np.random.RandomState(SEED).choice(n_total, min(JETS_PER_CLASS, n_total), replace=False)
    jets_sel = jets[indices]
    parts_sel = parts[indices]

    x_np, mask_np = reconstruct_4momenta(jets_sel, parts_sel)

    n_parts = parts_sel[:, :, 3].sum(axis=1)
    print(f"  {jtype} ({cname}): {len(indices)} jets (full), avg particles={n_parts.mean():.0f}")

    # Chunked forward: a single 404k-event batch exhausts the DirectML allocator
    # (observed as RuntimeError "The parameter is incorrect" inside F.linear).
    chunks = []
    for i0 in range(0, len(x_np), BATCH):
        x_t = torch.from_numpy(x_np[i0:i0 + BATCH]).to(device)
        mask_t = torch.from_numpy(mask_np[i0:i0 + BATCH]).to(device)
        with torch.no_grad():
            logits, similarities, emb = model(x_t, mask=mask_t)
        chunks.append(similarities.cpu().numpy())
    cs = np.concatenate(chunks, axis=0)
    all_cos_qcd[cname] = cs[:, 0]
    all_cos_top[cname] = cs[:, 1]
    all_margin[cname] = cs[:, 1] - cs[:, 0]

    elapsed = time.time() - t0
    total_time += elapsed
    print(f"    Done in {elapsed:.0f}s")

print(f"\nTotal: {sum(len(v) for v in all_cos_qcd.values())} jets in {total_time:.0f}s")

_missing = [c for _, c in class_config if c not in all_cos_qcd]
if _missing:
    raise SystemExit(
        f"missing JetNet30 inputs for classes {_missing}; expected "
        f"{JETNET_DIR}/<g|q|w|z|t>.hdf5 (JetNet is not fetched by "
        "scripts/download_data.py, which only provides the Top Tagging dataset)")

# ── Figure: 2-panel violin plot ──
# Printed at \textwidth (16.5 cm = 6.5 in): author at 6.5*4/3 in so the
# native 11/12/13.5 pt fonts print at 8.25/9.0/10.1 pt (universal contract).
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=fig_size(6.5, aspect=0.42))
class_labels = ['gluon', 'light quark', 'W boson', 'Z boson', 'top quark']
# Okabe-Ito categorical palette (colourblind safe), matching the paper theme.
colors = [COLORS["blue"], COLORS["orange"], COLORS["green"],
          COLORS["vermillion"], COLORS["purple"]]

# Panel (a): cos_sim_QCD
data_qcd = [all_cos_qcd[c] for c in class_labels]
parts_qcd = ax1.violinplot(data_qcd, positions=range(len(class_labels)),
                            showmeans=True, showmedians=False, showextrema=False)
for i, pc in enumerate(parts_qcd['bodies']):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)
parts_qcd['cmeans'].set_color('black')
ax1.set_xticks(range(len(class_labels)))
ax1.set_xticklabels(class_labels, rotation=30, ha='right')
ax1.set_ylabel('Cosine similarity to $W_{\\mathrm{QCD}}$')
ax1.set_title('(a) QCD prototype')
ax1.axhline(y=0, color='gray', linestyle='--', alpha=0.4, lw=0.6)
add_grid(ax1)
ax1.set_xlim(-0.6, len(class_labels) - 0.4)

# Panel (b): cos_sim_Top
data_top = [all_cos_top[c] for c in class_labels]
parts_top = ax2.violinplot(data_top, positions=range(len(class_labels)),
                            showmeans=True, showmedians=False, showextrema=False)
for i, pc in enumerate(parts_top['bodies']):
    pc.set_facecolor(colors[i])
    pc.set_alpha(0.6)
parts_top['cmeans'].set_color('black')
ax2.set_xticks(range(len(class_labels)))
ax2.set_xticklabels(class_labels, rotation=30, ha='right')
ax2.set_ylabel('Cosine similarity to $W_{\\mathrm{Top}}$')
ax2.set_title('(b) Top prototype')
ax2.axhline(y=0, color='gray', linestyle='--', alpha=0.4, lw=0.6)
add_grid(ax2)
ax2.set_xlim(-0.6, len(class_labels) - 0.4)

fig.suptitle('Out-of-Distribution Generalization: ArcFace Cosine Similarity',
             fontsize=SUPTITLE_SIZE, fontweight="bold")
from matplotlib.lines import Line2D
mean_handle = Line2D([0], [0], color='black', lw=0.9, label='Mean')
fig.legend(handles=[mean_handle], loc='lower center', ncol=1, frameon=False,
           fontsize=LEGEND_SIZE)
fig.tight_layout(rect=[0, 0.06, 1, 0.97])
# dpi raised from 200 so the smaller authored canvas keeps >= 3280x1368 px.
save_fig(fig, str(EXPERIMENTS / 'jetnet_ood_similarity.png'), dpi=400)

# Summary table
print(f"\n{'='*80}")
print(f"{'Class':<15} {'N':<6} {'cos_QCD_mean':<14} {'cos_QCD_std':<14} {'cos_Top_mean':<14} {'cos_Top_std':<14} {'margin':<10}")
print('-'*80)
for cname in class_config:
    cn = cname[1]
    if cn not in all_cos_qcd: continue
    cq = all_cos_qcd[cn]
    ct = all_cos_top[cn]
    mg = all_margin[cn]
    print(f"{cn:<15} {len(cq):<6} {cq.mean():<14.4f} {cq.std():<14.4f} "
          f"{ct.mean():<14.4f} {ct.std():<14.4f} {mg.mean():<10.4f}")

# Save results
results = {}
for cn in all_cos_qcd:
    cq = all_cos_qcd[cn]
    ct = all_cos_top[cn]
    mg = all_margin[cn]
    results[cn] = {
        'n': int(len(cq)),
        'cos_qcd_mean': float(cq.mean()),
        'cos_qcd_std': float(cq.std()),
        'cos_top_mean': float(ct.mean()),
        'cos_top_std': float(ct.std()),
        'margin_mean': float(mg.mean()),
        'margin_std': float(mg.std()),
        'frac_top': float((ct > cq).mean()),
    }

with open(str(EXPERIMENTS / 'jetnet_ood_results.json'), 'w') as f:
    json.dump(results, f, indent=2)
print(f"Saved: {EXPERIMENTS / 'jetnet_ood_results.json'}")
print("\n[POC COMPLETE]")
